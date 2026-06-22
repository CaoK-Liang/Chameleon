#include "blas_ppmm.hpp"

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
#include <blis.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ckks_matrix {

namespace {

#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
using blas_dimension_t = f77_int;
#else
using blas_dimension_t = blasint;
#endif

blas_dimension_t to_blas_int(size_t value) {
    if (value >
        static_cast<size_t>(std::numeric_limits<blas_dimension_t>::max()))
        throw std::overflow_error("BLAS dimension exceeds blasint range");
    return static_cast<blas_dimension_t>(value);
}

void multiply_panel_with_blas(const std::vector<double>& left_panel, const std::vector<double>& right_panel,
                           std::vector<double>& product, size_t left_rows, size_t shared_dim, size_t right_cols) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, to_blas_int(left_rows), to_blas_int(right_cols),
                to_blas_int(shared_dim), 1.0, left_panel.data(), to_blas_int(shared_dim), right_panel.data(),
                to_blas_int(right_cols), 0.0, product.data(), to_blas_int(right_cols));
}

void build_wide_residue_panel_for_blas(const std::vector<uint64_t>& tower_matrix, std::vector<double>& panel, size_t row_count,
                                  size_t column_count) {
    for (size_t i = 0; i < row_count * column_count; ++i)
        panel[i] = static_cast<double>(tower_matrix[i]);
}

void build_wide_digit_panel_for_blas(const std::vector<uint64_t>& tower_matrix, std::vector<double>& panel, size_t row_count,
                                size_t column_count, uint64_t digit_base, uint32_t digit) {
    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;
    for (size_t i = 0; i < row_count * column_count; ++i)
        panel[i] = static_cast<double>((tower_matrix[i] >> shift) & mask);
}

void build_wide_digit_panel_for_blas_parallel(const std::vector<uint64_t>& tower_matrix, std::vector<double>& panel,
                                      size_t row_count, size_t column_count, uint64_t digit_base, uint32_t digit,
                                      int thread_count) {
    const size_t total = row_count * column_count;
    if (thread_count <= 1) {
        build_wide_digit_panel_for_blas(tower_matrix, panel, row_count, column_count, digit_base, digit);
        return;
    }

    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(thread_count)
#endif
    for (long long i = 0; i < static_cast<long long>(total); ++i)
        panel[static_cast<size_t>(i)] = static_cast<double>((tower_matrix[static_cast<size_t>(i)] >> shift) & mask);
}

void build_decomp_a_digit_panel_from_coeff_view(
    const std::vector<seal::Ciphertext>& coeff_ciphertexts,
    std::vector<double>& panel,
    size_t shared_dim,
    size_t ciphertext_cols,
    size_t rows_per_ciphertext,
    size_t poly_modulus_degree,
    size_t tower,
    uint64_t modulus,
    uint64_t digit_base,
    uint32_t digit,
    int thread_count) {
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * ciphertext_cols != poly_modulus_degree)
        throw std::invalid_argument("invalid coefficient-view decomposition shape");
    if ((shared_dim + rows_per_ciphertext - 1) / rows_per_ciphertext > coeff_ciphertexts.size())
        throw std::invalid_argument("not enough coefficient ciphertexts for streaming ModDecomp");
    if (panel.size() != shared_dim * poly_modulus_degree)
        throw std::invalid_argument("unexpected A panel size");

    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;

    auto fill_row = [&](size_t global_row) {
        const size_t strip = global_row / rows_per_ciphertext;
        const size_t row_in_strip = global_row % rows_per_ciphertext;
        const uint64_t* a = coeff_ciphertexts[strip].data(1) + tower * poly_modulus_degree;
        const size_t row_base = global_row * poly_modulus_degree;

        for (size_t component = 0; component < rows_per_ciphertext; ++component) {
            const size_t output_base = row_base + component * ciphertext_cols;
            for (size_t h = 0; h < ciphertext_cols; ++h) {
                uint64_t value = 0;
                if (row_in_strip >= component) {
                    const size_t src_residue = row_in_strip - component;
                    value = a[h * rows_per_ciphertext + src_residue];
                }
                else {
                    const size_t src_residue = rows_per_ciphertext + row_in_strip - component;
                    if (h == 0)
                        value = negate_mod(a[(ciphertext_cols - 1) * rows_per_ciphertext + src_residue], modulus);
                    else
                        value = a[(h - 1) * rows_per_ciphertext + src_residue];
                }
                panel[output_base + h] = static_cast<double>((value >> shift) & mask);
            }
        }
    };

    if (thread_count <= 1) {
        for (size_t row = 0; row < shared_dim; ++row)
            fill_row(row);
        return;
    }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(thread_count)
#endif
    for (long long row = 0; row < static_cast<long long>(shared_dim); ++row)
        fill_row(static_cast<size_t>(row));
}

void build_signed_digit_panel_for_blas(const std::vector<int64_t>& encoded_u, std::vector<double>& panel,
                                  uint64_t digit_base, uint32_t digit) {
    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;
    for (size_t i = 0; i < encoded_u.size(); ++i) {
        const int64_t value = encoded_u[i];
        const bool negative = value < 0;
        const uint64_t magnitude = negative ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
        const double digit_value = static_cast<double>((magnitude >> shift) & mask);
        panel[i] = negative ? -digit_value : digit_value;
    }
}

void build_signed_digit_panel_for_blas_parallel(const std::vector<int64_t>& encoded_u, std::vector<double>& panel,
                                        uint64_t digit_base, uint32_t digit, int thread_count) {
    if (thread_count <= 1) {
        build_signed_digit_panel_for_blas(encoded_u, panel, digit_base, digit);
        return;
    }

    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(thread_count)
#endif
    for (long long i = 0; i < static_cast<long long>(encoded_u.size()); ++i) {
        const size_t index = static_cast<size_t>(i);
        const int64_t value = encoded_u[index];
        const bool negative = value < 0;
        const uint64_t magnitude = negative ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
        const double digit_value = static_cast<double>((magnitude >> shift) & mask);
        panel[index] = negative ? -digit_value : digit_value;
    }
}

void build_digit_panel_for_blas(const std::vector<uint64_t>& tower_matrix, std::vector<double>& panel, size_t row_count,
                            size_t column_count, uint64_t digit_base, uint32_t digit) {
    const uint32_t shift = 20U * digit;
    const uint64_t mask = digit_base - 1;
    for (size_t i = 0; i < row_count * column_count; ++i)
        panel[i] = static_cast<double>((tower_matrix[i] >> shift) & mask);
}

size_t digit_count_for_bits(uint32_t bit_count, uint32_t digit_bits) {
    return std::max<size_t>(1, (static_cast<size_t>(bit_count) + digit_bits - 1) / digit_bits);
}

size_t digit_count_for_signed_values(const std::vector<int64_t>& values, uint32_t digit_bits) {
    uint64_t max_magnitude = 0;
    for (int64_t value : values) {
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
        max_magnitude = std::max(max_magnitude, magnitude);
    }

    size_t bits = 0;
    while (max_magnitude != 0) {
        ++bits;
        max_magnitude >>= 1;
    }
    return digit_count_for_bits(static_cast<uint32_t>(bits), digit_bits);
}

std::vector<uint64_t> build_digit_weights(const MontgomeryReducer& reducer, uint64_t digit_base, size_t count) {
    std::vector<uint64_t> weights(count, 1);
    if (count == 0)
        return weights;

    const uint64_t digit_base_mod = digit_base % reducer.modulus;
    for (size_t i = 1; i < count; ++i)
        weights[i] = reducer.multiply(weights[i - 1], digit_base_mod);
    return weights;
}

void accumulate_weighted_product(const std::vector<double>& product, std::vector<uint64_t>& result,
                               const MontgomeryReducer& reducer, const std::vector<uint64_t>& digit_weights,
                               size_t weight_index, int thread_count) {
    const uint64_t modulus = reducer.modulus;
    const uint64_t weight = digit_weights[weight_index];
    const bool unit_weight = weight_index == 0;
    if (thread_count <= 1) {
        for (size_t i = 0; i < product.size(); ++i) {
            const uint64_t residue = signed_to_mod(static_cast<int64_t>(std::llround(product[i])), modulus);
            const uint64_t weighted = unit_weight ? residue : reducer.multiply(weight, residue);
            result[i] = add_mod(result[i], weighted, modulus);
        }
        return;
    }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(thread_count)
#endif
    for (long long i = 0; i < static_cast<long long>(product.size()); ++i) {
        const size_t index = static_cast<size_t>(i);
        const uint64_t residue = signed_to_mod(static_cast<int64_t>(std::llround(product[index])), modulus);
        const uint64_t weighted = unit_weight ? residue : reducer.multiply(weight, residue);
        result[index] = add_mod(result[index], weighted, modulus);
    }
}

int positive_thread_count(int thread_count) {
    return std::max(1, thread_count);
}

}  // namespace

int get_blas_thread_count() {
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
    return static_cast<int>(bli_thread_get_num_threads());
#else
    return openblas_get_num_threads();
#endif
}

void set_blas_thread_count(int thread_count) {
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
    bli_thread_set_num_threads(
        static_cast<dim_t>(positive_thread_count(thread_count)));
#else
    openblas_set_num_threads(positive_thread_count(thread_count));
#endif
}

std::vector<int64_t> encode_plain_matrix_for_blas(const HostMatrix& plain_matrix, long double plain_scale) {
    const size_t rows = row_count(plain_matrix);
    const size_t cols = col_count(plain_matrix);
    std::vector<int64_t> encoded(rows * cols);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col)
            encoded[row * cols + col] = encode_scaled_integer(plain_matrix[row][col], plain_scale);
    }
    return encoded;
}

void compute_blas_ub_tower(const std::vector<uint64_t>& b_tower_matrix, const std::vector<int64_t>& encoded_u,
                        const MontgomeryReducer& reducer, std::vector<uint64_t>& result, size_t plaintext_rows,
                        size_t shared_dim, size_t ciphertext_cols) {
    constexpr uint64_t digit_base = 1ULL << 20;
    constexpr uint32_t digit_bits = 20;
    const uint64_t modulus = reducer.modulus;

    std::vector<double> u_panel(plaintext_rows * shared_dim);
    std::vector<double> b_panel(shared_dim * ciphertext_cols);
    std::vector<double> product(plaintext_rows * ciphertext_cols);
    result.assign(plaintext_rows * ciphertext_cols, 0);

    const size_t u_digits = digit_count_for_signed_values(encoded_u, digit_bits);
    const size_t b_digits = digit_count_for_bits(static_cast<uint32_t>(std::ceil(std::log2(static_cast<long double>(modulus)))),
                                             digit_bits);
    const std::vector<uint64_t> digit_weights = build_digit_weights(reducer, digit_base, u_digits + b_digits - 1);

    for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit) {
        build_signed_digit_panel_for_blas(encoded_u, u_panel, digit_base, u_digit);
        for (uint32_t b_digit = 0; b_digit < b_digits; ++b_digit) {
            build_digit_panel_for_blas(b_tower_matrix, b_panel, shared_dim, ciphertext_cols, digit_base, b_digit);
            multiply_panel_with_blas(u_panel, b_panel, product, plaintext_rows, shared_dim, ciphertext_cols);

            const size_t weight_index = static_cast<size_t>(u_digit) + static_cast<size_t>(b_digit);
            for (size_t i = 0; i < product.size(); ++i) {
                const uint64_t residue = signed_to_mod(static_cast<int64_t>(std::llround(product[i])), modulus);
                const uint64_t weighted =
                    (weight_index == 0) ? residue : reducer.multiply(digit_weights[weight_index], residue);
                result[i] = add_mod(result[i], weighted, modulus);
            }
        }
    }
}

void pack_blas_ub_strip(const std::vector<std::vector<uint64_t>>& tower_products,
                     std::vector<std::vector<uint64_t>>& b_coeffs, size_t strip, size_t ciphertext_cols,
                     size_t rows_per_ciphertext) {
    for (auto& tower_coeffs : b_coeffs)
        std::fill(tower_coeffs.begin(), tower_coeffs.end(), 0);

    for (size_t tower = 0; tower < tower_products.size(); ++tower) {
        const auto& product = tower_products[tower];
        auto& tower_coeffs = b_coeffs[tower];
        for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
            const size_t out_row = strip * rows_per_ciphertext + row_in_strip;
            const size_t src_base = out_row * ciphertext_cols;
            for (size_t h = 0; h < ciphertext_cols; ++h)
                tower_coeffs[h * rows_per_ciphertext + row_in_strip] = product[src_base + h];
        }
    }
}

void compute_blas_ua_tower(const std::vector<uint64_t>& a_tower_matrix, const std::vector<int64_t>& encoded_u,
                        const MontgomeryReducer& reducer, std::vector<uint64_t>& result, size_t plaintext_rows,
                        size_t shared_dim, size_t poly_modulus_degree) {
    constexpr uint64_t digit_base = 1ULL << 20;
    constexpr uint32_t digit_bits = 20;
    const uint64_t modulus = reducer.modulus;

    std::vector<double> u_panel(plaintext_rows * shared_dim);
    std::vector<double> a_panel(shared_dim * poly_modulus_degree);
    std::vector<double> product(plaintext_rows * poly_modulus_degree);
    result.assign(plaintext_rows * poly_modulus_degree, 0);

    const size_t u_digits = digit_count_for_signed_values(encoded_u, digit_bits);
    const size_t a_digits = digit_count_for_bits(static_cast<uint32_t>(std::ceil(std::log2(static_cast<long double>(modulus)))),
                                             digit_bits);
    const std::vector<uint64_t> digit_weights = build_digit_weights(reducer, digit_base, u_digits + a_digits - 1);

    for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit) {
        build_signed_digit_panel_for_blas(encoded_u, u_panel, digit_base, u_digit);
        for (uint32_t a_digit = 0; a_digit < a_digits; ++a_digit) {
            build_wide_digit_panel_for_blas(a_tower_matrix, a_panel, shared_dim, poly_modulus_degree, digit_base, a_digit);
            multiply_panel_with_blas(u_panel, a_panel, product, plaintext_rows, shared_dim, poly_modulus_degree);

            const size_t weight_index = static_cast<size_t>(u_digit) + static_cast<size_t>(a_digit);
            for (size_t i = 0; i < product.size(); ++i) {
                const uint64_t residue = signed_to_mod(static_cast<int64_t>(std::llround(product[i])), modulus);
                const uint64_t weighted =
                    (weight_index == 0) ? residue : reducer.multiply(digit_weights[weight_index], residue);
                result[i] = add_mod(result[i], weighted, modulus);
            }
        }
    }
}

void compute_blas_ua_tower_parallel(const std::vector<uint64_t>& a_tower_matrix, const std::vector<int64_t>& encoded_u,
                              const MontgomeryReducer& reducer, std::vector<uint64_t>& result,
                              size_t plaintext_rows, size_t shared_dim, size_t poly_modulus_degree, int thread_count) {
    constexpr uint64_t digit_base = 1ULL << 20;
    constexpr uint32_t digit_bits = 20;
    const uint64_t modulus = reducer.modulus;
    const int workers = positive_thread_count(thread_count);

    const size_t u_digits = digit_count_for_signed_values(encoded_u, digit_bits);
    const size_t a_digits = digit_count_for_bits(static_cast<uint32_t>(std::ceil(std::log2(static_cast<long double>(modulus)))),
                                             digit_bits);
    const std::vector<uint64_t> digit_weights = build_digit_weights(reducer, digit_base, u_digits + a_digits - 1);

    std::vector<std::vector<double>> u_panels(u_digits, std::vector<double>(plaintext_rows * shared_dim));
    for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit)
        build_signed_digit_panel_for_blas_parallel(encoded_u, u_panels[u_digit], digit_base, u_digit, workers);

    std::vector<double> a_panel(shared_dim * poly_modulus_degree);
    std::vector<double> product(plaintext_rows * poly_modulus_degree);
    result.assign(plaintext_rows * poly_modulus_degree, 0);

    for (uint32_t a_digit = 0; a_digit < a_digits; ++a_digit) {
        build_wide_digit_panel_for_blas_parallel(a_tower_matrix, a_panel, shared_dim, poly_modulus_degree, digit_base, a_digit, workers);
        for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit) {
            multiply_panel_with_blas(u_panels[u_digit], a_panel, product, plaintext_rows, shared_dim, poly_modulus_degree);
            const size_t weight_index = static_cast<size_t>(u_digit) + static_cast<size_t>(a_digit);
            accumulate_weighted_product(product, result, reducer, digit_weights, weight_index, workers);
        }
    }
}

void compute_blas_ua_tower_from_coeff_view(
    const std::vector<seal::Ciphertext>& coeff_ciphertexts,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols,
    size_t rows_per_ciphertext,
    size_t poly_modulus_degree,
    size_t tower,
    int thread_count) {
    constexpr uint64_t digit_base = 1ULL << 20;
    constexpr uint32_t digit_bits = 20;
    const uint64_t modulus = reducer.modulus;
    const int workers = positive_thread_count(thread_count);

    const size_t u_digits = digit_count_for_signed_values(encoded_u, digit_bits);
    const size_t a_digits = digit_count_for_bits(
        static_cast<uint32_t>(std::ceil(std::log2(static_cast<long double>(modulus)))), digit_bits);
    const std::vector<uint64_t> digit_weights = build_digit_weights(reducer, digit_base, u_digits + a_digits - 1);

    std::vector<std::vector<double>> u_panels(u_digits, std::vector<double>(plaintext_rows * shared_dim));
    for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit)
        build_signed_digit_panel_for_blas_parallel(encoded_u, u_panels[u_digit], digit_base, u_digit, workers);

    std::vector<double> a_panel(shared_dim * poly_modulus_degree);
    std::vector<double> product(plaintext_rows * poly_modulus_degree);
    result.assign(plaintext_rows * poly_modulus_degree, 0);

    for (uint32_t a_digit = 0; a_digit < a_digits; ++a_digit) {
        build_decomp_a_digit_panel_from_coeff_view(coeff_ciphertexts, a_panel, shared_dim, ciphertext_cols,
                                                   rows_per_ciphertext, poly_modulus_degree, tower, modulus,
                                                   digit_base, a_digit, workers);
        for (uint32_t u_digit = 0; u_digit < u_digits; ++u_digit) {
            multiply_panel_with_blas(u_panels[u_digit], a_panel, product, plaintext_rows, shared_dim,
                                     poly_modulus_degree);
            const size_t weight_index = static_cast<size_t>(u_digit) + static_cast<size_t>(a_digit);
            accumulate_weighted_product(product, result, reducer, digit_weights, weight_index, workers);
        }
    }
}

void compute_blas_right_multiply_tower(const std::vector<uint64_t>& left_tower_matrix,
                                   const std::vector<int64_t>& encoded_right,
                                   const MontgomeryReducer& reducer,
                                   std::vector<uint64_t>& result,
                                   size_t left_rows, size_t shared_dim, size_t right_cols) {
    constexpr uint64_t digit_base = 1ULL << 20;
    constexpr uint32_t digit_bits = 20;
    const uint64_t modulus = reducer.modulus;

    std::vector<double> left_panel(left_rows * shared_dim);
    std::vector<double> right_panel(shared_dim * right_cols);
    std::vector<double> product(left_rows * right_cols);
    result.assign(left_rows * right_cols, 0);

    const size_t left_digits = digit_count_for_bits(
        static_cast<uint32_t>(std::ceil(std::log2(static_cast<long double>(modulus)))), digit_bits);
    const size_t right_digits = digit_count_for_signed_values(encoded_right, digit_bits);
    const std::vector<uint64_t> digit_weights =
        build_digit_weights(reducer, digit_base, left_digits + right_digits - 1);

    for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
        build_wide_digit_panel_for_blas(left_tower_matrix, left_panel, left_rows, shared_dim, digit_base, left_digit);
        for (uint32_t right_digit = 0; right_digit < right_digits; ++right_digit) {
            build_signed_digit_panel_for_blas(encoded_right, right_panel, digit_base, right_digit);
            multiply_panel_with_blas(left_panel, right_panel, product, left_rows, shared_dim, right_cols);

            const size_t weight_index = static_cast<size_t>(left_digit) + static_cast<size_t>(right_digit);
            for (size_t i = 0; i < product.size(); ++i) {
                const uint64_t residue = signed_to_mod(static_cast<int64_t>(std::llround(product[i])), modulus);
                const uint64_t weighted =
                    (weight_index == 0) ? residue : reducer.multiply(digit_weights[weight_index], residue);
                result[i] = add_mod(result[i], weighted, modulus);
            }
        }
    }
}

void pack_blas_ua_component_strip(const std::vector<std::vector<uint64_t>>& tower_products,
                              std::vector<std::vector<uint64_t>>& coeffs, size_t component, size_t strip,
                              size_t ciphertext_cols, size_t rows_per_ciphertext, size_t poly_modulus_degree) {
    for (auto& tower_coeffs : coeffs)
        std::fill(tower_coeffs.begin(), tower_coeffs.end(), 0);

    for (size_t tower = 0; tower < tower_products.size(); ++tower) {
        const auto& product = tower_products[tower];
        auto& tower_coeffs = coeffs[tower];
        for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
            const size_t out_row = strip * rows_per_ciphertext + row_in_strip;
            const size_t src_base = out_row * poly_modulus_degree + component * ciphertext_cols;
            for (size_t h = 0; h < ciphertext_cols; ++h)
                tower_coeffs[h * rows_per_ciphertext + row_in_strip] = product[src_base + h];
        }
    }
}

}  // namespace ckks_matrix
#endif
