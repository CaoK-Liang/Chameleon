#include "blas_ppmm.hpp"
#include "modular_arith.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kRows = 1024;
constexpr std::size_t kShared = 4096;
constexpr std::size_t kCols = 128;
constexpr std::size_t kPolyDegree = 8192;
constexpr std::size_t kRowsPerCiphertext = kPolyDegree / kCols;
constexpr int kThreads = 8;
constexpr int kScaleBits = 40;
constexpr std::uint64_t kDigitBase = 1ULL << 20;
constexpr std::uint32_t kDigitBits = 20;

struct TimedResult {
    std::string name;
    double seconds = 0.0;
    long double mse = 0.0;
    long double max_abs_error = 0.0;
};

struct ProductResult {
    std::vector<std::vector<std::uint64_t>> products;
    double seconds = 0.0;
};

double seconds_since(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

std::uint64_t splitmix64(std::uint64_t &state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double unit_double(std::uint64_t x) {
    return static_cast<double>(x >> 11) * 0x1.0p-53;
}

void set_worker_threads() {
#if defined(_OPENMP)
    omp_set_num_threads(kThreads);
#endif
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    openblas_set_num_threads(kThreads);
#endif
}

std::vector<double> make_real_matrix(std::size_t size, double bound, std::uint64_t seed) {
    std::vector<double> matrix(size);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
    for (long long i = 0; i < static_cast<long long>(size); ++i) {
        std::uint64_t local = seed + 0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(i + 1);
        const double u = 2.0 * unit_double(splitmix64(local)) - 1.0;
        matrix[static_cast<std::size_t>(i)] = bound * u;
    }
    return matrix;
}

std::vector<std::int64_t> encode_plain_u(const std::vector<double> &u_real, long double plain_scale) {
    std::vector<std::int64_t> encoded(u_real.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
    for (long long i = 0; i < static_cast<long long>(u_real.size()); ++i) {
        encoded[static_cast<std::size_t>(i)] =
            ckks_matrix::encode_scaled_integer(u_real[static_cast<std::size_t>(i)], plain_scale);
    }
    return encoded;
}

std::vector<std::vector<std::uint64_t>> encode_cipher_m_towers(
    const std::vector<double> &m_real,
    long double input_scale,
    const std::vector<std::uint64_t> &moduli) {
    std::vector<std::vector<std::uint64_t>> towers(moduli.size());
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        towers[tower].resize(m_real.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
        for (long long i = 0; i < static_cast<long long>(m_real.size()); ++i) {
            towers[tower][static_cast<std::size_t>(i)] =
                ckks_matrix::encode_scaled_to_mod(m_real[static_cast<std::size_t>(i)], input_scale, modulus);
        }
    }
    return towers;
}

std::size_t bit_count(std::uint64_t value) {
    std::size_t bits = 0;
    while (value != 0) {
        ++bits;
        value >>= 1;
    }
    return std::max<std::size_t>(bits, 1);
}

std::size_t digit_count_for_bits(std::size_t bits) {
    return std::max<std::size_t>(1, (bits + kDigitBits - 1) / kDigitBits);
}

std::vector<std::uint64_t> build_digit_weights(const ckks_matrix::MontgomeryReducer &reducer,
                                               std::size_t count) {
    std::vector<std::uint64_t> weights(count, 1);
    if (count == 0) {
        return weights;
    }
    const std::uint64_t base_mod = kDigitBase % reducer.modulus;
    for (std::size_t i = 1; i < count; ++i) {
        weights[i] = reducer.multiply(weights[i - 1], base_mod);
    }
    return weights;
}

void build_unsigned_digit_panel(const std::vector<std::uint64_t> &input,
                                std::vector<double> &panel,
                                std::uint32_t digit) {
    const std::uint32_t shift = kDigitBits * digit;
    const std::uint64_t mask = kDigitBase - 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
    for (long long idx = 0; idx < static_cast<long long>(input.size()); ++idx) {
        const std::size_t i = static_cast<std::size_t>(idx);
        panel[i] = static_cast<double>((input[i] >> shift) & mask);
    }
}

void dgemm_um(const std::vector<double> &u_panel,
              const std::vector<double> &m_panel,
              std::vector<double> &product,
              std::size_t rows,
              std::size_t shared,
              std::size_t cols) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<blasint>(rows), static_cast<blasint>(cols), static_cast<blasint>(shared),
                1.0, u_panel.data(), static_cast<blasint>(shared),
                m_panel.data(), static_cast<blasint>(cols),
                0.0, product.data(), static_cast<blasint>(cols));
#else
    (void)u_panel;
    (void)m_panel;
    (void)product;
    (void)rows;
    (void)shared;
    (void)cols;
    throw std::runtime_error("demo_test_GEMM requires OpenBLAS");
#endif
}

std::uint64_t floating_residue_to_mod(double value, std::uint64_t modulus) {
    long double rounded = std::nearbyintl(static_cast<long double>(value));
    long double rem = std::fmod(rounded, static_cast<long double>(modulus));
    if (rem < 0) {
        rem += static_cast<long double>(modulus);
    }
    if (rem >= static_cast<long double>(modulus)) {
        rem -= static_cast<long double>(modulus);
    }
    return static_cast<std::uint64_t>(rem);
}

void accumulate_float_mod_product(const std::vector<double> &product,
                                  std::vector<std::uint64_t> &result,
                                  const ckks_matrix::MontgomeryReducer &reducer,
                                  const std::vector<std::uint64_t> &weights,
                                  std::size_t weight_index) {
    const std::uint64_t modulus = reducer.modulus;
    const std::uint64_t weight = weights[weight_index];
    const bool unit_weight = weight_index == 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
    for (long long idx = 0; idx < static_cast<long long>(product.size()); ++idx) {
        const std::size_t i = static_cast<std::size_t>(idx);
        const std::uint64_t residue = floating_residue_to_mod(product[i], modulus);
        const std::uint64_t weighted = unit_weight ? residue : reducer.multiply(weight, residue);
        result[i] = ckks_matrix::add_mod(result[i], weighted, modulus);
    }
}

ProductResult run_split_u_and_m_product(
    const std::vector<std::int64_t> &u,
    const std::vector<std::vector<std::uint64_t>> &m_towers,
    const std::vector<ckks_matrix::MontgomeryReducer> &reducers) {
    ProductResult result;
    result.products.resize(m_towers.size());
    const auto start = Clock::now();
    for (std::size_t tower = 0; tower < m_towers.size(); ++tower) {
        ckks_matrix::compute_blas_ub_tower(
            m_towers[tower], u, reducers[tower], result.products[tower], kRows, kShared, kCols);
    }
    result.seconds = seconds_since(start, Clock::now());
    return result;
}

ProductResult run_split_m_only_product(
    const std::vector<std::int64_t> &u,
    const std::vector<std::vector<std::uint64_t>> &m_towers,
    const std::vector<ckks_matrix::MontgomeryReducer> &reducers) {
    std::vector<double> u_panel(kRows * kShared);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
    for (long long idx = 0; idx < static_cast<long long>(u.size()); ++idx) {
        u_panel[static_cast<std::size_t>(idx)] = static_cast<double>(u[static_cast<std::size_t>(idx)]);
    }

    ProductResult result;
    result.products.resize(m_towers.size());
    std::vector<double> m_panel(kShared * kCols);
    std::vector<double> product(kRows * kCols);

    const auto start = Clock::now();
    for (std::size_t tower = 0; tower < m_towers.size(); ++tower) {
        const auto &m = m_towers[tower];
        const auto &reducer = reducers[tower];
        const std::size_t m_digits = digit_count_for_bits(bit_count(reducer.modulus - 1));
        const auto weights = build_digit_weights(reducer, m_digits);
        result.products[tower].assign(kRows * kCols, 0);

        for (std::uint32_t m_digit = 0; m_digit < m_digits; ++m_digit) {
            build_unsigned_digit_panel(m, m_panel, m_digit);
            dgemm_um(u_panel, m_panel, product, kRows, kShared, kCols);
            accumulate_float_mod_product(product, result.products[tower], reducer, weights, m_digit);
        }
    }
    result.seconds = seconds_since(start, Clock::now());
    return result;
}

ProductResult run_exact_integer_product(
    const std::vector<std::int64_t> &u,
    const std::vector<std::vector<std::uint64_t>> &m_towers,
    const std::vector<ckks_matrix::MontgomeryReducer> &reducers) {
    std::vector<std::vector<std::uint64_t>> u_mont(m_towers.size());
    for (std::size_t tower = 0; tower < m_towers.size(); ++tower) {
        const auto &reducer = reducers[tower];
        u_mont[tower].resize(u.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(kThreads)
#endif
        for (long long idx = 0; idx < static_cast<long long>(u.size()); ++idx) {
            const std::size_t i = static_cast<std::size_t>(idx);
            u_mont[tower][i] = reducer.convert_scalar(ckks_matrix::signed_to_mod(u[i], reducer.modulus));
        }
    }

    ProductResult result;
    result.products.resize(m_towers.size());
    for (auto &out : result.products) {
        out.assign(kRows * kCols, 0);
    }

    const auto start = Clock::now();
    const std::size_t tower_count = m_towers.size();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(kThreads)
#endif
    for (long long task = 0; task < static_cast<long long>(tower_count * kRows); ++task) {
        const std::size_t tower = static_cast<std::size_t>(task) / kRows;
        const std::size_t row = static_cast<std::size_t>(task) % kRows;
        const auto &reducer = reducers[tower];
        const auto &m = m_towers[tower];
        const auto &u_row = u_mont[tower];
        auto &out = result.products[tower];
        for (std::size_t col = 0; col < kCols; ++col) {
            std::uint64_t acc = 0;
            for (std::size_t inner = 0; inner < kShared; ++inner) {
                const std::uint64_t prod = reducer.multiply_by_converted_scalar(
                    u_row[row * kShared + inner], m[inner * kCols + col]);
                acc = ckks_matrix::add_mod(acc, prod, reducer.modulus);
            }
            out[row * kCols + col] = acc;
        }
    }
    result.seconds = seconds_since(start, Clock::now());
    return result;
}

std::vector<std::uint64_t> make_ntt_poly_from_coeffs(
    const seal::SEALContext &context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>> &coeffs,
    std::size_t poly_modulus_degree) {
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    std::vector<std::uint64_t> poly(moduli.size() * poly_modulus_degree, 0);
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::size_t tower_base = tower * poly_modulus_degree;
        for (std::size_t i = 0; i < poly_modulus_degree; ++i) {
            poly[tower_base + i] = coeffs[tower][i] % moduli[tower];
        }
    }
    ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, poly.data());
    return poly;
}

std::vector<double> rescale_and_decode_ptct_output(
    const seal::SEALContext &context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>> &tower_products,
    long double output_scale) {
    const auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data()) {
        throw std::invalid_argument("cannot rescale PT-CT output at this level");
    }
    const auto next_parms_id = context_data->next_context_data()->parms_id();
    const auto next_moduli = ckks_matrix::coeff_moduli(context, next_parms_id);
    const std::uint64_t decode_modulus = next_moduli.front();
    const std::size_t current_towers = tower_products.size();
    const std::size_t strip_count = kRows / kRowsPerCiphertext;
    std::vector<double> decoded(kRows * kCols, 0.0);

#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(kThreads)
#endif
    for (long long strip_ll = 0; strip_ll < static_cast<long long>(strip_count); ++strip_ll) {
        const std::size_t strip = static_cast<std::size_t>(strip_ll);
        std::vector<std::vector<std::uint64_t>> coeffs(
            current_towers, std::vector<std::uint64_t>(kPolyDegree, 0));
        for (std::size_t tower = 0; tower < current_towers; ++tower) {
            for (std::size_t row_in_strip = 0; row_in_strip < kRowsPerCiphertext; ++row_in_strip) {
                const std::size_t row = strip * kRowsPerCiphertext + row_in_strip;
                for (std::size_t col = 0; col < kCols; ++col) {
                    coeffs[tower][col * kRowsPerCiphertext + row_in_strip] =
                        tower_products[tower][row * kCols + col];
                }
            }
        }

        std::vector<std::uint64_t> rescaled = ckks_matrix::rescale_ntt_poly_to_next(
            context, parms_id, make_ntt_poly_from_coeffs(context, parms_id, coeffs, kPolyDegree));
        ckks_matrix::transform_poly_from_ntt_inplace(context, next_parms_id, rescaled.data());

        for (std::size_t row_in_strip = 0; row_in_strip < kRowsPerCiphertext; ++row_in_strip) {
            const std::size_t row = strip * kRowsPerCiphertext + row_in_strip;
            for (std::size_t col = 0; col < kCols; ++col) {
                const std::uint64_t value = rescaled[col * kRowsPerCiphertext + row_in_strip];
                decoded[row * kCols + col] =
                    static_cast<double>(static_cast<long double>(
                        ckks_matrix::centered_from_mod(value, decode_modulus)) / output_scale);
            }
        }
    }
    return decoded;
}

TimedResult run_full_ptct_case(
    const std::string &name,
    const seal::SEALContext &context,
    const std::vector<double> &plain_reference,
    const std::vector<std::int64_t> &encoded_u,
    const std::vector<std::vector<std::uint64_t>> &m_towers,
    const std::vector<ckks_matrix::MontgomeryReducer> &reducers,
    long double output_scale,
    ProductResult (*product_fn)(const std::vector<std::int64_t> &,
                                const std::vector<std::vector<std::uint64_t>> &,
                                const std::vector<ckks_matrix::MontgomeryReducer> &)) {
    const auto start = Clock::now();
    ProductResult product = product_fn(encoded_u, m_towers, reducers);
    const auto decoded = rescale_and_decode_ptct_output(
        context, context.first_parms_id(), product.products, output_scale);
    const double total_seconds = seconds_since(start, Clock::now());

    TimedResult result;
    result.name = name;
    result.seconds = total_seconds;
    long double sum_sq = 0.0L;
    long double max_abs = 0.0L;
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const long double diff = static_cast<long double>(decoded[i]) -
                                 static_cast<long double>(plain_reference[i]);
        sum_sq += diff * diff;
        max_abs = std::max(max_abs, std::fabs(diff));
    }
    result.mse = sum_sq / static_cast<long double>(decoded.size());
    result.max_abs_error = max_abs;
    std::cout << "  " << name << " product_core=" << std::fixed << std::setprecision(6)
              << product.seconds << " s, rescale/decode=" << (total_seconds - product.seconds) << " s\n";
    return result;
}

double run_plain_fp64_gemm(const std::vector<double> &u_real,
                           const std::vector<double> &m_real,
                           std::vector<double> &plain_reference) {
    plain_reference.assign(kRows * kCols, 0.0);
    const auto start = Clock::now();
    dgemm_um(u_real, m_real, plain_reference, kRows, kShared, kCols);
    const auto end = Clock::now();
    volatile double sink = plain_reference[0];
    (void)sink;
    return seconds_since(start, end);
}

void print_result(const TimedResult &result) {
    std::cout << std::left << std::setw(34) << result.name
              << " time=" << std::right << std::setw(10) << std::fixed << std::setprecision(6)
              << result.seconds << " s"
              << "  MSE=" << std::scientific << std::setprecision(6) << result.mse
              << "  max_abs=" << result.max_abs_error << "\n";
}

}  // namespace

int main() {
#if !defined(CKKS_MATRIX_USE_OPENBLAS)
    std::cerr << "demo_test_GEMM requires OpenBLAS." << std::endl;
    return 1;
#else
    set_worker_threads();

    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(kPolyDegree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(kPolyDegree, {60, 40, 60}));
    seal::SEALContext context(parms);
    const auto &coeff_modulus = context.first_context_data()->parms().coeff_modulus();
    std::vector<std::uint64_t> moduli;
    moduli.reserve(coeff_modulus.size());
    for (const auto &prime : coeff_modulus) {
        moduli.push_back(prime.value());
    }
    const auto reducers = ckks_matrix::build_reducers(moduli);

    const long double input_scale = std::ldexp(1.0L, kScaleBits);
    const long double plain_scale = static_cast<long double>(moduli.back());
    const long double output_scale = input_scale * plain_scale / static_cast<long double>(moduli.back());

    std::cout << "demo_test_GEMM: one full PT-CT pass for each modular UM backend\n";
    std::cout << "CKKS N=" << kPolyDegree << ", coeff_modulus_bits={60,40,60}, input scale=2^"
              << kScaleBits << ", threads=" << kThreads << "\n";
    std::cout << "Matrix shape: U(" << kRows << "," << kShared << ") * M("
              << kShared << "," << kCols << ")\n";
    std::cout << "PT encoding scale uses the current last RNS prime, matching Algorithm 2.\n";
    std::cout << "Each backend runs: encode inputs -> U*M mod Q -> CKKS rescale_to_next -> decode.\n\n";

    const auto u_real = make_real_matrix(kRows * kShared, 0.25, 0xA24BAED4963EE407ULL);
    const auto m_real = make_real_matrix(kShared * kCols, 0.25, 0x9FB21C651E98DF25ULL);
    const auto encoded_u = encode_plain_u(u_real, plain_scale);
    const auto m_towers = encode_cipher_m_towers(m_real, input_scale, moduli);

    std::vector<double> plain_reference;
    const double plain_seconds = run_plain_fp64_gemm(u_real, m_real, plain_reference);
    std::cout << std::left << std::setw(34) << "Plain FP64 GEMM"
              << " time=" << std::right << std::setw(10) << std::fixed << std::setprecision(6)
              << plain_seconds << " s"
              << "  MSE=N/A  max_abs=N/A\n";

    const auto split_both = run_full_ptct_case(
        "Split U and M + BLAS", context, plain_reference, encoded_u, m_towers, reducers,
        output_scale, run_split_u_and_m_product);
    const auto split_m = run_full_ptct_case(
        "Split M only + BLAS", context, plain_reference, encoded_u, m_towers, reducers,
        output_scale, run_split_m_only_product);
    const auto exact = run_full_ptct_case(
        "Exact integer no BLAS", context, plain_reference, encoded_u, m_towers, reducers,
        output_scale, run_exact_integer_product);

    print_result(split_both);
    print_result(split_m);
    print_result(exact);

    return 0;
#endif
}
