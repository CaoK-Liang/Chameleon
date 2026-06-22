#include "rlwe_batch_ccmm.hpp"

#include "blas_ppmm.hpp"
#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"

#include <seal/util/iterator.h>
#include <seal/util/ntt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ckks_matrix {
namespace {

using Clock = std::chrono::steady_clock;

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
using ccmm_blas_dimension_t = f77_int;
#else
using ccmm_blas_dimension_t = blasint;
#endif
#endif

struct RkMatrix {
    std::size_t dim = 0;
    std::size_t subring_degree = 0;
    seal::parms_id_type parms_id{};
    std::vector<std::vector<std::uint64_t>> towers;
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::size_t log2_power_of_two(std::size_t value) {
    std::size_t result = 0;
    while ((std::size_t{1} << result) < value) {
        ++result;
    }
    return result;
}

std::uint64_t inverse_mod(std::uint64_t value, std::uint64_t modulus) {
    std::int64_t t = 0;
    std::int64_t new_t = 1;
    std::int64_t r = static_cast<std::int64_t>(modulus);
    std::int64_t new_r = static_cast<std::int64_t>(value % modulus);
    while (new_r != 0) {
        const std::int64_t quotient = r / new_r;
        const std::int64_t next_t = t - quotient * new_t;
        t = new_t;
        new_t = next_t;
        const std::int64_t next_r = r - quotient * new_r;
        r = new_r;
        new_r = next_r;
    }
    if (r != 1) {
        throw std::invalid_argument("value is not invertible modulo modulus");
    }
    if (t < 0) {
        t += static_cast<std::int64_t>(modulus);
    }
    return static_cast<std::uint64_t>(t);
}

const seal::SEALContext::ContextData &context_data_for(
    const seal::SEALContext &context, seal::parms_id_type parms_id) {
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid parms_id");
    }
    return *data;
}

void ensure_coeff_form(const seal::SEALContext &context, seal::Ciphertext &ct) {
    if (!ct.is_ntt_form()) {
        return;
    }
    for (std::size_t poly = 0; poly < ct.size(); ++poly) {
        transform_poly_from_ntt_inplace(context, ct.parms_id(), ct.data(poly));
    }
    ct.is_ntt_form() = false;
}

void ensure_ntt_form(const seal::SEALContext &context, seal::Ciphertext &ct) {
    if (ct.is_ntt_form()) {
        return;
    }
    for (std::size_t poly = 0; poly < ct.size(); ++poly) {
        transform_poly_to_ntt_inplace(context, ct.parms_id(), ct.data(poly));
    }
    ct.is_ntt_form() = true;
}

void add_inplace_coeff(const seal::SEALContext &context, seal::Ciphertext &lhs,
                       const seal::Ciphertext &rhs) {
    if (lhs.parms_id() != rhs.parms_id() || lhs.size() != rhs.size() ||
        lhs.is_ntt_form() || rhs.is_ntt_form()) {
        throw std::invalid_argument("coefficient ciphertext add shape mismatch");
    }
    const auto &data = context_data_for(context, lhs.parms_id());
    const std::size_t degree = data.parms().poly_modulus_degree();
    const auto &moduli = data.parms().coeff_modulus();
    for (std::size_t poly = 0; poly < lhs.size(); ++poly) {
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower].value();
            auto *dst = lhs.data(poly) + tower * degree;
            const auto *src = rhs.data(poly) + tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                dst[i] = add_mod(dst[i], src[i], modulus);
            }
        }
    }
}

void sub_inplace_coeff(const seal::SEALContext &context, seal::Ciphertext &lhs,
                       const seal::Ciphertext &rhs) {
    if (lhs.parms_id() != rhs.parms_id() || lhs.size() != rhs.size() ||
        lhs.is_ntt_form() || rhs.is_ntt_form()) {
        throw std::invalid_argument("coefficient ciphertext sub shape mismatch");
    }
    const auto &data = context_data_for(context, lhs.parms_id());
    const std::size_t degree = data.parms().poly_modulus_degree();
    const auto &moduli = data.parms().coeff_modulus();
    for (std::size_t poly = 0; poly < lhs.size(); ++poly) {
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower].value();
            auto *dst = lhs.data(poly) + tower * degree;
            const auto *src = rhs.data(poly) + tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                dst[i] = sub_mod(dst[i], src[i], modulus);
            }
        }
    }
}

void multiply_inverse_inplace_coeff(const seal::SEALContext &context,
                                    seal::Ciphertext &ct,
                                    std::uint64_t denominator) {
    if (ct.is_ntt_form()) {
        throw std::invalid_argument("scalar multiply expects coefficient form");
    }
    const auto &data = context_data_for(context, ct.parms_id());
    const std::size_t degree = data.parms().poly_modulus_degree();
    const auto &moduli = data.parms().coeff_modulus();
    for (std::size_t poly = 0; poly < ct.size(); ++poly) {
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower].value();
            const std::uint64_t factor = inverse_mod(denominator, modulus);
            auto *dst = ct.data(poly) + tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                dst[i] = static_cast<std::uint64_t>(
                    (static_cast<unsigned __int128>(dst[i]) * factor) % modulus);
            }
        }
    }
}

void multiply_monomial_inplace_coeff(const seal::SEALContext &context,
                                     seal::Ciphertext &ct,
                                     std::size_t exponent) {
    if (ct.is_ntt_form()) {
        throw std::invalid_argument("monomial multiply expects coefficient form");
    }
    const auto &data = context_data_for(context, ct.parms_id());
    const std::size_t degree = data.parms().poly_modulus_degree();
    const auto &moduli = data.parms().coeff_modulus();
    const std::size_t exp_mod = exponent % (2 * degree);
    const bool exponent_negates = exp_mod >= degree;
    const std::size_t shift = exp_mod % degree;
    if (shift == 0 && !exponent_negates) {
        return;
    }

    std::vector<std::uint64_t> temp(degree);
    for (std::size_t poly = 0; poly < ct.size(); ++poly) {
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower].value();
            auto *coeffs = ct.data(poly) + tower * degree;
            std::fill(temp.begin(), temp.end(), 0);
            for (std::size_t i = 0; i < degree; ++i) {
                const std::size_t raw = i + shift;
                const std::size_t dst = raw >= degree ? raw - degree : raw;
                const bool negates = exponent_negates ^ (raw >= degree);
                const std::uint64_t value = coeffs[i];
                temp[dst] = negates && value != 0 ? modulus - value : value;
            }
            std::copy(temp.begin(), temp.end(), coeffs);
        }
    }
}

std::size_t signed_exponent(std::size_t exponent, int sign, std::size_t ring_degree) {
    const std::size_t modulus = 2 * ring_degree;
    const std::size_t reduced = exponent % modulus;
    if (sign >= 0 || reduced == 0) {
        return reduced;
    }
    return modulus - reduced;
}

std::vector<double> sinc_local_slot_encode(
    const std::vector<std::complex<double>> &slots) {
    const std::size_t slot_count = slots.size();
    const std::size_t subring_degree = 2 * slot_count;
    constexpr double pi = 3.141592653589793238462643383279502884;
    std::vector<std::complex<double>> values(subring_degree);
    for (std::size_t t = 0; t < slot_count; ++t) {
        values[t] = slots[t];
        values[subring_degree - 1 - t] = std::conj(slots[t]);
    }

    std::vector<double> coeffs(subring_degree, 0.0);
    for (std::size_t n = 0; n < subring_degree; ++n) {
        std::complex<double> sum(0.0, 0.0);
        for (std::size_t t = 0; t < subring_degree; ++t) {
            const double angle =
                -pi * static_cast<double>((2 * t + 1) * n) / static_cast<double>(subring_degree);
            sum += values[t] * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        coeffs[n] = (sum / static_cast<double>(subring_degree)).real();
    }
    return coeffs;
}

std::vector<std::complex<double>> sinc_local_slot_decode(
    const std::vector<double> &coeffs) {
    const std::size_t subring_degree = coeffs.size();
    const std::size_t slot_count = subring_degree / 2;
    constexpr double pi = 3.141592653589793238462643383279502884;
    std::vector<std::complex<double>> slots(slot_count);
    for (std::size_t t = 0; t < slot_count; ++t) {
        std::complex<double> value(0.0, 0.0);
        for (std::size_t n = 0; n < subring_degree; ++n) {
            const double angle =
                pi * static_cast<double>((2 * t + 1) * n) / static_cast<double>(subring_degree);
            value += coeffs[n] * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        slots[t] = value;
    }
    return slots;
}

void validate_columns(const seal::SEALContext &context,
                      const std::vector<seal::Ciphertext> &columns,
                      std::size_t dim) {
    if (!is_power_of_two(dim) || columns.size() != dim) {
        throw std::invalid_argument("batch CCMM expects dim power-of-two columns");
    }
    if (columns.empty()) {
        throw std::invalid_argument("empty ciphertext matrix");
    }
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    if (ring_degree % dim != 0) {
        throw std::invalid_argument("matrix dim must divide ring degree");
    }
    for (const auto &ct : columns) {
        if (ct.parms_id() != columns.front().parms_id() || ct.size() != 2) {
            throw std::invalid_argument("ciphertext columns must have matching level and size two");
        }
    }
}

std::vector<seal::Ciphertext> tweak_subring_coeff(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &input,
    std::size_t subring_degree,
    int sign) {
    const std::size_t dim = input.size();
    if (dim == 1) {
        return {input.front()};
    }
    if (!is_power_of_two(dim)) {
        throw std::invalid_argument("TWEAK subring input count must be power of two");
    }
    const auto &data = context_data_for(context, input.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();

    std::vector<seal::Ciphertext> even(dim / 2);
    std::vector<seal::Ciphertext> odd(dim / 2);
    #pragma omp parallel for schedule(static) if(dim >= 16)
    for (long long j_raw = 0; j_raw < static_cast<long long>(dim / 2); ++j_raw) {
        const std::size_t j = static_cast<std::size_t>(j_raw);
        even[j] = input[2 * j];
        odd[j] = input[2 * j + 1];
    }
    auto even_aux = tweak_subring_coeff(context, even, 2 * subring_degree, sign);
    auto odd_aux = tweak_subring_coeff(context, odd, 2 * subring_degree, sign);

    std::vector<seal::Ciphertext> output(dim);
    for (std::size_t j = 0; j < dim / 2; ++j) {
        seal::Ciphertext odd_term = odd_aux[j];
        multiply_monomial_inplace_coeff(
            context, odd_term, signed_exponent(2 * subring_degree * j, sign, ring_degree));
        output[j] = even_aux[j];
        add_inplace_coeff(context, output[j], odd_term);
        output[j + dim / 2] = even_aux[j];
        sub_inplace_coeff(context, output[j + dim / 2], odd_term);
    }
    return output;
}

std::vector<seal::Ciphertext> cmt_subring(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t dim) {
    validate_columns(context, columns, dim);
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t subring_degree = ring_degree / dim;

    std::vector<seal::Ciphertext> prepared = columns;
    #pragma omp parallel for schedule(static)
    for (long long i_raw = 0; i_raw < static_cast<long long>(dim); ++i_raw) {
        const std::size_t i = static_cast<std::size_t>(i_raw);
        ensure_coeff_form(context, prepared[i]);
        multiply_monomial_inplace_coeff(context, prepared[i], i);
    }

    auto aux = tweak_subring_coeff(context, prepared, subring_degree, 1);
    std::vector<seal::Ciphertext> aux_prime(dim);
    const std::uint64_t modulus = static_cast<std::uint64_t>(2 * ring_degree);

    #pragma omp parallel for schedule(static)
    for (long long t_raw = 0; t_raw < static_cast<long long>(dim); ++t_raw) {
        const std::size_t t = static_cast<std::size_t>(t_raw);
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        const std::uint64_t galois_elt =
            static_cast<std::uint64_t>(2 * subring_degree * t + 1) % modulus;
        const std::uint64_t inv = inverse_mod(galois_elt, modulus);
        const std::size_t source_index =
            static_cast<std::size_t>(((inv + modulus - 1) % modulus) / (2 * subring_degree));
        if (source_index >= dim) {
            throw std::logic_error("invalid CMT source index");
        }
        aux_prime[t] = aux[source_index];
        multiply_inverse_inplace_coeff(context, aux_prime[t], static_cast<std::uint64_t>(dim));
        ensure_ntt_form(context, aux_prime[t]);
        if (galois_elt != 1) {
            evaluator.apply_galois_inplace(
                aux_prime[t], static_cast<std::uint32_t>(galois_elt), galois_keys);
        }
        ensure_coeff_form(context, aux_prime[t]);
    }

    auto tweaked = tweak_subring_coeff(context, aux_prime, subring_degree, -1);
    #pragma omp parallel for schedule(static)
    for (long long i_raw = 0; i_raw < static_cast<long long>(dim); ++i_raw) {
        const std::size_t i = static_cast<std::size_t>(i_raw);
        multiply_monomial_inplace_coeff(context, tweaked[i], (2 * ring_degree - i) % (2 * ring_degree));
        ensure_ntt_form(context, tweaked[i]);
    }
    return tweaked;
}

std::size_t rk_index(const RkMatrix &matrix, std::size_t row, std::size_t col, std::size_t coeff) {
    return (row * matrix.dim + col) * matrix.subring_degree + coeff;
}

RkMatrix make_zero_rk_matrix(const seal::SEALContext &context,
                             seal::parms_id_type parms_id,
                             std::size_t dim) {
    const auto &data = context_data_for(context, parms_id);
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t subring_degree = ring_degree / dim;
    RkMatrix result;
    result.dim = dim;
    result.subring_degree = subring_degree;
    result.parms_id = parms_id;
    result.towers.assign(data.parms().coeff_modulus().size(),
                         std::vector<std::uint64_t>(dim * dim * subring_degree, 0));
    return result;
}

RkMatrix component_to_rk_matrix(const seal::SEALContext &context,
                                const std::vector<seal::Ciphertext> &columns,
                                std::size_t dim,
                                std::size_t component) {
    validate_columns(context, columns, dim);
    if (component >= 2) {
        throw std::invalid_argument("component must be 0 or 1");
    }
    RkMatrix result = make_zero_rk_matrix(context, columns.front().parms_id(), dim);
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const auto &moduli = data.parms().coeff_modulus();
    std::vector<seal::Ciphertext> coeff_columns = columns;
    #pragma omp parallel for schedule(static)
    for (long long col = 0;
         col < static_cast<long long>(coeff_columns.size()); ++col) {
        ensure_coeff_form(context, coeff_columns[static_cast<std::size_t>(col)]);
    }
    #pragma omp parallel for schedule(static)
    for (long long col_raw = 0; col_raw < static_cast<long long>(dim); ++col_raw) {
        const std::size_t col = static_cast<std::size_t>(col_raw);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const auto *poly = coeff_columns[col].data(component) + tower * ring_degree;
            auto &dst = result.towers[tower];
            for (std::size_t row = 0; row < dim; ++row) {
                for (std::size_t h = 0; h < result.subring_degree; ++h) {
                    dst[rk_index(result, row, col, h)] = poly[row + h * dim];
                }
            }
        }
    }
    return result;
}

std::vector<seal::Ciphertext> matrices_to_ciphertexts(
    const seal::SEALContext &context,
    const RkMatrix &c0,
    const RkMatrix &c1,
    double scale) {
    if (c0.dim != c1.dim || c0.subring_degree != c1.subring_degree || c0.parms_id != c1.parms_id ||
        c0.towers.size() != c1.towers.size()) {
        throw std::invalid_argument("RkMatrix component shape mismatch");
    }
    const auto &data = context_data_for(context, c0.parms_id);
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t tower_count = data.parms().coeff_modulus().size();
    std::vector<seal::Ciphertext> columns(c0.dim);
    #pragma omp parallel for schedule(static)
    for (long long col_raw = 0;
         col_raw < static_cast<long long>(c0.dim); ++col_raw) {
        const std::size_t col = static_cast<std::size_t>(col_raw);
        std::vector<std::vector<std::uint64_t>> c0_coeffs(
            tower_count, std::vector<std::uint64_t>(ring_degree, 0));
        std::vector<std::vector<std::uint64_t>> c1_coeffs(
            tower_count, std::vector<std::uint64_t>(ring_degree, 0));
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            for (std::size_t row = 0; row < c0.dim; ++row) {
                for (std::size_t h = 0; h < c0.subring_degree; ++h) {
                    const std::size_t coeff_index = row + h * c0.dim;
                    c0_coeffs[tower][coeff_index] = c0.towers[tower][rk_index(c0, row, col, h)];
                    c1_coeffs[tower][coeff_index] = c1.towers[tower][rk_index(c1, row, col, h)];
                }
            }
        }
        columns[col] = make_ciphertext_from_coeff_polys(
            context, c0.parms_id, c0_coeffs, c1_coeffs, scale);
    }
    return columns;
}

RkMatrix transpose_rk_matrix(const RkMatrix &input) {
    RkMatrix result = input;
    for (auto &tower : result.towers) {
        std::fill(tower.begin(), tower.end(), 0);
    }
    #pragma omp parallel for schedule(static)
    for (long long tower_raw = 0;
         tower_raw < static_cast<long long>(input.towers.size()); ++tower_raw) {
        const std::size_t tower = static_cast<std::size_t>(tower_raw);
        for (std::size_t row = 0; row < input.dim; ++row) {
            for (std::size_t col = 0; col < input.dim; ++col) {
                for (std::size_t h = 0; h < input.subring_degree; ++h) {
                    result.towers[tower][rk_index(result, col, row, h)] =
                        input.towers[tower][rk_index(input, row, col, h)];
                }
            }
        }
    }
    return result;
}

RkMatrix add_rk_matrix(const seal::SEALContext &context, const RkMatrix &lhs, const RkMatrix &rhs) {
    if (lhs.dim != rhs.dim || lhs.subring_degree != rhs.subring_degree || lhs.parms_id != rhs.parms_id ||
        lhs.towers.size() != rhs.towers.size()) {
        throw std::invalid_argument("RkMatrix add shape mismatch");
    }
    RkMatrix result = lhs;
    const auto &data = context_data_for(context, lhs.parms_id);
    const auto &moduli = data.parms().coeff_modulus();
    #pragma omp parallel for schedule(static)
    for (long long tower_raw = 0;
         tower_raw < static_cast<long long>(lhs.towers.size()); ++tower_raw) {
        const std::size_t tower = static_cast<std::size_t>(tower_raw);
        const std::uint64_t modulus = moduli[tower].value();
        for (std::size_t i = 0; i < lhs.towers[tower].size(); ++i) {
            result.towers[tower][i] = add_mod(lhs.towers[tower][i], rhs.towers[tower][i], modulus);
        }
    }
    return result;
}

std::vector<seal::util::NTTTables> make_subring_ntt_tables(
    const seal::SEALContext &context,
    seal::parms_id_type parms_id,
    std::size_t subring_degree) {
    const auto &data = context_data_for(context, parms_id);
    const int log_k = static_cast<int>(log2_power_of_two(subring_degree));
    std::vector<seal::util::NTTTables> tables;
    tables.reserve(data.parms().coeff_modulus().size());
    for (const auto &modulus : data.parms().coeff_modulus()) {
        tables.emplace_back(log_k, modulus);
    }
    return tables;
}

void transform_rk_entries_to_ntt(RkMatrix &matrix,
                                 const std::vector<seal::util::NTTTables> &tables) {
    const std::size_t entry_count = matrix.dim * matrix.dim;
    #pragma omp parallel for collapse(2) schedule(static)
    for (long long tower_raw = 0;
         tower_raw < static_cast<long long>(matrix.towers.size()); ++tower_raw) {
        for (long long entry_raw = 0;
             entry_raw < static_cast<long long>(entry_count); ++entry_raw) {
            const std::size_t tower = static_cast<std::size_t>(tower_raw);
            const std::size_t entry = static_cast<std::size_t>(entry_raw);
            auto &data = matrix.towers[tower];
            seal::util::ntt_negacyclic_harvey(
                seal::util::CoeffIter(data.data() + entry * matrix.subring_degree),
                tables[tower]);
        }
    }
}

void transform_rk_entries_from_ntt(RkMatrix &matrix,
                                   const std::vector<seal::util::NTTTables> &tables) {
    const std::size_t entry_count = matrix.dim * matrix.dim;
    #pragma omp parallel for collapse(2) schedule(static)
    for (long long tower_raw = 0;
         tower_raw < static_cast<long long>(matrix.towers.size()); ++tower_raw) {
        for (long long entry_raw = 0;
             entry_raw < static_cast<long long>(entry_count); ++entry_raw) {
            const std::size_t tower = static_cast<std::size_t>(tower_raw);
            const std::size_t entry = static_cast<std::size_t>(entry_raw);
            auto &data = matrix.towers[tower];
            seal::util::inverse_ntt_negacyclic_harvey(
                seal::util::CoeffIter(data.data() + entry * matrix.subring_degree),
                tables[tower]);
        }
    }
}

std::size_t bit_count_uint64(std::uint64_t value) {
    std::size_t bits = 0;
    while (value != 0) {
        ++bits;
        value >>= 1;
    }
    return std::max<std::size_t>(bits, 1);
}

#if defined(CKKS_MATRIX_USE_OPENBLAS)
std::vector<std::uint64_t> build_digit_weights(
    const MontgomeryReducer &reducer,
    std::uint64_t digit_base,
    std::size_t count) {
    std::vector<std::uint64_t> weights(count, 1);
    if (count == 0) {
        return weights;
    }
    const std::uint64_t base_mod = digit_base % reducer.modulus;
    for (std::size_t i = 1; i < count; ++i) {
        weights[i] = reducer.multiply(weights[i - 1], base_mod);
    }
    return weights;
}

void build_frequency_digit_panel(
    const RkMatrix &matrix,
    const std::vector<std::uint64_t> &tower_data,
    std::vector<double> &panel,
    std::size_t freq,
    std::uint32_t digit,
    std::uint64_t digit_base) {
    const std::uint32_t shift = 20U * digit;
    const std::uint64_t mask = digit_base - 1;
    for (std::size_t row = 0; row < matrix.dim; ++row) {
        for (std::size_t col = 0; col < matrix.dim; ++col) {
            panel[row * matrix.dim + col] = static_cast<double>(
                (tower_data[rk_index(matrix, row, col, freq)] >> shift) & mask);
        }
    }
}

void multiply_frequency_blas(
    const RkMatrix &lhs,
    const RkMatrix &rhs,
    RkMatrix &result,
    std::size_t tower,
    std::size_t freq,
    const MontgomeryReducer &reducer) {
    constexpr std::uint64_t digit_base = 1ULL << 20;
    constexpr std::uint32_t digit_bits = 20;
    const std::size_t dim = lhs.dim;
    const std::size_t digit_count =
        (bit_count_uint64(reducer.modulus - 1) + digit_bits - 1) / digit_bits;
    const auto weights = build_digit_weights(reducer, digit_base, 2 * digit_count - 1);

    std::vector<double> lhs_panel(dim * dim);
    std::vector<double> rhs_panel(dim * dim);
    std::vector<double> product(dim * dim);
    std::vector<std::uint64_t> accum(dim * dim, 0);

    const auto &lhs_tower = lhs.towers[tower];
    const auto &rhs_tower = rhs.towers[tower];
    for (std::uint32_t lhs_digit = 0; lhs_digit < digit_count; ++lhs_digit) {
        build_frequency_digit_panel(lhs, lhs_tower, lhs_panel, freq, lhs_digit, digit_base);
        for (std::uint32_t rhs_digit = 0; rhs_digit < digit_count; ++rhs_digit) {
            build_frequency_digit_panel(rhs, rhs_tower, rhs_panel, freq, rhs_digit, digit_base);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<ccmm_blas_dimension_t>(dim),
                        static_cast<ccmm_blas_dimension_t>(dim),
                        static_cast<ccmm_blas_dimension_t>(dim), 1.0,
                        lhs_panel.data(),
                        static_cast<ccmm_blas_dimension_t>(dim),
                        rhs_panel.data(),
                        static_cast<ccmm_blas_dimension_t>(dim),
                        0.0, product.data(),
                        static_cast<ccmm_blas_dimension_t>(dim));

            const std::size_t weight_index =
                static_cast<std::size_t>(lhs_digit) + static_cast<std::size_t>(rhs_digit);
            const bool unit_weight = weight_index == 0;
            const std::uint64_t weight = weights[weight_index];
            for (std::size_t idx = 0; idx < product.size(); ++idx) {
                const auto rounded = static_cast<std::int64_t>(std::llround(product[idx]));
                const std::uint64_t residue = signed_to_mod(rounded, reducer.modulus);
                const std::uint64_t weighted =
                    unit_weight ? residue : reducer.multiply(weight, residue);
                accum[idx] = add_mod(accum[idx], weighted, reducer.modulus);
            }
        }
    }

    auto &dst = result.towers[tower];
    for (std::size_t row = 0; row < dim; ++row) {
        for (std::size_t col = 0; col < dim; ++col) {
            dst[rk_index(result, row, col, freq)] = accum[row * dim + col];
        }
    }
}
#endif

void multiply_frequency_schoolbook(
    const RkMatrix &lhs,
    const RkMatrix &rhs,
    RkMatrix &result,
    std::size_t tower,
    std::size_t freq,
    const MontgomeryReducer &reducer) {
    const auto &a = lhs.towers[tower];
    const auto &b = rhs.towers[tower];
    auto &c = result.towers[tower];
    for (std::size_t i = 0; i < lhs.dim; ++i) {
        for (std::size_t h = 0; h < lhs.dim; ++h) {
            const std::uint64_t a_value = a[rk_index(lhs, i, h, freq)];
            if (a_value == 0) {
                continue;
            }
            const std::uint64_t a_mont = reducer.convert_scalar(a_value);
            for (std::size_t j = 0; j < lhs.dim; ++j) {
                const std::uint64_t prod = reducer.multiply_by_converted_scalar(
                    a_mont, b[rk_index(rhs, h, j, freq)]);
                auto &dst = c[rk_index(result, i, j, freq)];
                dst = add_mod(dst, prod, reducer.modulus);
            }
        }
    }
}

RkMatrix multiply_rk_matrix(const seal::SEALContext &context, const RkMatrix &lhs, const RkMatrix &rhs) {
    if (lhs.dim != rhs.dim || lhs.subring_degree != rhs.subring_degree || lhs.parms_id != rhs.parms_id ||
        lhs.towers.size() != rhs.towers.size()) {
        throw std::invalid_argument("RkMatrix multiply shape mismatch");
    }
    RkMatrix lhs_ntt = lhs;
    RkMatrix rhs_ntt = rhs;
    RkMatrix result = make_zero_rk_matrix(context, lhs.parms_id, lhs.dim);
    const auto &ctx_data = context_data_for(context, lhs.parms_id);
    const auto &moduli = ctx_data.parms().coeff_modulus();
    const auto tables = make_subring_ntt_tables(context, lhs.parms_id, lhs.subring_degree);
    transform_rk_entries_to_ntt(lhs_ntt, tables);
    transform_rk_entries_to_ntt(rhs_ntt, tables);

#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const int previous_blas_threads = get_blas_thread_count();
    set_blas_thread_count(1);
#endif
    #pragma omp parallel for collapse(2) schedule(static)
    for (long long tower_raw = 0;
         tower_raw < static_cast<long long>(lhs.towers.size()); ++tower_raw) {
        for (long long freq_raw = 0;
             freq_raw < static_cast<long long>(lhs.subring_degree); ++freq_raw) {
            const std::size_t tower = static_cast<std::size_t>(tower_raw);
            const std::size_t freq = static_cast<std::size_t>(freq_raw);
            const MontgomeryReducer reducer(moduli[tower].value());
#if defined(CKKS_MATRIX_USE_OPENBLAS)
            if (lhs.dim >= 16) {
                multiply_frequency_blas(lhs_ntt, rhs_ntt, result, tower, freq, reducer);
            }
            else
#endif
            {
                multiply_frequency_schoolbook(lhs_ntt, rhs_ntt, result, tower, freq, reducer);
            }
        }
    }
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    set_blas_thread_count(previous_blas_threads);
#endif

    transform_rk_entries_from_ntt(result, tables);
    return result;
}

std::pair<RkMatrix, RkMatrix> cmt_column_to_row(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const RkMatrix &b,
    const RkMatrix &a,
    double scale) {
    auto ciphers = matrices_to_ciphertexts(context, b, a, scale);
    auto transposed = cmt_subring(context, galois_keys, ciphers, b.dim);
    RkMatrix bt = component_to_rk_matrix(context, transposed, b.dim, 0);
    RkMatrix at = component_to_rk_matrix(context, transposed, b.dim, 1);
    return {transpose_rk_matrix(bt), transpose_rk_matrix(at)};
}

std::pair<RkMatrix, RkMatrix> cmt_row_to_column(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const RkMatrix &b_row,
    const RkMatrix &a_row,
    double scale) {
    auto ciphers = matrices_to_ciphertexts(
        context, transpose_rk_matrix(b_row), transpose_rk_matrix(a_row), scale);
    auto transposed = cmt_subring(context, galois_keys, ciphers, b_row.dim);
    RkMatrix b_col = component_to_rk_matrix(context, transposed, b_row.dim, 0);
    RkMatrix a_col = component_to_rk_matrix(context, transposed, b_row.dim, 1);
    return {b_col, a_col};
}

seal::Ciphertext make_relin_input_from_c2(
    const seal::SEALContext &context,
    const RkMatrix &c2,
    std::size_t col,
    double scale) {
    const auto &data = context_data_for(context, c2.parms_id);
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t tower_count = data.parms().coeff_modulus().size();
    seal::Ciphertext result(context, c2.parms_id, 3);
    result.resize(context, c2.parms_id, 3);
    result.is_ntt_form() = false;
    result.scale() = scale;
    for (std::size_t poly = 0; poly < 3; ++poly) {
        std::fill(result.data(poly), result.data(poly) + ring_degree * tower_count, 0);
    }
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        auto *dst = result.data(2) + tower * ring_degree;
        for (std::size_t row = 0; row < c2.dim; ++row) {
            for (std::size_t h = 0; h < c2.subring_degree; ++h) {
                dst[row + h * c2.dim] = c2.towers[tower][rk_index(c2, row, col, h)];
            }
        }
    }
    for (std::size_t poly = 0; poly < 3; ++poly) {
        transform_poly_to_ntt_inplace(context, c2.parms_id, result.data(poly));
    }
    result.is_ntt_form() = true;
    return result;
}

std::pair<RkMatrix, RkMatrix> relinearize_d3(
    const seal::SEALContext &context,
    const seal::RelinKeys &relin_keys,
    const RkMatrix &d3,
    double scale) {
    std::vector<seal::Ciphertext> relined(d3.dim);
    #pragma omp parallel for schedule(static)
    for (long long col_raw = 0;
         col_raw < static_cast<long long>(d3.dim); ++col_raw) {
        const std::size_t col = static_cast<std::size_t>(col_raw);
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        seal::Ciphertext ct = make_relin_input_from_c2(context, d3, col, scale);
        evaluator.relinearize_inplace(ct, relin_keys);
        relined[col] = std::move(ct);
    }
    return {component_to_rk_matrix(context, relined, d3.dim, 0),
            component_to_rk_matrix(context, relined, d3.dim, 1)};
}

std::vector<seal::Ciphertext> combine_and_rescale(
    const seal::SEALContext &context,
    const RkMatrix &d0,
    const RkMatrix &d1,
    const RkMatrix &d2,
    const RkMatrix &e0,
    const RkMatrix &e1,
    double scale) {
    RkMatrix b = add_rk_matrix(context, d0, e0);
    RkMatrix a = add_rk_matrix(context, add_rk_matrix(context, d1, d2), e1);
    auto columns = matrices_to_ciphertexts(context, b, a, scale);
    #pragma omp parallel for schedule(static)
    for (long long col = 0;
         col < static_cast<long long>(columns.size()); ++col) {
        auto evaluator_handle = make_evaluator(context);
        evaluator_handle.get().rescale_to_next_inplace(
            columns[static_cast<std::size_t>(col)]);
    }
    return columns;
}

RlweBatchCcmmPrecision compare_batch_matrices(
    const std::vector<HostMatrix> &reference,
    const std::vector<HostMatrix> &actual) {
    if (reference.size() != actual.size()) {
        throw std::invalid_argument("batch precision comparison size mismatch");
    }
    RlweBatchCcmmPrecision precision;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t batch = 0; batch < reference.size(); ++batch) {
        const std::size_t rows = row_count(reference[batch]);
        const std::size_t cols = col_count(reference[batch]);
        if (rows != row_count(actual[batch]) || cols != col_count(actual[batch])) {
            throw std::invalid_argument("batch precision comparison shape mismatch");
        }
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                precision.max_reference =
                    std::max(precision.max_reference, std::abs(reference[batch][row][col]));
                const double error = std::abs(actual[batch][row][col] - reference[batch][row][col]);
                precision.max_abs_error = std::max(precision.max_abs_error, error);
                squared_sum += static_cast<long double>(error) * error;
                ++count;
            }
        }
    }
    precision.mse = count == 0 ? 0.0 : static_cast<double>(squared_sum / static_cast<long double>(count));
    const double relative = precision.max_reference > 0.0
                                ? precision.max_abs_error / precision.max_reference
                                : precision.max_abs_error;
    precision.relative_accuracy_bits = relative > 0.0 ? -std::log2(relative) : INFINITY;
    return precision;
}

HostMatrix transpose_host_matrix(const HostMatrix &matrix) {
    const std::size_t rows = row_count(matrix);
    const std::size_t cols = col_count(matrix);
    HostMatrix result(cols, std::vector<double>(rows, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::vector<HostMatrix> transpose_batch_matrices(const std::vector<HostMatrix> &batch) {
    std::vector<HostMatrix> result;
    result.reserve(batch.size());
    for (const auto &matrix : batch) {
        result.push_back(transpose_host_matrix(matrix));
    }
    return result;
}

HostMatrix multiply_host_matrices(const HostMatrix &left, const HostMatrix &right) {
    const std::size_t rows = row_count(left);
    const std::size_t shared = col_count(left);
    if (shared != row_count(right)) {
        throw std::invalid_argument("host matrix multiply shape mismatch");
    }
    const std::size_t cols = col_count(right);
    HostMatrix result(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t h = 0; h < shared; ++h) {
            const double lhs = left[row][h];
            for (std::size_t col = 0; col < cols; ++col) {
                result[row][col] += lhs * right[h][col];
            }
        }
    }
    return result;
}

std::vector<HostMatrix> multiply_batch_matrices(
    const std::vector<HostMatrix> &left,
    const std::vector<HostMatrix> &right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("batch host multiply size mismatch");
    }
    std::vector<HostMatrix> result;
    result.reserve(left.size());
    for (std::size_t batch = 0; batch < left.size(); ++batch) {
        result.push_back(multiply_host_matrices(left[batch], right[batch]));
    }
    return result;
}

std::vector<HostMatrix> sinc_plain_roundtrip_batch(
    const std::vector<HostMatrix> &batch_matrices,
    std::size_t matrix_dim,
    std::size_t subring_degree) {
    const std::size_t slot_count = subring_degree / 2;
    if (batch_matrices.size() > slot_count) {
        throw std::invalid_argument("SinC batch count exceeds local slot count");
    }
    std::vector<HostMatrix> decoded(
        batch_matrices.size(), HostMatrix(matrix_dim, std::vector<double>(matrix_dim, 0.0)));
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<std::complex<double>> slots(slot_count, {0.0, 0.0});
            for (std::size_t batch = 0; batch < batch_matrices.size(); ++batch) {
                slots[batch] = {batch_matrices[batch][row][col], 0.0};
            }
            const auto coeffs = sinc_local_slot_encode(slots);
            const auto unpacked = sinc_local_slot_decode(coeffs);
            for (std::size_t batch = 0; batch < batch_matrices.size(); ++batch) {
                decoded[batch][row][col] = unpacked[batch].real();
            }
        }
    }
    return decoded;
}

void multiply_monomial_plain_inplace(std::vector<double> &poly, std::size_t exponent) {
    const std::size_t degree = poly.size();
    const std::size_t exp_mod = exponent % (2 * degree);
    const bool exponent_negates = exp_mod >= degree;
    const std::size_t shift = exp_mod % degree;
    if (shift == 0 && !exponent_negates) {
        return;
    }
    std::vector<double> temp(degree, 0.0);
    for (std::size_t i = 0; i < degree; ++i) {
        const std::size_t raw = i + shift;
        const std::size_t dst = raw >= degree ? raw - degree : raw;
        const bool negates = exponent_negates ^ (raw >= degree);
        temp[dst] = negates ? -poly[i] : poly[i];
    }
    poly = std::move(temp);
}

void automorphism_plain_inplace(std::vector<double> &poly, std::uint64_t galois_elt) {
    const std::size_t degree = poly.size();
    std::vector<double> temp(degree, 0.0);
    for (std::size_t i = 0; i < degree; ++i) {
        const std::uint64_t raw =
            (static_cast<std::uint64_t>(i) * galois_elt) % static_cast<std::uint64_t>(2 * degree);
        const std::size_t dst = static_cast<std::size_t>(raw % degree);
        temp[dst] = raw >= degree ? -poly[i] : poly[i];
    }
    poly = std::move(temp);
}

std::vector<std::vector<double>> tweak_subring_plain(
    const std::vector<std::vector<double>> &input,
    std::size_t subring_degree,
    int sign) {
    const std::size_t dim = input.size();
    if (dim == 1) {
        return {input.front()};
    }
    std::vector<std::vector<double>> even(dim / 2);
    std::vector<std::vector<double>> odd(dim / 2);
    for (std::size_t j = 0; j < dim / 2; ++j) {
        even[j] = input[2 * j];
        odd[j] = input[2 * j + 1];
    }
    auto even_aux = tweak_subring_plain(even, 2 * subring_degree, sign);
    auto odd_aux = tweak_subring_plain(odd, 2 * subring_degree, sign);

    const std::size_t ring_degree = input.front().size();
    std::vector<std::vector<double>> output(dim);
    for (std::size_t j = 0; j < dim / 2; ++j) {
        auto odd_term = odd_aux[j];
        multiply_monomial_plain_inplace(
            odd_term, signed_exponent(2 * subring_degree * j, sign, ring_degree));
        output[j] = even_aux[j];
        output[j + dim / 2] = even_aux[j];
        for (std::size_t coeff = 0; coeff < ring_degree; ++coeff) {
            output[j][coeff] += odd_term[coeff];
            output[j + dim / 2][coeff] -= odd_term[coeff];
        }
    }
    return output;
}

std::vector<std::vector<double>> make_sinc_plain_columns(
    const std::vector<HostMatrix> &batch_matrices,
    std::size_t matrix_dim,
    std::size_t ring_degree) {
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    std::vector<std::vector<double>> columns(
        matrix_dim, std::vector<double>(ring_degree, 0.0));
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<std::complex<double>> slots(slot_count, {0.0, 0.0});
            for (std::size_t batch = 0; batch < batch_matrices.size(); ++batch) {
                slots[batch] = {batch_matrices[batch][row][col], 0.0};
            }
            const auto local_coeffs = sinc_local_slot_encode(slots);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                columns[col][row + h * matrix_dim] = local_coeffs[h];
            }
        }
    }
    return columns;
}

std::vector<HostMatrix> decode_sinc_plain_columns(
    const std::vector<std::vector<double>> &columns,
    std::size_t matrix_dim,
    std::size_t batch_count) {
    const std::size_t ring_degree = columns.front().size();
    const std::size_t subring_degree = ring_degree / matrix_dim;
    std::vector<HostMatrix> decoded(
        batch_count, HostMatrix(matrix_dim, std::vector<double>(matrix_dim, 0.0)));
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(subring_degree, 0.0);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                local_coeffs[h] = columns[col][row + h * matrix_dim];
            }
            const auto slots = sinc_local_slot_decode(local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                decoded[batch][row][col] = slots[batch].real();
            }
        }
    }
    return decoded;
}

std::vector<std::vector<double>> cmt_subring_plain(
    const std::vector<std::vector<double>> &columns,
    std::size_t dim) {
    const std::size_t ring_degree = columns.front().size();
    const std::size_t subring_degree = ring_degree / dim;
    std::vector<std::vector<double>> prepared = columns;
    for (std::size_t i = 0; i < dim; ++i) {
        multiply_monomial_plain_inplace(prepared[i], i);
    }

    auto aux = tweak_subring_plain(prepared, subring_degree, 1);
    std::vector<std::vector<double>> aux_prime(dim);
    const std::uint64_t modulus = static_cast<std::uint64_t>(2 * ring_degree);
    for (std::size_t t = 0; t < dim; ++t) {
        const std::uint64_t galois_elt =
            static_cast<std::uint64_t>(2 * subring_degree * t + 1) % modulus;
        const std::uint64_t inv = inverse_mod(galois_elt, modulus);
        const std::size_t source_index =
            static_cast<std::size_t>(((inv + modulus - 1) % modulus) / (2 * subring_degree));
        aux_prime[t] = aux[source_index];
        for (double &value : aux_prime[t]) {
            value /= static_cast<double>(dim);
        }
        automorphism_plain_inplace(aux_prime[t], galois_elt);
    }

    auto tweaked = tweak_subring_plain(aux_prime, subring_degree, -1);
    for (std::size_t i = 0; i < dim; ++i) {
        multiply_monomial_plain_inplace(tweaked[i], (2 * ring_degree - i) % (2 * ring_degree));
    }
    return tweaked;
}

std::vector<HostMatrix> decrypt_sinc_matrix_columns_any_size(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim,
    std::size_t batch_count) {
    if (columns.empty()) {
        throw std::invalid_argument("empty ciphertext matrix");
    }
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    for (const auto &ct : columns) {
        if (ct.parms_id() != columns.front().parms_id()) {
            throw std::invalid_argument("ciphertext columns must have matching level");
        }
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    if (batch_count > slot_count) {
        throw std::invalid_argument("requested SinC batch count exceeds local slot count");
    }

    const auto moduli = coeff_moduli(context, columns.front().parms_id());
    const std::uint64_t modulus = moduli.front();
    const double scale = columns.front().scale();
    seal::Decryptor decryptor(context, secret_key);
    std::vector<HostMatrix> decoded(
        batch_count, HostMatrix(matrix_dim, std::vector<double>(matrix_dim, 0.0)));

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        seal::Plaintext plain;
        decryptor.decrypt(columns[col], plain);
        std::vector<std::uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(subring_degree, 0.0);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const std::size_t coeff_index = row + h * matrix_dim;
                local_coeffs[h] =
                    static_cast<double>(centered_from_mod(coeffs[coeff_index], modulus)) / scale;
            }
            const auto slots = sinc_local_slot_decode(local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                decoded[batch][row][col] = slots[batch].real();
            }
        }
    }
    return decoded;
}

std::vector<seal::Ciphertext> make_relin_input_columns(
    const seal::SEALContext &context,
    const RkMatrix &d3,
    double scale) {
    std::vector<seal::Ciphertext> columns;
    columns.reserve(d3.dim);
    for (std::size_t col = 0; col < d3.dim; ++col) {
        columns.push_back(make_relin_input_from_c2(context, d3, col, scale));
    }
    return columns;
}

std::vector<seal::Ciphertext> rescale_columns_to_next(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &columns) {
    std::vector<seal::Ciphertext> result = columns;
    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    for (auto &ct : result) {
        evaluator.rescale_to_next_inplace(ct);
    }
    return result;
}

void add_probe_stage(
    RlweBatchCcmmProbeReport &report,
    std::string name,
    const RlweBatchCcmmPrecision &precision) {
    report.stages.push_back({std::move(name), precision});
}

}  // namespace

std::vector<std::uint32_t> rlwe_batch_cmt_galois_elts(
    std::size_t ring_degree, std::size_t matrix_dim) {
    if (!is_power_of_two(ring_degree) || !is_power_of_two(matrix_dim) ||
        matrix_dim == 0 || matrix_dim > ring_degree || ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("invalid batch CMT parameters");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t modulus = 2 * ring_degree;
    std::vector<std::uint32_t> elts;
    elts.reserve(matrix_dim - 1);
    for (std::size_t t = 1; t < matrix_dim; ++t) {
        elts.push_back(static_cast<std::uint32_t>((2 * subring_degree * t + 1) % modulus));
    }
    return elts;
}

std::vector<seal::Ciphertext> rlwe_encrypt_rk_constant_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<std::vector<double>> &matrix,
    std::size_t matrix_dim,
    long double scale) {
    if (matrix.size() != matrix_dim) {
        throw std::invalid_argument("input matrix row count mismatch");
    }
    const auto parms_id = context.first_parms_id();
    const auto &data = context_data_for(context, parms_id);
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const auto moduli = coeff_moduli(context, parms_id);
    seal::Encryptor encryptor(context, public_key);
    std::vector<seal::Ciphertext> columns;
    columns.reserve(matrix_dim);
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        std::vector<std::uint64_t> plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            if (matrix[row].size() != matrix_dim) {
                throw std::invalid_argument("input matrix column count mismatch");
            }
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                plain_ntt[tower * ring_degree + row] =
                    encode_scaled_to_mod(matrix[row][col], scale, moduli[tower]);
            }
        }
        transform_poly_to_ntt_inplace(context, parms_id, plain_ntt.data());
        seal::Ciphertext encrypted;
        encryptor.encrypt_zero(parms_id, encrypted);
        encrypted.scale() = static_cast<double>(scale);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            auto *dst = encrypted.data(0) + tower * ring_degree;
            const auto *src = plain_ntt.data() + tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                dst[i] = add_mod(dst[i], src[i], modulus);
            }
        }
        columns.push_back(std::move(encrypted));
    }
    return columns;
}

std::vector<seal::Ciphertext> rlwe_encrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<HostMatrix> &batch_matrices,
    std::size_t matrix_dim,
    long double scale) {
    if (batch_matrices.empty()) {
        throw std::invalid_argument("SinC batch must not be empty");
    }
    const auto parms_id = context.first_parms_id();
    const auto &data = context_data_for(context, parms_id);
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    if (batch_matrices.size() > slot_count) {
        throw std::invalid_argument("SinC real demo stores one real batch in each complex local slot");
    }
    for (const auto &matrix : batch_matrices) {
        if (row_count(matrix) != matrix_dim || col_count(matrix) != matrix_dim) {
            throw std::invalid_argument("SinC batch matrix shape mismatch");
        }
    }

    const auto moduli = coeff_moduli(context, parms_id);
    seal::Encryptor encryptor(context, public_key);
    std::vector<seal::Ciphertext> columns;
    columns.reserve(matrix_dim);
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        std::vector<std::uint64_t> plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<std::complex<double>> slots(slot_count, {0.0, 0.0});
            for (std::size_t batch = 0; batch < batch_matrices.size(); ++batch) {
                slots[batch] = {batch_matrices[batch][row][col], 0.0};
            }
            const auto local_coeffs = sinc_local_slot_encode(slots);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t tower_base = tower * ring_degree;
                for (std::size_t h = 0; h < subring_degree; ++h) {
                    plain_ntt[tower_base + row + h * matrix_dim] =
                        encode_scaled_to_mod(local_coeffs[h], scale, modulus);
                }
            }
        }

        transform_poly_to_ntt_inplace(context, parms_id, plain_ntt.data());
        seal::Ciphertext encrypted;
        encryptor.encrypt_zero(parms_id, encrypted);
        encrypted.scale() = static_cast<double>(scale);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            auto *dst = encrypted.data(0) + tower * ring_degree;
            const auto *src = plain_ntt.data() + tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                dst[i] = add_mod(dst[i], src[i], modulus);
            }
        }
        columns.push_back(std::move(encrypted));
    }
    return columns;
}

std::vector<seal::Ciphertext> rlwe_batch_ccmm(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats) {
    validate_columns(context, left_columns, matrix_dim);
    validate_columns(context, right_columns, matrix_dim);
    if (left_columns.front().parms_id() != right_columns.front().parms_id()) {
        throw std::invalid_argument("left and right ciphertext matrices must have same level");
    }
    const double product_scale = left_columns.front().scale() * right_columns.front().scale();

    RlweBatchCcmmStats local_stats;
    RkMatrix b_left = component_to_rk_matrix(context, left_columns, matrix_dim, 0);
    RkMatrix a_left = component_to_rk_matrix(context, left_columns, matrix_dim, 1);
    RkMatrix b_right = component_to_rk_matrix(context, right_columns, matrix_dim, 0);
    RkMatrix a_right = component_to_rk_matrix(context, right_columns, matrix_dim, 1);

    auto start = Clock::now();
    auto [b_right_row, a_right_row] =
        cmt_column_to_row(context, galois_keys, b_right, a_right, right_columns.front().scale());
    auto after_right_cmt = Clock::now();

    RkMatrix c00 = multiply_rk_matrix(context, b_left, b_right_row);
    RkMatrix c01 = multiply_rk_matrix(context, b_left, a_right_row);
    RkMatrix c10 = multiply_rk_matrix(context, a_left, b_right_row);
    RkMatrix c11 = multiply_rk_matrix(context, a_left, a_right_row);
    auto after_ppmm = Clock::now();

    auto [d0, d1] = cmt_row_to_column(context, galois_keys, c00, c01, product_scale);
    auto after_first_cmt = Clock::now();
    auto [d2, d3] = cmt_row_to_column(context, galois_keys, c10, c11, product_scale);
    auto after_second_cmt = Clock::now();

    auto [e0, e1] = relinearize_d3(context, relin_keys, d3, product_scale);
    auto after_relin = Clock::now();

    auto result = combine_and_rescale(context, d0, d1, d2, e0, e1, product_scale);
    auto after_rescale = Clock::now();

    local_stats.right_cmt_ms = elapsed_ms(start, after_right_cmt);
    local_stats.ppmm_ms = elapsed_ms(after_right_cmt, after_ppmm);
    local_stats.first_result_cmt_ms = elapsed_ms(after_ppmm, after_first_cmt);
    local_stats.second_result_cmt_ms = elapsed_ms(after_first_cmt, after_second_cmt);
    local_stats.relin_ms = elapsed_ms(after_second_cmt, after_relin);
    local_stats.combine_rescale_ms = elapsed_ms(after_relin, after_rescale);
    if (stats) {
        *stats = local_stats;
    }
    return result;
}

std::vector<seal::Ciphertext> rlwe_batch_ccmm_right_transposed(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_transposed_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats) {
    validate_columns(context, left_columns, matrix_dim);
    validate_columns(context, right_transposed_columns, matrix_dim);
    if (left_columns.front().parms_id() != right_transposed_columns.front().parms_id()) {
        throw std::invalid_argument("left and right-transposed ciphertext matrices must have same level");
    }
    const double product_scale = left_columns.front().scale() * right_transposed_columns.front().scale();

    RlweBatchCcmmStats local_stats;
    RkMatrix b_left = component_to_rk_matrix(context, left_columns, matrix_dim, 0);
    RkMatrix a_left = component_to_rk_matrix(context, left_columns, matrix_dim, 1);
    RkMatrix b_right_transposed =
        component_to_rk_matrix(context, right_transposed_columns, matrix_dim, 0);
    RkMatrix a_right_transposed =
        component_to_rk_matrix(context, right_transposed_columns, matrix_dim, 1);

    auto start = Clock::now();
    RkMatrix b_right_row = transpose_rk_matrix(b_right_transposed);
    RkMatrix a_right_row = transpose_rk_matrix(a_right_transposed);
    auto after_right_layout = Clock::now();

    RkMatrix c00 = multiply_rk_matrix(context, b_left, b_right_row);
    RkMatrix c01 = multiply_rk_matrix(context, b_left, a_right_row);
    RkMatrix c10 = multiply_rk_matrix(context, a_left, b_right_row);
    RkMatrix c11 = multiply_rk_matrix(context, a_left, a_right_row);
    auto after_ppmm = Clock::now();

    auto [d0, d1] = cmt_row_to_column(context, galois_keys, c00, c01, product_scale);
    auto after_first_cmt = Clock::now();
    auto [d2, d3] = cmt_row_to_column(context, galois_keys, c10, c11, product_scale);
    auto after_second_cmt = Clock::now();

    auto [e0, e1] = relinearize_d3(context, relin_keys, d3, product_scale);
    auto after_relin = Clock::now();

    auto result = combine_and_rescale(context, d0, d1, d2, e0, e1, product_scale);
    auto after_rescale = Clock::now();

    local_stats.right_cmt_ms = elapsed_ms(start, after_right_layout);
    local_stats.ppmm_ms = elapsed_ms(after_right_layout, after_ppmm);
    local_stats.first_result_cmt_ms = elapsed_ms(after_ppmm, after_first_cmt);
    local_stats.second_result_cmt_ms = elapsed_ms(after_first_cmt, after_second_cmt);
    local_stats.relin_ms = elapsed_ms(after_second_cmt, after_relin);
    local_stats.combine_rescale_ms = elapsed_ms(after_relin, after_rescale);
    if (stats) {
        *stats = local_stats;
    }
    return result;
}

RlweBatchCcmmProbeReport rlwe_batch_ccmm_precision_probe(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    const std::vector<HostMatrix> &left_batch,
    const std::vector<HostMatrix> &right_batch,
    std::size_t matrix_dim) {
    validate_columns(context, left_columns, matrix_dim);
    validate_columns(context, right_columns, matrix_dim);
    if (left_columns.front().parms_id() != right_columns.front().parms_id()) {
        throw std::invalid_argument("left and right ciphertext matrices must have same level");
    }
    if (left_batch.empty() || left_batch.size() != right_batch.size()) {
        throw std::invalid_argument("probe batch inputs must be non-empty and equally sized");
    }
    for (const auto &matrix : left_batch) {
        if (row_count(matrix) != matrix_dim || col_count(matrix) != matrix_dim) {
            throw std::invalid_argument("left probe matrix shape mismatch");
        }
    }
    for (const auto &matrix : right_batch) {
        if (row_count(matrix) != matrix_dim || col_count(matrix) != matrix_dim) {
            throw std::invalid_argument("right probe matrix shape mismatch");
        }
    }

    const auto &data = context_data_for(context, left_columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t batch_count = left_batch.size();
    const double product_scale = left_columns.front().scale() * right_columns.front().scale();

    RlweBatchCcmmProbeReport report;
    add_probe_stage(
        report,
        "sinc_plain_pack_unpack",
        compare_batch_matrices(
            left_batch, sinc_plain_roundtrip_batch(left_batch, matrix_dim, subring_degree)));

    add_probe_stage(
        report,
        "sinc_encrypt_decrypt",
        compare_batch_matrices(
            left_batch,
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, left_columns, matrix_dim, batch_count)));

    const auto right_transposed = transpose_batch_matrices(right_batch);
    const auto plain_one_cmt = cmt_subring_plain(
        make_sinc_plain_columns(right_batch, matrix_dim, ring_degree), matrix_dim);
    add_probe_stage(
        report,
        "single_cmt_plain_semantics",
        compare_batch_matrices(
            right_transposed,
            decode_sinc_plain_columns(plain_one_cmt, matrix_dim, batch_count)));

    const auto one_cmt = cmt_subring(context, galois_keys, right_columns, matrix_dim);
    add_probe_stage(
        report,
        "single_cmt_transpose",
        compare_batch_matrices(
            right_transposed,
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, one_cmt, matrix_dim, batch_count)));

    const auto two_cmt = cmt_subring(context, galois_keys, one_cmt, matrix_dim);
    const auto three_cmt = cmt_subring(context, galois_keys, two_cmt, matrix_dim);
    add_probe_stage(
        report,
        "three_cmt_transpose",
        compare_batch_matrices(
            right_transposed,
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, three_cmt, matrix_dim, batch_count)));

    RlweBatchCcmmStats stats;
    auto start = Clock::now();
    RkMatrix b_left = component_to_rk_matrix(context, left_columns, matrix_dim, 0);
    RkMatrix a_left = component_to_rk_matrix(context, left_columns, matrix_dim, 1);
    RkMatrix b_right = component_to_rk_matrix(context, right_columns, matrix_dim, 0);
    RkMatrix a_right = component_to_rk_matrix(context, right_columns, matrix_dim, 1);

    auto [b_right_row, a_right_row] =
        cmt_column_to_row(context, galois_keys, b_right, a_right, right_columns.front().scale());
    auto after_right_cmt = Clock::now();

    RkMatrix c00 = multiply_rk_matrix(context, b_left, b_right_row);
    RkMatrix c01 = multiply_rk_matrix(context, b_left, a_right_row);
    RkMatrix c10 = multiply_rk_matrix(context, a_left, b_right_row);
    RkMatrix c11 = multiply_rk_matrix(context, a_left, a_right_row);
    auto after_ppmm = Clock::now();

    auto [d0, d1] = cmt_row_to_column(context, galois_keys, c00, c01, product_scale);
    auto after_first_cmt = Clock::now();
    auto [d2, d3] = cmt_row_to_column(context, galois_keys, c10, c11, product_scale);
    auto after_second_cmt = Clock::now();

    auto [e0, e1] = relinearize_d3(context, relin_keys, d3, product_scale);
    auto after_relin = Clock::now();

    const auto full_result = combine_and_rescale(context, d0, d1, d2, e0, e1, product_scale);
    auto after_rescale = Clock::now();
    stats.right_cmt_ms = elapsed_ms(start, after_right_cmt);
    stats.ppmm_ms = elapsed_ms(after_right_cmt, after_ppmm);
    stats.first_result_cmt_ms = elapsed_ms(after_ppmm, after_first_cmt);
    stats.second_result_cmt_ms = elapsed_ms(after_first_cmt, after_second_cmt);
    stats.relin_ms = elapsed_ms(after_second_cmt, after_relin);
    stats.combine_rescale_ms = elapsed_ms(after_relin, after_rescale);
    report.full_ccmm_stats = stats;

    const auto relin_input_rescaled =
        rescale_columns_to_next(context, make_relin_input_columns(context, d3, product_scale));
    const auto relin_output_rescaled =
        rescale_columns_to_next(context, matrices_to_ciphertexts(context, e0, e1, product_scale));
    add_probe_stage(
        report,
        "relinearization_only",
        compare_batch_matrices(
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, relin_input_rescaled, matrix_dim, batch_count),
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, relin_output_rescaled, matrix_dim, batch_count)));

    add_probe_stage(
        report,
        "full_ccmm",
        compare_batch_matrices(
            multiply_batch_matrices(left_batch, right_batch),
            decrypt_sinc_matrix_columns_any_size(
                context, secret_key, full_result, matrix_dim, batch_count)));

    return report;
}

std::vector<HostMatrix> rlwe_decrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim,
    std::size_t batch_count) {
    validate_columns(context, columns, matrix_dim);
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    if (batch_count > slot_count) {
        throw std::invalid_argument("requested SinC batch count exceeds local slot count");
    }

    const auto moduli = coeff_moduli(context, columns.front().parms_id());
    const std::uint64_t modulus = moduli.front();
    const double scale = columns.front().scale();
    seal::Decryptor decryptor(context, secret_key);
    std::vector<HostMatrix> decoded(
        batch_count, HostMatrix(matrix_dim, std::vector<double>(matrix_dim, 0.0)));

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        seal::Plaintext plain;
        decryptor.decrypt(columns[col], plain);
        std::vector<std::uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(subring_degree, 0.0);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const std::size_t coeff_index = row + h * matrix_dim;
                local_coeffs[h] =
                    static_cast<double>(centered_from_mod(coeffs[coeff_index], modulus)) / scale;
            }
            const auto slots = sinc_local_slot_decode(local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                decoded[batch][row][col] = slots[batch].real();
            }
        }
    }
    return decoded;
}

std::vector<std::vector<std::vector<double>>> rlwe_decrypt_rk_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim) {
    validate_columns(context, columns, matrix_dim);
    const auto &data = context_data_for(context, columns.front().parms_id());
    const std::size_t ring_degree = data.parms().poly_modulus_degree();
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const auto moduli = coeff_moduli(context, columns.front().parms_id());
    const std::uint64_t modulus = moduli.front();
    const double scale = columns.front().scale();
    seal::Decryptor decryptor(context, secret_key);
    std::vector<std::vector<std::vector<double>>> result(
        matrix_dim, std::vector<std::vector<double>>(
                        matrix_dim, std::vector<double>(subring_degree, 0.0)));
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        seal::Plaintext plain;
        decryptor.decrypt(columns[col], plain);
        std::vector<std::uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const std::size_t coeff_index = row + h * matrix_dim;
                result[row][col][h] =
                    static_cast<double>(centered_from_mod(coeffs[coeff_index], modulus)) / scale;
            }
        }
    }
    return result;
}

}  // namespace ckks_matrix
