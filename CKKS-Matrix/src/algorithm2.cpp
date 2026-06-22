#include "algorithm2.hpp"

#include "blas_ppmm.hpp"
#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include "seal_helpers.hpp"
#include "timing.hpp"

#include <hexl/eltwise/eltwise-add-mod.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ckks_matrix {
namespace {

enum class ExecutionMode { serial, openmp };

#if defined(CKKS_MATRIX_USE_OPENBLAS)

int clamp_thread_count(size_t work_items, int max_threads) {
    if (max_threads <= 1 || work_items <= 1)
        return 1;
    return std::min(max_threads, static_cast<int>(std::min<size_t>(work_items, static_cast<size_t>(max_threads))));
}

int inner_thread_count(int max_threads, int outer_threads) {
    return std::max(1, max_threads / std::max(1, outer_threads));
}

int max_openmp_threads() {
#if defined(_OPENMP)
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

class BlasThreadGuard {
public:
    BlasThreadGuard() : previous_(get_blas_thread_count()) {}

    ~BlasThreadGuard() {
        set_blas_thread_count(previous_);
    }

private:
    int previous_;
};

long double last_modulus_for_parms(const seal::SEALContext& context, seal::parms_id_type parms_id) {
    const auto moduli = coeff_moduli(context, parms_id);
    if (moduli.empty())
        throw std::invalid_argument("parms_id has no coefficient modulus");
    return static_cast<long double>(moduli.back());
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t random_mod(uint64_t& state, uint64_t modulus) {
    return splitmix64(state) % modulus;
}

std::vector<uint64_t> secret_key_coefficients(const seal::SEALContext& context, const seal::SecretKey& secret_key) {
    const auto& key_context_data = *context.key_context_data();
    const size_t n = key_context_data.parms().poly_modulus_degree();
    const size_t k = key_context_data.parms().coeff_modulus().size();
    std::vector<uint64_t> secret_coeff(secret_key.data().data(), secret_key.data().data() + n * k);
    transform_poly_from_ntt_inplace(context, context.key_parms_id(), secret_coeff.data());
    return secret_coeff;
}

std::vector<int64_t> build_secret_convolution_matrix(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    size_t rows_per_ciphertext,
    size_t cols) {
    const auto& key_context_data = *context.key_context_data();
    const size_t poly_modulus_degree = key_context_data.parms().poly_modulus_degree();
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext * cols must equal ring dimension");

    const auto secret_coeff = secret_key_coefficients(context, secret_key);
    const uint64_t first_modulus = key_context_data.parms().coeff_modulus().front().value();
    std::vector<int64_t> secret_matrix(poly_modulus_degree * cols, 0);

    for (size_t component = 0; component < rows_per_ciphertext; ++component) {
        for (size_t a_degree = 0; a_degree < cols; ++a_degree) {
            const size_t left_row = component * cols + a_degree;
            for (size_t sk_degree = 0; sk_degree < cols; ++sk_degree) {
                const int64_t sk_coeff = centered_from_mod(
                    secret_coeff[sk_degree * rows_per_ciphertext + component], first_modulus);
                if (sk_coeff == 0)
                    continue;

                const size_t raw_degree = a_degree + sk_degree;
                const size_t out_degree = raw_degree >= cols ? raw_degree - cols : raw_degree;
                const int64_t sign = raw_degree >= cols ? -1 : 1;
                secret_matrix[left_row * cols + out_degree] = sign * sk_coeff;
            }
        }
    }

    return secret_matrix;
}

std::vector<uint64_t> make_ntt_poly_from_coeffs(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    const auto moduli = coeff_moduli(context, parms_id);
    if (coeffs.size() != coeff_modulus_size)
        throw std::invalid_argument("unexpected tower count for coefficient poly");

    std::vector<uint64_t> poly(coeff_modulus_size * poly_modulus_degree, 0);
    for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
        if (coeffs[tower].size() != poly_modulus_degree)
            throw std::invalid_argument("unexpected coefficient count for coefficient poly");
        const uint64_t modulus = moduli[tower];
        const size_t tower_base = tower * poly_modulus_degree;
        for (size_t i = 0; i < poly_modulus_degree; ++i)
            poly[tower_base + i] = coeffs[tower][i] % modulus;
    }
    transform_poly_to_ntt_inplace(context, parms_id, poly.data());
    return poly;
}

seal::Ciphertext make_ciphertext_from_ntt_polys(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<uint64_t>& c0_ntt,
    const std::vector<uint64_t>& c1_ntt,
    double scale) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid parms_id for NTT ciphertext");

    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const size_t coeff_modulus_size = context_data->parms().coeff_modulus().size();
    const size_t expected_size = coeff_modulus_size * poly_modulus_degree;
    if (c0_ntt.size() != expected_size || c1_ntt.size() != expected_size)
        throw std::invalid_argument("unexpected NTT ciphertext poly size");

    seal::Ciphertext result(context, parms_id, 2);
    result.resize(context, parms_id, 2);
    std::copy(c0_ntt.begin(), c0_ntt.end(), result.data(0));
    std::copy(c1_ntt.begin(), c1_ntt.end(), result.data(1));
    result.is_ntt_form() = true;
    result.scale() = scale;
    return result;
}

seal::Ciphertext make_rescaled_ciphertext_from_coeff_polys(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& c0_coeffs,
    const std::vector<std::vector<uint64_t>>& c1_coeffs,
    double scale,
    bool c0_is_zero,
    bool c1_is_zero,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale ciphertext at this level");

    const auto next_parms_id = context_data->next_context_data()->parms_id();
    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t next_poly_size = next_coeff_modulus_size * poly_modulus_degree;
    const double next_scale =
        scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());

    std::vector<uint64_t> c0_ntt(next_poly_size, 0);
    std::vector<uint64_t> c1_ntt(next_poly_size, 0);
    if (!c0_is_zero) {
        c0_ntt = rescale_ntt_poly_to_next(
            context, parms_id,
            make_ntt_poly_from_coeffs(context, parms_id, c0_coeffs, coeff_modulus_size, poly_modulus_degree));
    }
    if (!c1_is_zero) {
        c1_ntt = rescale_ntt_poly_to_next(
            context, parms_id,
            make_ntt_poly_from_coeffs(context, parms_id, c1_coeffs, coeff_modulus_size, poly_modulus_degree));
    }

    return make_ciphertext_from_ntt_polys(context, next_parms_id, c0_ntt, c1_ntt, next_scale);
}

void mod_decomp_to_coeff_view_and_b_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    size_t rows,
    size_t cols,
    size_t rows_per_ciphertext,
    std::vector<seal::Ciphertext>& coeff_ciphertexts,
    std::vector<std::vector<uint64_t>>& b_matrix) {
    Timer timer("ModDecomp coefficient-view and build B");
    if (ciphertexts.empty())
        throw std::invalid_argument("No ciphertexts to decompose");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");

    const auto parms_id = ciphertexts.front().parms_id();
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid ciphertext parms_id");

    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext * cols must equal ring dimension");

    const auto moduli = coeff_moduli(context, parms_id);
    b_matrix.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));
    coeff_ciphertexts.resize(ciphertexts.size());

    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    for (size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        seal::Ciphertext coeff = ciphertexts[strip];
        if (coeff.parms_id() != parms_id)
            throw std::invalid_argument("all ciphertext strips must use the same parms_id");
        if (coeff.is_ntt_form())
            evaluator.transform_from_ntt_inplace(coeff);

        const uint64_t* b = coeff.data(0);
        for (size_t tower = 0; tower < moduli.size(); ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t global_row = strip * rows_per_ciphertext + row_in_strip;
                if (global_row >= rows)
                    break;

                for (size_t h = 0; h < cols; ++h)
                    b_matrix[tower][global_row * cols + h] = b[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }

        coeff_ciphertexts[strip] = std::move(coeff);
    }
}

std::vector<uint64_t> rescale_coeff_poly_to_next_coeff(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale coefficient poly at this level");
    const auto next_parms_id = context_data->next_context_data()->parms_id();
    std::vector<uint64_t> rescaled = rescale_ntt_poly_to_next(
        context, parms_id, make_ntt_poly_from_coeffs(
                               context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
    transform_poly_from_ntt_inplace(context, next_parms_id, rescaled.data());
    return rescaled;
}

std::vector<seal::Ciphertext> build_rescaled_modpack_outputs(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& a_tower_products,
    const std::vector<std::vector<uint64_t>>& b_tower_products,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree,
    size_t strip_count,
    double output_scale,
    ExecutionMode mode) {
    std::vector<seal::Ciphertext> outputs(strip_count);
    const auto output_start = std::chrono::steady_clock::now();
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale ciphertext at this level");

    const auto next_parms_id = context_data->next_context_data()->parms_id();
    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t next_poly_size = next_coeff_modulus_size * poly_modulus_degree;
    const double next_scale =
        output_scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());

    auto build_one_strip = [&](size_t strip) {
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        std::vector<std::vector<uint64_t>> b_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> component_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));

        pack_blas_ub_strip(b_tower_products, b_coeffs, strip, shape.ciphertext_cols, rows_per_ciphertext);
        std::vector<uint64_t> b_ntt = rescale_ntt_poly_to_next(
            context, parms_id,
            make_ntt_poly_from_coeffs(context, parms_id, b_coeffs, coeff_modulus_size, poly_modulus_degree));
        std::vector<uint64_t> zero_next(next_poly_size, 0);
        seal::Ciphertext accumulator =
            make_ciphertext_from_ntt_polys(context, next_parms_id, b_ntt, zero_next, next_scale);

        for (size_t component = 0; component < rows_per_ciphertext; ++component) {
            pack_blas_ua_component_strip(a_tower_products, component_coeffs, component, strip,
                                     shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree);
            std::vector<uint64_t> component_ntt = rescale_ntt_poly_to_next(
                context, parms_id,
                make_ntt_poly_from_coeffs(context, parms_id, component_coeffs, coeff_modulus_size,
                                          poly_modulus_degree));
            switch_key_component_ntt_inplace(evaluator, accumulator, component_ntt.data(), switching_keys[component]);
        }

        outputs[strip] = std::move(accumulator);
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
        const int strip_threads = clamp_thread_count(strip_count, max_openmp_threads());
#pragma omp parallel for schedule(dynamic) num_threads(strip_threads)
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            build_one_strip(static_cast<size_t>(strip));
#else
        for (size_t strip = 0; strip < strip_count; ++strip)
            build_one_strip(strip);
#endif
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            build_one_strip(strip);
    }

    print_accumulated_micros(
        mode == ExecutionMode::openmp ? "OpenMP strip output time" : "MLWE Rescale and ModPack",
        elapsed_micros(output_start));
    return outputs;
}

MlweMatrixCiphertext decompose_rlwe_to_mlwe(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    long long* rlwe_to_mlwe_micros = nullptr) {
    const auto decomp_start = std::chrono::steady_clock::now();
    MlweMatrixCiphertext state;
    state.parms_id = ciphertexts.front().parms_id();
    state.scale = ciphertexts.front().scale();
    state.rows = first_shape.shared_dim;
    state.cols = first_shape.ciphertext_cols;
    mod_decomp_to_matrices(context, ciphertexts, state.rows, state.cols, rows_per_ciphertext,
                          state.a_towers, state.b_towers);
    if (rlwe_to_mlwe_micros != nullptr)
        *rlwe_to_mlwe_micros = elapsed_micros(decomp_start);

    return state;
}

MlweMatrixCiphertext rescale_mlwe_products(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& a_tower_products,
    const std::vector<std::vector<uint64_t>>& b_tower_products,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree,
    double output_scale,
    ExecutionMode mode,
    long long* rescale_micros = nullptr) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale fused MLWE state at this level");

    MlweMatrixCiphertext result;
    result.parms_id = context_data->next_context_data()->parms_id();
    result.scale = output_scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());
    result.rows = shape.plaintext_rows;
    result.cols = shape.ciphertext_cols;

    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t strip_count = result.rows / rows_per_ciphertext;
    result.a_towers.assign(next_coeff_modulus_size, std::vector<uint64_t>(result.rows * poly_modulus_degree, 0));
    result.b_towers.assign(next_coeff_modulus_size, std::vector<uint64_t>(result.rows * result.cols, 0));

    const auto rescale_start = std::chrono::steady_clock::now();

    auto rescale_b_strip = [&](size_t strip) {
        std::vector<std::vector<uint64_t>> coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        pack_blas_ub_strip(b_tower_products, coeffs, strip, result.cols, rows_per_ciphertext);
        std::vector<uint64_t> rescaled = rescale_coeff_poly_to_next_coeff(
            context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree);

        for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            auto& output = result.b_towers[tower];
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t row = strip * rows_per_ciphertext + row_in_strip;
                for (size_t h = 0; h < result.cols; ++h)
                    output[row * result.cols + h] = rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }
    };

    auto rescale_a_component = [&](size_t strip, size_t component) {
        std::vector<std::vector<uint64_t>> coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        pack_blas_ua_component_strip(a_tower_products, coeffs, component, strip, result.cols,
                                     rows_per_ciphertext, poly_modulus_degree);
        std::vector<uint64_t> rescaled = rescale_coeff_poly_to_next_coeff(
            context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree);

        for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            auto& output = result.a_towers[tower];
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t row = strip * rows_per_ciphertext + row_in_strip;
                const size_t output_base = row * poly_modulus_degree + component * result.cols;
                for (size_t h = 0; h < result.cols; ++h)
                    output[output_base + h] = rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            rescale_b_strip(static_cast<size_t>(strip));

        const size_t component_tasks = strip_count * rows_per_ciphertext;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(component_tasks, max_openmp_threads()))
#endif
        for (long long task = 0; task < static_cast<long long>(component_tasks); ++task) {
            const size_t strip = static_cast<size_t>(task) / rows_per_ciphertext;
            const size_t component = static_cast<size_t>(task) % rows_per_ciphertext;
            rescale_a_component(strip, component);
        }
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            rescale_b_strip(strip);
        for (size_t strip = 0; strip < strip_count; ++strip) {
            for (size_t component = 0; component < rows_per_ciphertext; ++component)
                rescale_a_component(strip, component);
        }
    }

    const long long micros = elapsed_micros(rescale_start);
    if (rescale_micros != nullptr)
        *rescale_micros = micros;
    print_accumulated_micros("Fused MLWE rescale", micros);
    return result;
}

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_u,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    PtCtTimingStats* timings = nullptr) {
    if (state.rows != shape.shared_dim || state.cols != shape.ciphertext_cols)
        throw std::invalid_argument("fused MLWE chain shape mismatch");
    if (encoded_u.size() != shape.plaintext_rows * shape.shared_dim)
        throw std::invalid_argument("encoded plaintext matrix dimensions do not match fused MLWE step");

    Timer timer(mode == ExecutionMode::openmp ? "Fused MLWE PT-CT OpenMP step" : "Fused MLWE PT-CT step");
    const auto moduli = coeff_moduli(context, state.parms_id);
    const size_t coeff_modulus_size = moduli.size();
    const size_t poly_modulus_degree = context.get_context_data(state.parms_id)->parms().poly_modulus_degree();
    const auto reducers = build_reducers(moduli);
    const long double plain_scale = last_modulus_for_parms(context, state.parms_id);
    const double output_scale = state.scale * static_cast<double>(plain_scale);

    std::vector<std::vector<uint64_t>> b_tower_products(coeff_modulus_size);
    {
        const auto ub_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int blas_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(blas_threads);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ub_tower(state.b_towers[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
            }
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ub_tower(state.b_towers[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
        }
        const long long micros = elapsed_micros(ub_start);
        if (timings != nullptr)
            timings->ub_micros = micros;
        print_accumulated_micros("Fused MLWE UB = U * B", micros);
    }

    std::vector<std::vector<uint64_t>> a_tower_products(coeff_modulus_size);
    {
        const auto ua_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int inner_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(inner_threads);
#if defined(_OPENMP)
            const int previous_max_active_levels = omp_get_max_active_levels();
            omp_set_max_active_levels(std::max(previous_max_active_levels, 2));
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ua_tower_parallel(state.a_towers[tower], encoded_u, reducers[tower], a_tower_products[tower],
                                           shape.plaintext_rows, shape.shared_dim, poly_modulus_degree, inner_threads);
            }
#if defined(_OPENMP)
            omp_set_max_active_levels(previous_max_active_levels);
#endif
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ua_tower(state.a_towers[tower], encoded_u, reducers[tower], a_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, poly_modulus_degree);
        }
        const long long micros = elapsed_micros(ua_start);
        if (timings != nullptr)
            timings->ua_micros = micros;
        print_accumulated_micros("Fused MLWE UA = U * A", micros);
    }

    return rescale_mlwe_products(context, state.parms_id, a_tower_products, b_tower_products, shape,
                                 rows_per_ciphertext, coeff_modulus_size, poly_modulus_degree, output_scale,
                                 mode,
                                 timings != nullptr ? &timings->mlwe_rescale_micros : nullptr);
}

MlweMatrixCiphertext multiply_plain_mlwe_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    PtCtTimingStats* timings = nullptr) {
    if (row_count(plain_matrix) != shape.plaintext_rows || col_count(plain_matrix) != shape.shared_dim)
        throw std::invalid_argument("plaintext matrix dimensions do not match fused MLWE step");
    const long double plain_scale = last_modulus_for_parms(context, state.parms_id);
    const std::vector<int64_t> encoded_u = encode_plain_matrix_for_blas(plain_matrix, plain_scale);
    return multiply_encoded_plain_mlwe_matrix(
        context, state, encoded_u, shape, rows_per_ciphertext, mode, timings);
}

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    long long* mlwe_to_rlwe_micros = nullptr) {
    const auto moduli = coeff_moduli(context, state.parms_id);
    const size_t coeff_modulus_size = moduli.size();
    const size_t poly_modulus_degree = context.get_context_data(state.parms_id)->parms().poly_modulus_degree();
    const size_t strip_count = state.rows / rows_per_ciphertext;

    std::vector<seal::Ciphertext> outputs(strip_count);
    const auto pack_start = std::chrono::steady_clock::now();

    auto pack_one_strip = [&](size_t strip) {
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        std::vector<std::vector<uint64_t>> b_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> zero(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> component_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));

        pack_blas_ub_strip(state.b_towers, b_coeffs, strip, state.cols, rows_per_ciphertext);
        seal::Ciphertext accumulator =
            make_ciphertext_from_coeff_polys(context, state.parms_id, b_coeffs, zero, state.scale);

        for (size_t component = 0; component < rows_per_ciphertext; ++component) {
            pack_blas_ua_component_strip(state.a_towers, component_coeffs, component, strip, state.cols,
                                     rows_per_ciphertext, poly_modulus_degree);
            std::vector<uint64_t> component_ntt = make_ntt_poly_from_coeffs(
                context, state.parms_id, component_coeffs, coeff_modulus_size, poly_modulus_degree);
            switch_key_component_ntt_inplace(evaluator, accumulator, component_ntt.data(), switching_keys[component]);
        }
        outputs[strip] = std::move(accumulator);
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            pack_one_strip(static_cast<size_t>(strip));
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            pack_one_strip(strip);
    }

    const long long micros = elapsed_micros(pack_start);
    if (mlwe_to_rlwe_micros != nullptr)
        *mlwe_to_rlwe_micros = micros;
    print_accumulated_micros("Final MLWE ModPack", micros);
    return outputs;
}

#endif

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_impl(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale,
    ExecutionMode mode) {
    if (ciphertexts.empty())
        throw std::invalid_argument("ciphertexts must not be empty");
    if (row_count(plain_matrix) != shape.plaintext_rows || col_count(plain_matrix) != shape.shared_dim)
        throw std::invalid_argument("plaintext matrix dimensions do not match MatmulShape");
    if (switching_keys.size() < rows_per_ciphertext)
        throw std::invalid_argument("not enough ModPack switching keys");

    std::vector<seal::Ciphertext> coeff_ciphertexts;
    std::vector<std::vector<uint64_t>> b_matrix;
    mod_decomp_to_coeff_view_and_b_matrix(context, ciphertexts, shape.shared_dim, shape.ciphertext_cols,
                                          rows_per_ciphertext, coeff_ciphertexts, b_matrix);

    Timer timer(mode == ExecutionMode::openmp
                    ? "Algorithm 2 OpenMP: UA/UB, MLWE Rescale, and ModPack"
                    : "Algorithm 2: UA/UB, MLWE Rescale, and ModPack");
    const auto parms_id = ciphertexts.front().parms_id();
    const auto moduli = coeff_moduli(context, parms_id);
    const size_t coeff_modulus_size = moduli.size();
    const size_t poly_modulus_degree = ciphertexts.front().poly_modulus_degree();
    const size_t strip_count = shape.plaintext_rows / rows_per_ciphertext;
    const auto reducers = build_reducers(moduli);
    const double output_scale = ciphertexts.front().scale() * static_cast<double>(plain_scale);

#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const std::vector<int64_t> encoded_u = encode_plain_matrix_for_blas(plain_matrix, plain_scale);
    if (mode == ExecutionMode::openmp) {
        std::cout << "OpenMP Algorithm2 max threads: " << max_openmp_threads() << std::endl;
        std::cout << "UB backend: OpenBLAS modular PP-MM + OpenMP tower parallelism" << std::endl;
        std::cout << "UA backend: coefficient-view streaming OpenBLAS PP-MM + OpenMP tower/panel/recombine parallelism" << std::endl;
    }
    else {
        std::cout << "UB backend: OpenBLAS modular PP-MM" << std::endl;
        std::cout << "UA backend: coefficient-view streaming OpenBLAS PP-MM" << std::endl;
    }

    std::vector<std::vector<uint64_t>> b_tower_products(coeff_modulus_size);
    {
        const auto ub_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int blas_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(blas_threads);
            std::cout << "UB adaptive threads: towerThreads=" << tower_threads
                      << ", OpenBLAS threads=" << blas_threads << std::endl;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ub_tower(b_matrix[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
            }
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ub_tower(b_matrix[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
        }
        print_accumulated_micros("UB = U * B", elapsed_micros(ub_start));
    }

    std::vector<std::vector<uint64_t>> a_tower_products(coeff_modulus_size);
    {
        const auto ua_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int inner_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(inner_threads);
            std::cout << "UA adaptive threads: towerThreads=" << tower_threads
                      << ", inner/OpenBLAS threads=" << inner_threads << std::endl;
#if defined(_OPENMP)
            const int previous_max_active_levels = omp_get_max_active_levels();
            omp_set_max_active_levels(std::max(previous_max_active_levels, 2));
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ua_tower_from_coeff_view(
                    coeff_ciphertexts, encoded_u, reducers[tower], a_tower_products[tower], shape.plaintext_rows,
                    shape.shared_dim, shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree, tower,
                    inner_threads);
            }
#if defined(_OPENMP)
            omp_set_max_active_levels(previous_max_active_levels);
#endif
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ua_tower_from_coeff_view(
                    coeff_ciphertexts, encoded_u, reducers[tower], a_tower_products[tower], shape.plaintext_rows,
                    shape.shared_dim, shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree, tower, 1);
        }
        print_accumulated_micros("UA = U * A", elapsed_micros(ua_start));
    }

    std::vector<seal::Ciphertext> outputs = build_rescaled_modpack_outputs(
        context, parms_id, a_tower_products, b_tower_products, switching_keys, shape, rows_per_ciphertext,
        coeff_modulus_size, poly_modulus_degree, strip_count, output_scale, mode);

    if (!outputs.empty())
        print_ciphertext_chain(context, "After MLWE Rescale and ModPack strip[0]", outputs.front());
    return outputs;
#else
    (void)context;
    (void)ciphertexts;
    (void)plain_matrix;
    (void)switching_keys;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)plain_scale;
    (void)mode;
    throw std::logic_error("scalar fallback is not enabled; build with OpenBLAS");
#endif
}

}  // namespace

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale) {
    return multiply_plain_matrix_cipher_matrix_impl(
        context, ciphertexts, plain_matrix, switching_keys, shape, rows_per_ciphertext, plain_scale,
        ExecutionMode::serial);
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_parallel(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale) {
#if defined(_OPENMP)
    std::cout << "OpenMP max threads=" << omp_get_max_threads()
              << "; using SEAL Algorithm2 OpenMP path" << std::endl;
#else
    std::cout << "OpenMP unavailable; running serial Algorithm 2" << std::endl;
#endif
    return multiply_plain_matrix_cipher_matrix_impl(
        context, ciphertexts, plain_matrix, switching_keys, shape, rows_per_ciphertext, plain_scale,
        ExecutionMode::openmp);
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused_impl(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    if (initial_ciphertexts.empty())
        throw std::invalid_argument("initial_ciphertexts must not be empty");
    if (plain_matrices.empty() || plain_matrices.size() != shapes.size())
        throw std::invalid_argument("plain_matrices and shapes must be non-empty and have the same size");
    if (switching_keys.size() < rows_per_ciphertext)
        throw std::invalid_argument("not enough ModPack switching keys");

    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    Timer timer(mode == ExecutionMode::openmp ? "Fused MLWE chain OpenMP" : "Fused MLWE chain");

    MlweMatrixCiphertext state = decompose_rlwe_to_mlwe(context, initial_ciphertexts, shapes.front(),
                                                        rows_per_ciphertext);
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::cout << "Fused MLWE PT-CT step " << (i + 1) << "/" << shapes.size() << std::endl;
        state = multiply_plain_mlwe_matrix(context, state, plain_matrices[i], shapes[i],
                                           rows_per_ciphertext, mode);
        std::cout << "After fused MLWE step " << (i + 1)
                  << ": rows=" << state.rows << ", cols=" << state.cols
                  << ", towers=" << state.a_towers.size()
                  << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    }

    std::vector<seal::Ciphertext> outputs =
        pack_mlwe_to_rlwe(context, state, switching_keys, rows_per_ciphertext, mode);
    if (!outputs.empty())
        print_ciphertext_chain(context, "After final fused MLWE ModPack strip[0]", outputs.front());
    return outputs;
#else
    (void)context;
    (void)initial_ciphertexts;
    (void)plain_matrices;
    (void)switching_keys;
    (void)shapes;
    (void)rows_per_ciphertext;
    (void)open_mp;
    throw std::logic_error("fused MLWE chain requires OpenBLAS");
#endif
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
    return multiply_plain_matrix_cipher_matrix_chain_fused_impl(
        context, initial_ciphertexts, plain_matrices, switching_keys, shapes, rows_per_ciphertext, open_mp);
}

MlweMatrixCiphertext decompose_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    long long micros = 0;
    MlweMatrixCiphertext state =
        decompose_rlwe_to_mlwe(context, ciphertexts, first_shape, rows_per_ciphertext, &micros);
    if (timings != nullptr)
        timings->rlwe_to_mlwe_micros = micros;
    return state;
#else
    (void)context;
    (void)ciphertexts;
    (void)first_shape;
    (void)rows_per_ciphertext;
    (void)timings;
    throw std::logic_error("RLWE to MLWE decomposition requires OpenBLAS");
#endif
}

MlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    return multiply_plain_mlwe_matrix(context, state, plain_matrix, shape, rows_per_ciphertext, mode, timings);
#else
    (void)context;
    (void)state;
    (void)plain_matrix;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE PT-CT multiplication requires OpenBLAS");
#endif
}

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    return multiply_encoded_plain_mlwe_matrix(
        context, state, encoded_plain_matrix, shape, rows_per_ciphertext, mode, timings);
#else
    (void)context;
    (void)state;
    (void)encoded_plain_matrix;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE PT-CT multiplication requires OpenBLAS");
#endif
}

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    long long micros = 0;
    auto outputs = pack_mlwe_to_rlwe(context, state, switching_keys, rows_per_ciphertext, mode, &micros);
    if (timings != nullptr)
        timings->mlwe_to_rlwe_micros = micros;
    return outputs;
#else
    (void)context;
    (void)state;
    (void)switching_keys;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE to RLWE packing requires OpenBLAS");
#endif
}

MlweMatrixCiphertext encrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const HostMatrix& matrix,
    size_t rows_per_ciphertext,
    long double scale,
    bool open_mp) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    const size_t rows = row_count(matrix);
    const size_t cols = col_count(matrix);
    const auto context_data = context.get_context_data(context.first_parms_id());
    if (!context_data)
        throw std::invalid_argument("invalid first parms_id for MLWE encryption");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    validate_matrix_for_packing(rows, cols, poly_modulus_degree, "MLWE plaintext matrix");
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext does not match MLWE matrix column count");

    Timer timer(open_mp ? "Pure MLWE encrypt matrix OpenMP" : "Pure MLWE encrypt matrix");
    MlweMatrixCiphertext state;
    state.parms_id = context.first_parms_id();
    state.scale = static_cast<double>(scale);
    state.rows = rows;
    state.cols = cols;

    const auto moduli = coeff_moduli(context, state.parms_id);
    const auto reducers = build_reducers(moduli);
    const std::vector<int64_t> secret_matrix =
        build_secret_convolution_matrix(context, secret_key, rows_per_ciphertext, cols);
    state.a_towers.assign(moduli.size(), std::vector<uint64_t>(rows * poly_modulus_degree, 0));
    state.b_towers.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));

    auto encrypt_tower = [&](size_t tower) {
        const uint64_t modulus = moduli[tower];
        uint64_t seed = 0x726f6a6563745241ULL ^ (0x9e3779b97f4a7c15ULL * (tower + 1));
        auto& a_tower = state.a_towers[tower];
        for (uint64_t& value : a_tower)
            value = random_mod(seed, modulus);

        std::vector<uint64_t> inner_product;
        compute_blas_right_multiply_tower(a_tower, secret_matrix, reducers[tower], inner_product,
                                       rows, poly_modulus_degree, cols);

        auto& b_tower = state.b_towers[tower];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col) {
                const size_t index = row * cols + col;
                const uint64_t encoded = encode_scaled_to_mod(matrix[row][col], scale, modulus);
                b_tower[index] = sub_mod(encoded, inner_product[index], modulus);
            }
        }
    };

    if (open_mp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(clamp_thread_count(moduli.size(), max_openmp_threads()))
#endif
        for (long long tower = 0; tower < static_cast<long long>(moduli.size()); ++tower)
            encrypt_tower(static_cast<size_t>(tower));
    }
    else {
        for (size_t tower = 0; tower < moduli.size(); ++tower)
            encrypt_tower(tower);
    }

    std::cout << "Pure MLWE ciphertext: rows=" << state.rows << ", cols=" << state.cols
              << ", towers=" << state.a_towers.size() << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    return state;
#else
    (void)context;
    (void)secret_key;
    (void)matrix;
    (void)rows_per_ciphertext;
    (void)scale;
    (void)open_mp;
    throw std::logic_error("pure MLWE encryption requires OpenBLAS");
#endif
}

MlweMatrixCiphertext multiply_plain_matrix_mlwe_chain(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& initial_state,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    if (plain_matrices.empty() || plain_matrices.size() != shapes.size())
        throw std::invalid_argument("plain_matrices and shapes must be non-empty and have the same size");

    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    Timer timer(mode == ExecutionMode::openmp ? "Pure MLWE chain OpenMP" : "Pure MLWE chain");
    MlweMatrixCiphertext state = initial_state;
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::cout << "Pure MLWE PT-CT step " << (i + 1) << "/" << shapes.size() << std::endl;
        state = multiply_plain_mlwe_matrix(context, state, plain_matrices[i], shapes[i],
                                           rows_per_ciphertext, mode);
        std::cout << "After pure MLWE step " << (i + 1)
                  << ": rows=" << state.rows << ", cols=" << state.cols
                  << ", towers=" << state.a_towers.size()
                  << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    }
    return state;
#else
    (void)context;
    (void)initial_state;
    (void)plain_matrices;
    (void)shapes;
    (void)rows_per_ciphertext;
    (void)open_mp;
    throw std::logic_error("pure MLWE chain requires OpenBLAS");
#endif
}

HostMatrix decrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& state,
    size_t rows_per_ciphertext) {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    if (state.b_towers.empty())
        throw std::invalid_argument("empty MLWE ciphertext");

    Timer timer("Pure MLWE decrypt matrix");
    const auto context_data = context.get_context_data(state.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    if (rows_per_ciphertext * state.cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext does not match MLWE state column count");

    const auto moduli = coeff_moduli(context, state.parms_id);
    std::vector<uint64_t> inner_product;
    const bool transparent = state.a_towers.empty() || state.a_towers.front().empty();
    if (transparent) {
        inner_product.assign(state.rows * state.cols, 0);
    }
    else {
        const MontgomeryReducer reducer(moduli.front());
        const std::vector<int64_t> secret_matrix =
            build_secret_convolution_matrix(context, secret_key, rows_per_ciphertext, state.cols);
        compute_blas_right_multiply_tower(state.a_towers.front(), secret_matrix, reducer, inner_product,
                                       state.rows, poly_modulus_degree, state.cols);
    }

    HostMatrix decoded(state.rows, std::vector<double>(state.cols, 0.0));
    const uint64_t modulus = moduli.front();
    const auto& b_tower = state.b_towers.front();
    for (size_t row = 0; row < state.rows; ++row) {
        for (size_t col = 0; col < state.cols; ++col) {
            const size_t index = row * state.cols + col;
            const uint64_t value = add_mod(inner_product[index], b_tower[index], modulus);
            decoded[row][col] = static_cast<double>(centered_from_mod(value, modulus)) / state.scale;
        }
    }
    return decoded;
#else
    (void)context;
    (void)secret_key;
    (void)state;
    (void)rows_per_ciphertext;
    throw std::logic_error("pure MLWE decryption requires OpenBLAS");
#endif
}

namespace {

std::vector<std::vector<uint64_t>> encode_plain_matrix_towers(
    const HostMatrix& plain_matrix,
    long double scale,
    const std::vector<uint64_t>& moduli) {
    const size_t rows = row_count(plain_matrix);
    const size_t cols = col_count(plain_matrix);
    const size_t element_count = rows * cols;

    std::vector<std::vector<uint64_t>> encoded(moduli.size(), std::vector<uint64_t>(element_count, 0));
    const bool parallel_encode = rows * moduli.size() >= 1024;

#pragma omp parallel for collapse(2) schedule(static) if(parallel_encode)
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        for (size_t row = 0; row < rows; ++row) {
            const uint64_t modulus = moduli[tower];
            auto& encoded_tower = encoded[tower];
            const auto& plain_row = plain_matrix[row];
            const size_t row_base = row * cols;
            for (size_t col = 0; col < cols; ++col)
                encoded_tower[row_base + col] = encode_scaled_to_mod(plain_row[col], scale, modulus);
        }
    }

    return encoded;
}

MlweMatrixCiphertext add_plain_matrix_to_mlwe_impl(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext,
    const char* timer_label) {
    if (row_count(plain_matrix) != ciphertext.rows || col_count(plain_matrix) != ciphertext.cols)
        throw std::invalid_argument("plain matrix dimensions do not match MLWE ciphertext");
    if (ciphertext.b_towers.empty())
        throw std::invalid_argument("MLWE ciphertext has no B towers");

    Timer timer(timer_label);
    const auto moduli = coeff_moduli(context, ciphertext.parms_id);
    if (ciphertext.b_towers.size() != moduli.size())
        throw std::invalid_argument("MLWE B tower count does not match parms_id");

    const size_t element_count = ciphertext.rows * ciphertext.cols;
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (ciphertext.b_towers[tower].size() != element_count)
            throw std::invalid_argument("unexpected MLWE B tower size");
    }

    const auto encoded_plain = encode_plain_matrix_towers(plain_matrix, ciphertext.scale, moduli);

    MlweMatrixCiphertext result;
    result.parms_id = ciphertext.parms_id;
    result.scale = ciphertext.scale;
    result.rows = ciphertext.rows;
    result.cols = ciphertext.cols;
    result.a_towers = ciphertext.a_towers;
    result.b_towers.assign(moduli.size(), std::vector<uint64_t>(element_count, 0));
    const bool parallel_add = ciphertext.rows * moduli.size() >= 1024;

#pragma omp parallel for collapse(2) schedule(static) if(parallel_add)
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        for (size_t row = 0; row < ciphertext.rows; ++row) {
            const size_t row_base = row * ciphertext.cols;
            intel::hexl::EltwiseAddMod(result.b_towers[tower].data() + row_base,
                                       ciphertext.b_towers[tower].data() + row_base,
                                       encoded_plain[tower].data() + row_base,
                                       ciphertext.cols, moduli[tower]);
        }
    }
    return result;
}

}  // namespace

MlweMatrixCiphertext add_plain_matrix_to_mlwe(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext) {
    return add_plain_matrix_to_mlwe_impl(context, plain_matrix, ciphertext, "MLWE PT-CT add");
}

MlweMatrixCiphertext add_mlwe_to_plain_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& ciphertext,
    const HostMatrix& plain_matrix) {
    return add_plain_matrix_to_mlwe_impl(context, plain_matrix, ciphertext, "MLWE CT-PT add");
}

MlweMatrixCiphertext add_mlwe_ciphertexts(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& lhs,
    const MlweMatrixCiphertext& rhs) {
    if (lhs.rows != rhs.rows || lhs.cols != rhs.cols)
        throw std::invalid_argument("MLWE ciphertext dimensions do not match");
    if (lhs.parms_id != rhs.parms_id)
        throw std::invalid_argument("MLWE ciphertext parms_id values do not match");
    if (std::abs(std::log2(lhs.scale) - std::log2(rhs.scale)) > 1e-3)
        throw std::invalid_argument("MLWE ciphertext scales do not match");
    if (lhs.b_towers.empty() || rhs.b_towers.empty())
        throw std::invalid_argument("MLWE ciphertext has no B towers");

    Timer timer("MLWE CT-CT add");
    MlweMatrixCiphertext result;
    result.parms_id = lhs.parms_id;
    result.scale = lhs.scale;
    result.rows = lhs.rows;
    result.cols = lhs.cols;

    const auto moduli = coeff_moduli(context, lhs.parms_id);
    if (lhs.b_towers.size() != moduli.size() || rhs.b_towers.size() != moduli.size())
        throw std::invalid_argument("MLWE B tower count does not match parms_id");

    result.b_towers.assign(moduli.size(), std::vector<uint64_t>(lhs.rows * lhs.cols, 0));
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (lhs.b_towers[tower].size() != lhs.rows * lhs.cols ||
            rhs.b_towers[tower].size() != lhs.rows * lhs.cols)
            throw std::invalid_argument("unexpected MLWE B tower size");
        intel::hexl::EltwiseAddMod(result.b_towers[tower].data(), lhs.b_towers[tower].data(),
                                   rhs.b_towers[tower].data(), result.b_towers[tower].size(), moduli[tower]);
    }

    const bool lhs_has_a = !lhs.a_towers.empty() && !lhs.a_towers.front().empty();
    const bool rhs_has_a = !rhs.a_towers.empty() && !rhs.a_towers.front().empty();
    if (!lhs_has_a && !rhs_has_a)
        return result;

    const size_t poly_modulus_degree = context.get_context_data(lhs.parms_id)->parms().poly_modulus_degree();
    const size_t a_size = lhs.rows * poly_modulus_degree;
    result.a_towers.assign(moduli.size(), std::vector<uint64_t>(a_size, 0));
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (lhs_has_a && lhs.a_towers[tower].size() != a_size)
            throw std::invalid_argument("unexpected left MLWE A tower size");
        if (rhs_has_a && rhs.a_towers[tower].size() != a_size)
            throw std::invalid_argument("unexpected right MLWE A tower size");

        if (lhs_has_a && rhs_has_a) {
            intel::hexl::EltwiseAddMod(result.a_towers[tower].data(), lhs.a_towers[tower].data(),
                                       rhs.a_towers[tower].data(), a_size, moduli[tower]);
        }
        else if (lhs_has_a) {
            std::copy(lhs.a_towers[tower].begin(), lhs.a_towers[tower].end(), result.a_towers[tower].begin());
        }
        else {
            std::copy(rhs.a_towers[tower].begin(), rhs.a_towers[tower].end(), result.a_towers[tower].begin());
        }
    }
    return result;
}

}  // namespace ckks_matrix
