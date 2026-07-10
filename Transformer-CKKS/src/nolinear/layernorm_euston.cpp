#include "nolinear/layernorm_euston.hpp"

#include "runtime/two_party_runtime.hpp"
#include "seal_compat.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double ckks_scale(const EustonLayerNormConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

double input_ckks_scale(const EustonLayerNormConfig& config) {
    return ckks_scale(config) / static_cast<double>(config.hidden_size);
}

double effective_variance_magnify(const EustonLayerNormConfig& config) {
    const double raw = config.calibration_sum_sq > 0.0
        ? config.calibration_sum_sq
        : config.variance_magnify;
    if (config.use_euston_scale_metadata_tricks && raw >= 1.0) {
        return std::exp2(std::round(std::log2(raw)));
    }
    return raw;
}

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::size_t feature_block_size(const EustonLayerNormConfig& config) {
    if (config.hidden_size == 768) {
        return 256;
    }
    return config.hidden_size;
}

std::size_t feature_block_count(const EustonLayerNormConfig& config) {
    const std::size_t block_size = feature_block_size(config);
    return block_size == 0 ? 0 : config.hidden_size / block_size;
}

std::size_t groups_per_ciphertext(const EustonLayerNormConfig& config) {
    return (config.poly_modulus_degree / 2) / feature_block_size(config);
}

std::size_t slot_ciphertext_count(const EustonLayerNormConfig& config) {
    const std::size_t groups = groups_per_ciphertext(config);
    return ((config.sequence_length + groups - 1) / groups) *
           feature_block_count(config);
}

std::vector<int> hidden_rotation_steps(const EustonLayerNormConfig& config) {
    const std::size_t stride = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    std::vector<int> steps;
    for (std::size_t block = 1; block < block_size; block <<= 1) {
        steps.push_back(static_cast<int>(block * stride));
    }
    return steps;
}

void validate_config(const EustonLayerNormConfig& config) {
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "Euston LayerNorm currently supports sequence length 64, 128, or 256");
    }
    if (config.hidden_size != 768 && config.hidden_size != 1024) {
        throw std::invalid_argument(
            "Euston LayerNorm currently targets hidden_size=768 or 1024");
    }
    if (config.poly_modulus_degree != 16384) {
        throw std::invalid_argument("Euston LayerNorm requires CKKS N=16384");
    }
    const std::size_t block_size = feature_block_size(config);
    if (block_size == 0 || config.hidden_size % block_size != 0 ||
        !is_power_of_two(block_size)) {
        throw std::invalid_argument(
            "LayerNorm feature block size must be a power-of-two divisor of hidden_size");
    }
    if (groups_per_ciphertext(config) == 0 ||
        groups_per_ciphertext(config) * block_size !=
            config.poly_modulus_degree / 2) {
        throw std::invalid_argument(
            "LayerNorm feature block must fill the slot rows exactly");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("LayerNorm thread counts must be positive");
    }
    if (config.variance_magnify <= 0.0 || config.calibration_sum_sq < 0.0 ||
        config.epsilon < 0.0 ||
        config.inverse_bound <= 0.0 ||
        config.inverse_iters < 0 ||
        (config.sqrt_poly_degree != 2 && config.sqrt_poly_degree != 3)) {
        throw std::invalid_argument("invalid Euston LayerNorm approximation parameter");
    }
    if (!config.gamma.empty() && config.gamma.size() != config.hidden_size) {
        throw std::invalid_argument("LayerNorm gamma size mismatch");
    }
    if (!config.beta.empty() && config.beta.size() != config.hidden_size) {
        throw std::invalid_argument("LayerNorm beta size mismatch");
    }
}

void validate_matrix_shape(const HostMatrix& matrix,
                           std::size_t rows,
                           std::size_t cols,
                           const char* label) {
    if (ckks_matrix::row_count(matrix) != rows ||
        ckks_matrix::col_count(matrix) != cols) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
}

void validate_mpc_shares(const linear::MpcMatrixShares& shares,
                         const EustonLayerNormConfig& config) {
    validate_matrix_shape(shares.p0, config.hidden_size,
                          config.sequence_length, "LayerNorm p0");
    validate_matrix_shape(shares.p1, config.hidden_size,
                          config.sequence_length, "LayerNorm p1");
}

std::vector<double> make_x_n_over_2_imag_signs(std::size_t ring_degree) {
    const std::size_t slots = ring_degree / 2;
    const std::uint64_t m = static_cast<std::uint64_t>(ring_degree) << 1;
    const std::uint64_t gen =
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
        5;
#else
        3;
#endif
    std::uint64_t pos = 1;
    std::vector<double> signs(slots, 1.0);
    for (std::size_t i = 0; i < slots; ++i) {
        signs[i] = (pos % 4 == 1) ? 1.0 : -1.0;
        pos = (pos * gen) % m;
    }
    return signs;
}

void negacyclic_right_shift_inplace(seal::Ciphertext& ct,
                                    std::size_t shift,
                                    const seal::SEALContext& context) {
    const auto context_data = context.get_context_data(ct.parms_id());
    if (!context_data) {
        throw std::invalid_argument("invalid parms_id for negacyclic shift");
    }
    const std::size_t coeff_count = ct.poly_modulus_degree();
    shift %= coeff_count;
    if (shift == 0) {
        return;
    }
    const bool was_ntt = ct.is_ntt_form();
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    if (was_ntt) {
        evaluator.transform_from_ntt_inplace(ct);
    }
    const auto& moduli = context_data->parms().coeff_modulus();
    std::vector<std::uint64_t> tmp(shift, 0);
    for (std::size_t component = 0; component < ct.size(); ++component) {
        std::uint64_t* dst = ct.data(component);
        for (const auto& modulus : moduli) {
            std::copy_n(dst + coeff_count - shift, shift, tmp.data());
            for (std::size_t i = coeff_count - shift; i > 0; --i) {
                dst[i - 1 + shift] = dst[i - 1];
            }
            const std::uint64_t q = modulus.value();
            for (std::size_t i = 0; i < shift; ++i) {
                dst[i] = tmp[i] == 0 ? 0 : q - tmp[i];
            }
            dst += coeff_count;
        }
    }
    if (was_ntt) {
        evaluator.transform_to_ntt_inplace(ct);
    }
}

void multiply_by_imaginary_unit_inplace(seal::Ciphertext& ct,
                                        const seal::SEALContext& context) {
    negacyclic_right_shift_inplace(ct, ct.poly_modulus_degree() / 2, context);
}

seal::parms_id_type work_parms_id(const seal::SEALContext& context,
                                  const EustonLayerNormConfig& config) {
    const auto first = context.first_context_data();
    if (!first) {
        throw std::invalid_argument("Euston LayerNorm CKKS chain has no work level");
    }
    if (config.use_euston_scale_metadata_tricks) {
        return first->parms_id();
    }
    if (!first->next_context_data()) {
        throw std::invalid_argument("Euston LayerNorm CKKS chain has no work level");
    }
    return first->next_context_data()->parms_id();
}

std::vector<std::vector<double>> pack_layernorm_slots(
    const HostMatrix& matrix,
    const EustonLayerNormConfig& config) {
    validate_matrix_shape(matrix, config.hidden_size, config.sequence_length,
                          "LayerNorm packed matrix");
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    const std::size_t blocks = feature_block_count(config);
    const std::size_t cts = slot_ciphertext_count(config);
    std::vector<std::vector<double>> packed(cts, std::vector<double>(slots, 0.0));

    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t token_block = token / groups_per_ct;
        const std::size_t group_offset = token % groups_per_ct;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const std::size_t feature_block = feature / block_size;
            const std::size_t local_feature = feature % block_size;
            const std::size_t ct_index = token_block * blocks + feature_block;
            const std::size_t slot = local_feature * groups_per_ct + group_offset;
            packed[ct_index][slot] = matrix[feature][token];
        }
    }
    return packed;
}

HostMatrix unpack_layernorm_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonLayerNormConfig& config) {
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    const std::size_t blocks = feature_block_count(config);
    HostMatrix out(config.hidden_size,
                   std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t token_block = token / groups_per_ct;
        const std::size_t group_offset = token % groups_per_ct;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const std::size_t feature_block = feature / block_size;
            const std::size_t local_feature = feature % block_size;
            const std::size_t ct_index = token_block * blocks + feature_block;
            const std::size_t slot = local_feature * groups_per_ct + group_offset;
            out[feature][token] = decoded[ct_index][slot];
        }
    }
    return out;
}

bool layernorm_debug_enabled() {
    const char* enabled = std::getenv("TRANSFORMER_CKKS_LN_DEBUG");
    return enabled != nullptr && enabled[0] != '\0' && enabled[0] != '0';
}

struct DebugPlainStats {
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    double max_abs = 0.0;
    long double sum = 0.0L;
    std::size_t count = 0;
};

DebugPlainStats debug_ciphertext_stats(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts) {
    seal::CKKSEncoder encoder(context);
    seal::Decryptor decryptor(context, secret_key);
    DebugPlainStats stats;
    for (const seal::Ciphertext& ciphertext : ciphertexts) {
        seal::Plaintext plain;
        decryptor.decrypt(ciphertext, plain);
        std::vector<double> decoded;
        encoder.decode(plain, decoded);
        for (double value : decoded) {
            if (std::isfinite(value)) {
                stats.min = std::min(stats.min, value);
                stats.max = std::max(stats.max, value);
                stats.max_abs = std::max(stats.max_abs, std::abs(value));
                stats.sum += value;
                ++stats.count;
            } else {
                stats.max_abs = std::numeric_limits<double>::infinity();
                return stats;
            }
        }
    }
    return stats;
}

std::size_t debug_chain_index(const seal::SEALContext& context,
                              seal::parms_id_type parms_id) {
    auto data = context.first_context_data();
    std::size_t index = 0;
    while (data) {
        if (data->parms_id() == parms_id) {
            return index;
        }
        data = data->next_context_data();
        ++index;
    }
    return static_cast<std::size_t>(-1);
}

void debug_ciphertext_meta(const char* label,
                           const seal::SEALContext& context,
                           const std::vector<seal::Ciphertext>& ciphertexts) {
    if (ciphertexts.empty()) {
        return;
    }
    const seal::Ciphertext& ct = ciphertexts.front();
    std::cerr << "[layernorm] " << label
              << " scale_log2=" << std::log2(ct.scale())
              << " chain_index=" << debug_chain_index(context, ct.parms_id())
              << " size=" << ct.size()
              << "\n";
}

void debug_ciphertext_plain_stats(const char* label,
                                  const seal::SEALContext& context,
                                  const seal::SecretKey& secret_key,
                                  const std::vector<seal::Ciphertext>& ciphertexts) {
    const DebugPlainStats stats =
        debug_ciphertext_stats(context, secret_key, ciphertexts);
    const double mean = stats.count == 0
        ? 0.0
        : static_cast<double>(stats.sum / static_cast<long double>(stats.count));
    std::cerr << "[layernorm] " << label
              << " min=" << stats.min
              << " max=" << stats.max
              << " max_abs=" << stats.max_abs
              << " mean=" << mean
              << "\n";
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_mask(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return static_cast<double>(centered) / 1000000.0;
}

std::vector<seal::Ciphertext> mpc_to_half_packed_slot_rlwe(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::GaloisKeys& galois_keys,
    const EustonLayerNormConfig& config,
    const linear::MpcMatrixShares& shares,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    const std::vector<std::vector<double>> p0_slots =
        pack_layernorm_slots(shares.p0, config);
    const std::vector<std::vector<double>> p1_slots =
        pack_layernorm_slots(shares.p1, config);

    seal::CKKSEncoder encoder(context);
    const std::size_t slots = encoder.slot_count();
    const double scale = input_ckks_scale(config);
    const seal::parms_id_type parms_id = work_parms_id(context, config);
    const std::vector<double> imag_signs =
        make_x_n_over_2_imag_signs(config.poly_modulus_degree);
    const std::size_t transfer_cts = (p0_slots.size() + 1) / 2;
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    std::vector<seal::Ciphertext> ciphertexts(p0_slots.size());
    std::vector<std::uint64_t> transfer_comm_bytes(transfer_cts, 0);

    auto pack_transfer = [&](std::size_t transfer,
                             seal::CKKSEncoder& local_encoder,
                             seal::Encryptor& local_encryptor,
                             seal::Evaluator& local_evaluator) {
        const std::size_t real_idx = transfer * 2;
        const std::size_t imag_idx = real_idx + 1;
        const bool has_imag = imag_idx < p0_slots.size();
        std::vector<std::complex<double>> p0_pair(slots, {0.0, 0.0});
        std::vector<std::complex<double>> p1_pair(slots, {0.0, 0.0});
        std::fill(p0_pair.begin(), p0_pair.end(), std::complex<double>{0.0, 0.0});
        std::fill(p1_pair.begin(), p1_pair.end(), std::complex<double>{0.0, 0.0});
        for (std::size_t i = 0; i < slots; ++i) {
            const double real_factor = has_imag ? 0.5 : 1.0;
            p0_pair[i].real(real_factor * p0_slots[real_idx][i]);
            p1_pair[i].real(real_factor * p1_slots[real_idx][i]);
            if (has_imag) {
                p0_pair[i].imag(0.5 * imag_signs[i] * p0_slots[imag_idx][i]);
                p1_pair[i].imag(0.5 * imag_signs[i] * p1_slots[imag_idx][i]);
            }
        }

        seal::Plaintext p0_plain;
        seal::Ciphertext encrypted;
        if (runtime && !runtime->is_alice()) {
            encrypted = runtime->recv_seal_object<seal::Ciphertext>(context);
        } else {
            local_encoder.encode(p0_pair, parms_id, scale, p0_plain);
            local_encryptor.encrypt(p0_plain, encrypted);
            transfer_comm_bytes[transfer] = static_cast<std::uint64_t>(
                encrypted.save_size(seal::compr_mode_type::none));
            if (runtime && runtime->is_alice()) {
                runtime->send_seal_object(encrypted);
                return;
            }
        }

        seal::Plaintext p1_plain;
        local_encoder.encode(p1_pair, parms_id, scale, p1_plain);
        local_evaluator.add_plain_inplace(encrypted, p1_plain);

        if (!has_imag) {
            encrypted.scale() = scale;
            ciphertexts[real_idx] = std::move(encrypted);
            return;
        }

        seal::Ciphertext conjugated;
        local_evaluator.complex_conjugate(encrypted, galois_keys, conjugated);

        seal::Ciphertext real_ct;
        local_evaluator.add(encrypted, conjugated, real_ct);
        real_ct.scale() = scale;
        ciphertexts[real_idx] = std::move(real_ct);

        seal::Ciphertext imag_ct;
        local_evaluator.sub(conjugated, encrypted, imag_ct);
        multiply_by_imaginary_unit_inplace(imag_ct, context);
        imag_ct.scale() = scale;
        ciphertexts[imag_idx] = std::move(imag_ct);
    };

    if (!runtime && config.mpc_threads > 1) {
        const int worker_threads = std::min<int>(
            config.mpc_threads, static_cast<int>(transfer_cts));
#if defined(_OPENMP)
#pragma omp parallel num_threads(worker_threads)
#endif
        {
            seal::CKKSEncoder local_encoder(context);
            seal::Encryptor local_encryptor(context, public_key);
            auto evaluator_handle = ckks_matrix::make_evaluator(context);
            seal::Evaluator& local_evaluator = evaluator_handle.get();
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
            for (std::int64_t transfer = 0;
                 transfer < static_cast<std::int64_t>(transfer_cts);
                 ++transfer) {
                pack_transfer(static_cast<std::size_t>(transfer),
                              local_encoder, local_encryptor, local_evaluator);
            }
        }
    } else {
        seal::Encryptor encryptor(context, public_key);
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        for (std::size_t transfer = 0; transfer < transfer_cts; ++transfer) {
            pack_transfer(transfer, encoder, encryptor, evaluator);
        }
    }
    if (runtime && runtime->is_alice()) {
        ciphertexts.clear();
    }
    for (std::uint64_t bytes : transfer_comm_bytes) {
        stage.online_comm_bytes += bytes;
    }
    stage.online_ms = elapsed_ms(start);
    return ciphertexts;
}

void add_const_inplace(const seal::SEALContext& context,
                       seal::CKKSEncoder& encoder,
                       seal::Ciphertext& ct,
                       double value) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Plaintext plain;
    encoder.encode(value, ct.parms_id(), ct.scale(), plain);
    evaluator.add_plain_inplace(ct, plain);
}

void multiply_const_rescale(const seal::SEALContext& context,
                            seal::CKKSEncoder& encoder,
                            const seal::Ciphertext& src,
                            double constant,
                            double plain_scale,
                            double target_scale,
                            seal::Ciphertext& dst) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Plaintext plain;
    encoder.encode(constant, src.parms_id(), plain_scale, plain);
    evaluator.multiply_plain(src, plain, dst);
    evaluator.rescale_to_next_inplace(dst);
    dst.scale() = target_scale;
}

double last_coeff_modulus(const seal::SEALContext& context,
                          seal::parms_id_type parms_id) {
    const auto context_data = context.get_context_data(parms_id);
    if (!context_data) {
        throw std::invalid_argument("invalid parms_id for CKKS scale compensation");
    }
    const auto& moduli = context_data->parms().coeff_modulus();
    if (moduli.empty()) {
        throw std::invalid_argument("CKKS level has no coefficient modulus");
    }
    return static_cast<double>(moduli.back().value());
}

void multiply_const_rescale_to_target(const seal::SEALContext& context,
                                      seal::CKKSEncoder& encoder,
                                      const seal::Ciphertext& src,
                                      double constant,
                                      double target_scale,
                                      seal::Ciphertext& dst) {
    const double plain_scale =
        target_scale * last_coeff_modulus(context, src.parms_id()) /
        src.scale();
    multiply_const_rescale(context, encoder, src, constant, plain_scale,
                           target_scale, dst);
}

void multiply_const_scale_one_inplace(const seal::SEALContext& context,
                                      seal::CKKSEncoder& encoder,
                                      seal::Ciphertext& ct,
                                      double constant) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Plaintext plain;
    encoder.encode(constant, ct.parms_id(), 1.0, plain);
    evaluator.multiply_plain_inplace(ct, plain);
}

void square_rescale_inplace(seal::Ciphertext& ct,
                            seal::Evaluator& evaluator,
                            const seal::RelinKeys& relin_keys,
                            double target_scale) {
    evaluator.square_inplace(ct);
    evaluator.relinearize_inplace(ct, relin_keys);
    evaluator.rescale_to_next_inplace(ct);
    ct.scale() = target_scale;
}

void square_rescale_natural_inplace(seal::Ciphertext& ct,
                                    seal::Evaluator& evaluator,
                                    const seal::RelinKeys& relin_keys) {
    evaluator.square_inplace(ct);
    evaluator.relinearize_inplace(ct, relin_keys);
    evaluator.rescale_to_next_inplace(ct);
}

void multiply_rescale_inplace(seal::Ciphertext& lhs,
                              seal::Ciphertext& rhs,
                              seal::Evaluator& evaluator,
                              const seal::RelinKeys& relin_keys,
                              double target_scale) {
    evaluator.mod_switch_to_inplace(lhs, rhs.parms_id());
    lhs.scale() = target_scale;
    rhs.scale() = target_scale;
    evaluator.multiply_inplace(lhs, rhs);
    evaluator.relinearize_inplace(lhs, relin_keys);
    evaluator.rescale_to_next_inplace(lhs);
    lhs.scale() = target_scale;
}

std::vector<seal::Ciphertext> sum_by_hidden_rotations(
    const seal::SEALContext& context,
    const seal::GaloisKeys& galois_keys,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& input) {
    const std::vector<int> steps = hidden_rotation_steps(config);
    std::vector<seal::Ciphertext> sums = input;
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(sums.size()); ++i) {
            seal::Ciphertext& sum = sums[static_cast<std::size_t>(i)];
            for (int step : steps) {
                seal::Ciphertext rotated;
                evaluator.rotate_vector(sum, step, galois_keys, rotated);
                evaluator.add_inplace(sum, rotated);
            }
        }
    }
    return sums;
}

std::vector<seal::Ciphertext> replicate_feature_block_totals(
    const seal::SEALContext& context,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& partial_sums) {
    const std::size_t blocks = feature_block_count(config);
    if (blocks <= 1) {
        return partial_sums;
    }
    if (partial_sums.size() != slot_ciphertext_count(config)) {
        throw std::invalid_argument("LayerNorm feature-block sum count mismatch");
    }
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    std::vector<seal::Ciphertext> totals(partial_sums.size());
    for (std::size_t token_block = 0;
         token_block < partial_sums.size() / blocks;
         ++token_block) {
        const std::size_t base = token_block * blocks;
        seal::Ciphertext total = partial_sums[base];
        for (std::size_t block = 1; block < blocks; ++block) {
            seal::Ciphertext addend = partial_sums[base + block];
            evaluator.mod_switch_to_inplace(addend, total.parms_id());
            addend.scale() = total.scale();
            evaluator.add_inplace(total, addend);
        }
        for (std::size_t block = 0; block < blocks; ++block) {
            totals[base + block] = total;
        }
    }
    return totals;
}

std::vector<seal::Ciphertext> center_columns(
    const seal::SEALContext& context,
    const seal::GaloisKeys& galois_keys,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& input,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    std::vector<seal::Ciphertext> sums =
        sum_by_hidden_rotations(context, galois_keys, config, input);
    sums = replicate_feature_block_totals(context, config, sums);
    std::vector<seal::Ciphertext> centered(input.size());
    const double input_scale = input_ckks_scale(config);
    const double target_scale = ckks_scale(config);
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        seal::Plaintext hidden_plain;
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(input.size()); ++i) {
            const auto index = static_cast<std::size_t>(i);
            encoder.encode(static_cast<double>(config.hidden_size),
                           input[index].parms_id(), 1.0, hidden_plain);
            evaluator.multiply_plain(input[index], hidden_plain, centered[index]);
            centered[index].scale() = input_scale;
            sums[index].scale() = input_scale;
            evaluator.sub_inplace(centered[index], sums[index]);
            centered[index].scale() = target_scale;
        }
    }
    stage.online_ms = elapsed_ms(start);
    return centered;
}

std::vector<seal::Ciphertext> square_sum_columns(
    const seal::SEALContext& context,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& centered,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    std::vector<seal::Ciphertext> squares = centered;
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(squares.size()); ++i) {
            square_rescale_inplace(squares[static_cast<std::size_t>(i)],
                                   evaluator, relin_keys, target_scale);
        }
    }
    std::vector<seal::Ciphertext> sums =
        sum_by_hidden_rotations(context, galois_keys, config, squares);
    sums = replicate_feature_block_totals(context, config, sums);
    stage.online_ms = elapsed_ms(start);
    return sums;
}

seal::Ciphertext sqrt_one_plus_approx(const seal::SEALContext& context,
                                      const seal::RelinKeys& relin_keys,
                                      seal::CKKSEncoder& encoder,
                                      const EustonLayerNormConfig& config,
                                      seal::Ciphertext x,
                                      double target_scale) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Ciphertext x2 = x;

    if (config.use_euston_scale_metadata_tricks &&
        config.sqrt_poly_degree < 3) {
        square_rescale_natural_inplace(x2, evaluator, relin_keys);
        evaluator.negate_inplace(x2);
        const double common_scale = 8.0 * x2.scale();
        x2.scale() = common_scale;

        seal::Ciphertext half_x = x;
        evaluator.mod_switch_to_inplace(half_x, x2.parms_id());
        const double half_raw_factor =
            common_scale / (2.0 * half_x.scale());
        multiply_const_scale_one_inplace(context, encoder, half_x,
                                         half_raw_factor);
        const double sum_scale = 2.0 * common_scale;
        half_x.scale() = sum_scale;
        multiply_const_scale_one_inplace(context, encoder, x2, 2.0);
        x2.scale() = sum_scale;

        add_const_inplace(context, encoder, half_x, 1.0);
        evaluator.add_inplace(half_x, x2);
        return half_x;
    }

    square_rescale_inplace(x2, evaluator, relin_keys, target_scale);
    seal::Ciphertext x2_scaled;
    multiply_const_rescale_to_target(context, encoder, x2, -1.0 / 8.0,
                                     target_scale, x2_scaled);

    seal::Ciphertext half_x;
    multiply_const_rescale_to_target(context, encoder, x, 0.5,
                                     target_scale, half_x);
    evaluator.mod_switch_to_inplace(half_x, x2_scaled.parms_id());
    half_x.scale() = target_scale;
    add_const_inplace(context, encoder, half_x, 1.0);
    x2_scaled.scale() = half_x.scale();
    evaluator.add_inplace(half_x, x2_scaled);
    half_x.scale() = target_scale;
    if (config.sqrt_poly_degree >= 3) {
        seal::Ciphertext x3 = x;
        seal::Ciphertext x2_for_x3 = x2;
        multiply_rescale_inplace(x3, x2_for_x3, evaluator, relin_keys,
                                 target_scale);
        seal::Ciphertext x3_scaled;
        multiply_const_rescale_to_target(context, encoder, x3, 1.0 / 16.0,
                                         target_scale, x3_scaled);
        evaluator.mod_switch_to_inplace(half_x, x3_scaled.parms_id());
        half_x.scale() = x3_scaled.scale();
        evaluator.add_inplace(half_x, x3_scaled);
        half_x.scale() = target_scale;
    }
    return half_x;
}

std::vector<seal::Ciphertext> sqrt_denominator(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& square_sums,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    std::vector<seal::Ciphertext> roots(square_sums.size());
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0;
             i < static_cast<std::int64_t>(square_sums.size()); ++i) {
            const auto index = static_cast<std::size_t>(i);
            seal::Ciphertext normalized;
            const double variance_magnify =
                effective_variance_magnify(config);
            const bool metadata_magnify =
                config.use_euston_scale_metadata_tricks &&
                variance_magnify >= 1.0;
            const double epsilon_sum =
                static_cast<double>(config.hidden_size) * config.epsilon;
            if (metadata_magnify) {
                normalized = square_sums[index];
                if (epsilon_sum != 0.0) {
                    add_const_inplace(context, encoder, normalized, epsilon_sum);
                }
                normalized.scale() *= variance_magnify;
            } else {
                normalized = square_sums[index];
                if (epsilon_sum != 0.0) {
                    add_const_inplace(context, encoder, normalized, epsilon_sum);
                }
                const double desired_scale = target_scale;
                const double raw_factor =
                    desired_scale / (normalized.scale() * variance_magnify);
                multiply_const_scale_one_inplace(context, encoder, normalized,
                                                 raw_factor);
                normalized.scale() = desired_scale;
            }
            add_const_inplace(context, encoder, normalized, -1.0);
            if (metadata_magnify && config.sqrt_poly_degree >= 3) {
                seal::Ciphertext lowered;
                multiply_const_rescale_to_target(context, encoder, normalized,
                                                 1.0, target_scale, lowered);
                normalized = std::move(lowered);
            }
            roots[index] = sqrt_one_plus_approx(
                context, relin_keys, encoder, config, normalized, target_scale);
            const double inverse_input_scale =
                target_scale *
                (config.sqrt_poly_degree >= 3
                     ? std::min(variance_magnify, 3.0)
                     : variance_magnify);
            const double raise_threshold =
                config.sqrt_poly_degree >= 3 ? inverse_input_scale
                                             : inverse_input_scale / 4.0;
            if (roots[index].scale() < raise_threshold) {
                const double raw_factor =
                    inverse_input_scale / roots[index].scale();
                multiply_const_scale_one_inplace(context, encoder, roots[index],
                                                 raw_factor);
                roots[index].scale() = inverse_input_scale;
            }
        }
    }
    stage.online_ms = elapsed_ms(start);
    return roots;
}

seal::Ciphertext inverse_euston(const seal::SEALContext& context,
                                const seal::RelinKeys& relin_keys,
                                seal::CKKSEncoder& encoder,
                                const EustonLayerNormConfig& config,
                                seal::Ciphertext x,
                                double) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    x.scale() *= config.inverse_bound;

    seal::Plaintext one;
    encoder.encode(1.0, x.parms_id(), x.scale(), one);
    seal::Ciphertext y;
    evaluator.sub_plain(x, one, y);
    evaluator.negate_inplace(y);

    seal::Ciphertext tmp;
    evaluator.add_plain(y, one, tmp);
    seal::Ciphertext res = tmp;
    for (int i = 0; i < config.inverse_iters; ++i) {
        evaluator.square_inplace(y);
        evaluator.relinearize_inplace(y, relin_keys);
        evaluator.rescale_to_next_inplace(y);
        encoder.encode(1.0, y.parms_id(), y.scale(), one);
        evaluator.add_plain(y, one, tmp);
        evaluator.mod_switch_to_inplace(res, tmp.parms_id());
        evaluator.multiply_inplace(res, tmp);
        evaluator.relinearize_inplace(res, relin_keys);
        evaluator.rescale_to_next_inplace(res);
    }
    res.scale() *= config.inverse_bound;
    return res;
}

std::vector<seal::Ciphertext> inverse_denominator(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& roots,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    std::vector<seal::Ciphertext> inverses(roots.size());
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(roots.size()); ++i) {
            inverses[static_cast<std::size_t>(i)] =
                inverse_euston(context, relin_keys, encoder, config,
                               roots[static_cast<std::size_t>(i)], target_scale);
        }
    }
    stage.online_ms = elapsed_ms(start);
    return inverses;
}

void normalize_inplace(const seal::SEALContext& context,
                       const seal::RelinKeys& relin_keys,
                       const EustonLayerNormConfig& config,
                       const std::vector<seal::Ciphertext>& inverses,
                       std::vector<seal::Ciphertext>& centered,
                       EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    const double variance_magnify = effective_variance_magnify(config);
    double final_factor =
        std::sqrt(static_cast<double>(config.hidden_size) /
                  variance_magnify);
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        seal::CKKSEncoder encoder(context);
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0;
             i < static_cast<std::int64_t>(centered.size()); ++i) {
            const auto index = static_cast<std::size_t>(i);
            if (std::abs(final_factor - 1.0) > 1e-12) {
                seal::Ciphertext scaled;
                multiply_const_rescale_to_target(context, encoder,
                                                 centered[index],
                                                 final_factor, target_scale,
                                                 scaled);
                centered[index] = std::move(scaled);
            }
            seal::Ciphertext inv = inverses[index];
            evaluator.mod_switch_to_inplace(centered[index], inv.parms_id());
            evaluator.multiply_inplace(centered[index], inv);
            evaluator.relinearize_inplace(centered[index], relin_keys);
            evaluator.rescale_to_next_inplace(centered[index]);
        }
    }
    stage.online_ms = elapsed_ms(start);
}

linear::MpcMatrixShares slot_rlwe_to_mpc_shares(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const EustonLayerNormConfig& config,
    const std::vector<seal::Ciphertext>& ciphertexts,
    EustonLayerNormStage& stage) {
    const auto start = Clock::now();
    seal::CKKSEncoder encoder(context);
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    const std::size_t slots = encoder.slot_count();
    std::uint64_t seed = config.mask_seed;
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    const std::size_t ct_count =
        (runtime && runtime->is_alice())
            ? slot_ciphertext_count(config)
            : ciphertexts.size();
    std::vector<std::vector<double>> p0_slots(
        ct_count, std::vector<double>(slots, 0.0));
    std::vector<std::vector<double>> p1_slots(
        ct_count, std::vector<double>(slots, 0.0));
    const std::vector<double> imag_signs =
        make_x_n_over_2_imag_signs(config.poly_modulus_degree);

    if (!runtime && config.mpc_threads > 1 && ct_count > 2) {
        std::vector<std::vector<double>> real_masks(
            ct_count, std::vector<double>(slots, 0.0));
        std::vector<std::vector<double>> imag_masks(
            ct_count, std::vector<double>(slots, 0.0));
        for (std::size_t ct_index = 0; ct_index < ct_count; ct_index += 2) {
            const std::size_t imag_index = ct_index + 1;
            const bool has_imag = imag_index < ct_count;
            for (std::size_t i = 0; i < slots; ++i) {
                real_masks[ct_index][i] = sample_mask(seed);
                if (has_imag) {
                    imag_masks[imag_index][i] = sample_mask(seed);
                }
            }
        }

        const std::size_t pair_count = (ct_count + 1) / 2;
        const int worker_threads = std::min(
            config.mpc_threads, static_cast<int>(pair_count));
        std::vector<std::uint64_t> pair_comm_bytes(pair_count, 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(worker_threads)
#endif
        for (long long pair = 0; pair < static_cast<long long>(pair_count); ++pair) {
            const std::size_t ct_index = static_cast<std::size_t>(pair) * 2;
            const std::size_t imag_index = ct_index + 1;
            const bool has_imag = imag_index < ct_count;
            seal::CKKSEncoder local_encoder(context);
            auto local_evaluator_handle = ckks_matrix::make_evaluator(context);
            seal::Evaluator& local_evaluator = local_evaluator_handle.get();
            seal::Decryptor local_decryptor(context, secret_key);

            seal::Plaintext mask_plain;
            local_encoder.encode(real_masks[ct_index],
                                 ciphertexts[ct_index].parms_id(),
                                 ciphertexts[ct_index].scale(), mask_plain);
            seal::Ciphertext packed = ciphertexts[ct_index];
            local_evaluator.add_plain_inplace(packed, mask_plain);

            if (has_imag) {
                seal::Plaintext imag_mask_plain;
                local_encoder.encode(imag_masks[imag_index],
                                     ciphertexts[imag_index].parms_id(),
                                     ciphertexts[imag_index].scale(),
                                     imag_mask_plain);
                seal::Ciphertext masked_imag = ciphertexts[imag_index];
                local_evaluator.add_plain_inplace(masked_imag, imag_mask_plain);
                multiply_by_imaginary_unit_inplace(masked_imag, context);
                local_evaluator.add_inplace(packed, masked_imag);
            }
            pair_comm_bytes[static_cast<std::size_t>(pair)] =
                static_cast<std::uint64_t>(
                    packed.save_size(seal::compr_mode_type::none));

            seal::Plaintext plain;
            local_decryptor.decrypt(packed, plain);
            std::vector<std::complex<double>> decoded;
            local_encoder.decode(plain, decoded);
            for (std::size_t i = 0; i < slots; ++i) {
                p0_slots[ct_index][i] = decoded[i].real();
                p1_slots[ct_index][i] = -real_masks[ct_index][i];
                if (has_imag) {
                    p0_slots[imag_index][i] =
                        imag_signs[i] * decoded[i].imag();
                    p1_slots[imag_index][i] = -imag_masks[imag_index][i];
                }
            }
        }
        for (std::uint64_t bytes : pair_comm_bytes) {
            stage.online_comm_bytes += bytes;
        }
    } else {
        std::vector<double> mask_slots(slots, 0.0);
        std::vector<double> imag_mask_slots(slots, 0.0);
        for (std::size_t ct_index = 0; ct_index < ct_count; ct_index += 2) {
            const std::size_t imag_index = ct_index + 1;
            const bool has_imag = imag_index < ct_count;
            for (std::size_t i = 0; i < slots; ++i) {
                mask_slots[i] = sample_mask(seed);
                imag_mask_slots[i] = has_imag ? sample_mask(seed) : 0.0;
            }

            seal::Ciphertext packed;
            if (runtime && runtime->is_alice()) {
                packed = runtime->recv_seal_object<seal::Ciphertext>(context);
            } else {
                seal::Plaintext mask_plain;
                encoder.encode(mask_slots, ciphertexts[ct_index].parms_id(),
                               ciphertexts[ct_index].scale(), mask_plain);
                seal::Ciphertext masked_real = ciphertexts[ct_index];
                evaluator.add_plain_inplace(masked_real, mask_plain);

                packed = masked_real;
                if (has_imag) {
                    seal::Plaintext imag_mask_plain;
                    encoder.encode(imag_mask_slots,
                                   ciphertexts[imag_index].parms_id(),
                                   ciphertexts[imag_index].scale(),
                                   imag_mask_plain);
                    seal::Ciphertext masked_imag = ciphertexts[imag_index];
                    evaluator.add_plain_inplace(masked_imag, imag_mask_plain);
                    multiply_by_imaginary_unit_inplace(masked_imag, context);
                    evaluator.add_inplace(packed, masked_imag);
                }
                const std::uint64_t packed_bytes =
                    static_cast<std::uint64_t>(
                        packed.save_size(seal::compr_mode_type::none));
                if (runtime) {
                    runtime->send_seal_object(packed);
                }
                stage.online_comm_bytes += packed_bytes;
            }

            if (!runtime || runtime->is_alice()) {
                seal::Decryptor decryptor(context, secret_key);
                seal::Plaintext plain;
                decryptor.decrypt(packed, plain);
                std::vector<std::complex<double>> decoded;
                encoder.decode(plain, decoded);
                for (std::size_t i = 0; i < slots; ++i) {
                    p0_slots[ct_index][i] = decoded[i].real();
                    if (has_imag) {
                        p0_slots[imag_index][i] =
                            imag_signs[i] * decoded[i].imag();
                    }
                }
            }
            if (!runtime || !runtime->is_alice()) {
                for (std::size_t i = 0; i < slots; ++i) {
                    p1_slots[ct_index][i] = -mask_slots[i];
                    if (has_imag) {
                        p1_slots[imag_index][i] = -imag_mask_slots[i];
                    }
                }
            }
        }
    }

    linear::MpcMatrixShares shares;
    shares.p0 = unpack_layernorm_slots(p0_slots, config);
    shares.p1 = unpack_layernorm_slots(p1_slots, config);
    stage.online_ms = elapsed_ms(start);
    return shares;
}

void apply_public_affine_inplace(linear::MpcMatrixShares& shares,
                                 const EustonLayerNormConfig& config) {
    if (config.gamma.empty() && config.beta.empty()) {
        return;
    }
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    for (std::size_t feature = 0; feature < rows; ++feature) {
        const double gamma =
            config.gamma.empty() ? 1.0 : config.gamma[feature];
        const double beta =
            config.beta.empty() ? 0.0 : config.beta[feature];
        for (std::size_t token = 0; token < cols; ++token) {
            shares.p0[feature][token] =
                gamma * shares.p0[feature][token] + beta;
            shares.p1[feature][token] =
                gamma * shares.p1[feature][token];
        }
    }
}

double sqrt_one_plus_plain_approx(double x,
                                  const EustonLayerNormConfig& config) {
    const double x2 = x * x;
    double result = 1.0 + 0.5 * x - 0.125 * x2;
    if (config.sqrt_poly_degree >= 3) {
        result += 0.0625 * x2 * x;
    }
    return result;
}

double inverse_euston_plain_approx(double x,
                                   const EustonLayerNormConfig& config) {
    const double scaled = x / config.inverse_bound;
    double y = 1.0 - scaled;
    double result = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        result *= (1.0 + y);
    }
    return result / config.inverse_bound;
}

}  // namespace

EustonLayerNormConfig bert_large_128_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 128;
    return config;
}

EustonLayerNormConfig bert_large_256_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 256;
    return config;
}

EustonLayerNormConfig gpt2_64_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 64;
    config.hidden_size = 768;
    return config;
}

EustonLayerNormConfig bert_base_128_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 128;
    config.hidden_size = 768;
    return config;
}

seal::SEALContext make_euston_layernorm_context(
    const EustonLayerNormConfig& config) {
    validate_config(config);
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(config.poly_modulus_degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(
        config.poly_modulus_degree, config.coeff_modulus_bits));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

void create_euston_layernorm_keys(
    const seal::SEALContext&,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config) {
    std::vector<int> steps = hidden_rotation_steps(config);
    steps.push_back(0);  // complex conjugation for half-packed transfer.
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    keygen.create_galois_keys(steps, galois_keys);
    keygen.create_relin_keys(relin_keys);
}

EustonLayerNormResult run_euston_layernorm(
    const EustonLayerNormConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares) {
    validate_config(config);
    validate_mpc_shares(input_transposed_shares, config);
    const auto total_start = Clock::now();

    EustonLayerNormResult result;
    result.groups_per_ciphertext = groups_per_ciphertext(config);
    result.slot_ciphertexts = slot_ciphertext_count(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
    result.rotations_per_sum = hidden_rotation_steps(config).size();
    result.total_rotations =
        2 * result.slot_ciphertexts * result.rotations_per_sum;

    std::vector<seal::Ciphertext> input_cts =
        mpc_to_half_packed_slot_rlwe(context, public_key, galois_keys,
                                     config, input_transposed_shares,
                                     result.mpc_to_slot_rlwe);

    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        result.normalized_mpc =
            slot_rlwe_to_mpc_shares(context, secret_key, config, input_cts,
                                    result.slot_rlwe_to_mpc);
        apply_public_affine_inplace(result.normalized_mpc, config);
        result.normalized = open_layernorm_shares(result.normalized_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    std::vector<seal::Ciphertext> centered =
        center_columns(context, galois_keys, config, input_cts,
                       result.he_center);
    const bool debug = layernorm_debug_enabled();
    if (debug) {
        debug_ciphertext_meta("centered", context, centered);
        debug_ciphertext_plain_stats("centered", context, secret_key, centered);
    }

    std::vector<seal::Ciphertext> square_sums =
        square_sum_columns(context, galois_keys, relin_keys, config,
                           centered, result.he_square_sum);
    if (debug) {
        debug_ciphertext_meta("square_sums", context, square_sums);
        debug_ciphertext_plain_stats("square_sums", context, secret_key, square_sums);
    }

    std::vector<seal::Ciphertext> roots =
        sqrt_denominator(context, relin_keys, config, square_sums,
                         result.he_sqrt);
    if (debug) {
        debug_ciphertext_meta("roots", context, roots);
        debug_ciphertext_plain_stats("roots", context, secret_key, roots);
    }

    std::vector<seal::Ciphertext> inverses =
        inverse_denominator(context, relin_keys, config, roots,
                            result.he_inverse);
    if (debug) {
        debug_ciphertext_meta("inverses", context, inverses);
        debug_ciphertext_plain_stats("inverses", context, secret_key, inverses);
    }

    normalize_inplace(context, relin_keys, config, inverses, centered,
                      result.he_normalize);
    if (debug) {
        debug_ciphertext_meta("normalized_ct", context, centered);
        debug_ciphertext_plain_stats("normalized_ct", context, secret_key, centered);
    }

    result.normalized_mpc =
        slot_rlwe_to_mpc_shares(context, secret_key, config, centered,
                                result.slot_rlwe_to_mpc);
    apply_public_affine_inplace(result.normalized_mpc, config);
    result.normalized = open_layernorm_shares(result.normalized_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

linear::HostMatrix open_layernorm_shares(
    const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "LayerNorm p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

linear::HostMatrix reference_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.hidden_size,
                          config.sequence_length, "LayerNorm reference input");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            mean += input_transposed[feature][token];
        }
        mean /= static_cast<double>(config.hidden_size);

        double sum_sq = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            sum_sq += centered * centered;
        }
        const double denom =
            std::sqrt(sum_sq / static_cast<double>(config.hidden_size) +
                      config.epsilon);
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double gamma =
                config.gamma.empty() ? 1.0 : config.gamma[feature];
            const double beta =
                config.beta.empty() ? 0.0 : config.beta[feature];
            output[feature][token] =
                gamma * (input_transposed[feature][token] - mean) / denom + beta;
        }
    }
    return output;
}

linear::HostMatrix reference_euston_layernorm_approx(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.hidden_size,
                          config.sequence_length,
                          "LayerNorm approximate reference input");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
    const double variance_magnify = effective_variance_magnify(config);
    const double final_factor =
        std::sqrt(static_cast<double>(config.hidden_size) / variance_magnify);
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            mean += input_transposed[feature][token];
        }
        mean /= static_cast<double>(config.hidden_size);

        double sum_sq = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            sum_sq += centered * centered;
        }

        const double normalized_sum =
            (sum_sq + static_cast<double>(config.hidden_size) * config.epsilon) /
                variance_magnify - 1.0;
        const double root =
            sqrt_one_plus_plain_approx(normalized_sum, config);
        const double inverse =
            inverse_euston_plain_approx(root, config);
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double gamma =
                config.gamma.empty() ? 1.0 : config.gamma[feature];
            const double beta =
                config.beta.empty() ? 0.0 : config.beta[feature];
            output[feature][token] =
                gamma * (input_transposed[feature][token] - mean) *
                    final_factor * inverse + beta;
        }
    }
    return output;
}

}  // namespace transformer_ckks::nolinear
