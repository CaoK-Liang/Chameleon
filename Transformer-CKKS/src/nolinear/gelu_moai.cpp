#include "nolinear/gelu_moai.hpp"

#include "runtime/two_party_runtime.hpp"
#include "seal_compat.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double ckks_scale(const MoaiGeluConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

std::size_t groups_per_ciphertext(const MoaiGeluConfig& config) {
    return (config.poly_modulus_degree / 2) / config.intermediate_size;
}

std::size_t slot_ciphertext_count(const MoaiGeluConfig& config) {
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t values = config.intermediate_size * config.sequence_length;
    return (values + slots - 1) / slots;
}

void validate_config(const MoaiGeluConfig& config) {
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "MOAI GELU currently supports sequence length 64, 128, or 256");
    }
    if (config.intermediate_size != 3072 &&
        config.intermediate_size != 4096) {
        throw std::invalid_argument(
            "MOAI GELU currently targets intermediate_size=3072 or 4096");
    }
    if (config.poly_modulus_degree != 32768) {
        throw std::invalid_argument("MOAI GELU requires CKKS N=32768");
    }
    if (groups_per_ciphertext(config) == 0 ||
        config.intermediate_size > config.poly_modulus_degree / 2) {
        throw std::invalid_argument(
            "GELU intermediate dimension must fit in a ciphertext");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("GELU thread counts must be positive");
    }
    if (config.input_scale_factor <= 0.0) {
        throw std::invalid_argument("input_scale_factor must be positive");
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
                         const MoaiGeluConfig& config) {
    validate_matrix_shape(shares.p0, config.intermediate_size,
                          config.sequence_length, "GELU p0");
    validate_matrix_shape(shares.p1, config.intermediate_size,
                          config.sequence_length, "GELU p1");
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

seal::parms_id_type work_parms_id(const seal::SEALContext& context) {
    const auto first = context.first_context_data();
    if (!first) {
        throw std::invalid_argument("MOAI GELU CKKS chain has no work level");
    }
    return first->parms_id();
}

std::vector<std::vector<double>> pack_gelu_slots(
    const HostMatrix& matrix,
    const MoaiGeluConfig& config) {
    validate_matrix_shape(matrix, config.intermediate_size,
                          config.sequence_length, "GELU packed matrix");
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t cts = slot_ciphertext_count(config);
    std::vector<std::vector<double>> packed(cts, std::vector<double>(slots, 0.0));

    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        for (std::size_t feature = 0; feature < config.intermediate_size; ++feature) {
            const std::size_t linear_index =
                token * config.intermediate_size + feature;
            const std::size_t ct_index = linear_index / slots;
            const std::size_t slot = linear_index % slots;
            packed[ct_index][slot] = matrix[feature][token];
        }
    }
    return packed;
}

HostMatrix unpack_gelu_slots(
    const std::vector<std::vector<double>>& decoded,
    const MoaiGeluConfig& config) {
    const std::size_t slots = config.poly_modulus_degree / 2;
    HostMatrix out(config.intermediate_size,
                   std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        for (std::size_t feature = 0; feature < config.intermediate_size; ++feature) {
            const std::size_t linear_index =
                token * config.intermediate_size + feature;
            const std::size_t ct_index = linear_index / slots;
            const std::size_t slot = linear_index % slots;
            out[feature][token] = decoded[ct_index][slot];
        }
    }
    return out;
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
    const MoaiGeluConfig& config,
    const linear::MpcMatrixShares& shares,
    MoaiGeluStage& stage) {
    const auto start = Clock::now();
    const std::vector<std::vector<double>> p0_slots =
        pack_gelu_slots(shares.p0, config);
    const std::vector<std::vector<double>> p1_slots =
        pack_gelu_slots(shares.p1, config);

    seal::CKKSEncoder encoder(context);
    const std::size_t slots = encoder.slot_count();
    const double scale = ckks_scale(config);
    const seal::parms_id_type parms_id = work_parms_id(context);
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

void multiply_plain_rescale_inplace(const seal::SEALContext& context,
                                    seal::CKKSEncoder& encoder,
                                    seal::Evaluator& evaluator,
                                    seal::Ciphertext& ct,
                                    double constant,
                                    double plain_scale,
                                    double target_scale) {
    seal::Plaintext plain;
    encoder.encode(constant, ct.parms_id(), plain_scale, plain);
    evaluator.multiply_plain_inplace(ct, plain);
    evaluator.rescale_to_next_inplace(ct);
    ct.scale() = target_scale;
}

const std::array<double, 25>& moai_gelu_coeff_high_to_low() {
    static const std::array<double, 25> coeffs = {
        3.18006986e-24, 5.70792114e-22, 3.97205561e-20,
        1.31854608e-18, 1.64153184e-17, -2.33052347e-16,
        -9.78309547e-15, -6.72238500e-14, 1.43093357e-12,
        2.41129634e-11, -4.00991558e-11, -3.06661368e-09,
        -1.00479838e-08, 2.05368974e-07, 1.25666834e-06,
        -7.76703686e-06, -6.75419265e-05, 1.62401656e-04,
        1.97100905e-03, -1.70511673e-03, -3.22621248e-02,
        7.22135066e-03, 3.39374355e-01, 4.92938360e-01,
        1.21149468e-02};
    return coeffs;
}

std::array<double, 25> scaled_moai_coefficients(double input_scale_factor) {
    std::array<double, 25> coeffs = moai_gelu_coeff_high_to_low();
    const double inv_s0 = 1.0 / input_scale_factor;
    double factor = inv_s0;
    for (int i = 23; i >= 0; --i) {
        coeffs[static_cast<std::size_t>(i)] *= factor;
        factor *= inv_s0;
    }
    return coeffs;
}

seal::Ciphertext eval_moai_gelu_v2_ciphertext(
    const seal::SEALContext& context,
    seal::CKKSEncoder& encoder,
    seal::Evaluator& evaluator,
    const seal::RelinKeys& relin_keys,
    const MoaiGeluConfig& config,
    const seal::Ciphertext& input) {
    const double target_scale = ckks_scale(config);
    const std::array<double, 25> coeffs =
        scaled_moai_coefficients(config.input_scale_factor);

    std::vector<seal::Ciphertext> x_n(25);
    x_n[1] = input;
    multiply_plain_rescale_inplace(context, encoder, evaluator, x_n[1],
                                   config.input_scale_factor,
                                   x_n[1].scale(), target_scale);

    evaluator.square(x_n[1], x_n[2]);
    evaluator.relinearize_inplace(x_n[2], relin_keys);
    evaluator.rescale_to_next_inplace(x_n[2]);
    x_n[2].scale() = target_scale;

    evaluator.square(x_n[2], x_n[4]);
    evaluator.relinearize_inplace(x_n[4], relin_keys);
    evaluator.rescale_to_next_inplace(x_n[4]);
    x_n[4].scale() = target_scale;

    evaluator.square(x_n[4], x_n[8]);
    evaluator.relinearize_inplace(x_n[8], relin_keys);
    evaluator.rescale_to_next_inplace(x_n[8]);
    x_n[8].scale() = target_scale;

    evaluator.square(x_n[8], x_n[16]);
    evaluator.relinearize_inplace(x_n[16], relin_keys);
    evaluator.rescale_to_next_inplace(x_n[16]);
    x_n[16].scale() = target_scale;

    for (int i = 2; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[1], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[1], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 1)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 1)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 1)]);
        x_n[static_cast<std::size_t>(i + 1)].scale() = target_scale;
    }

    for (int i = 4; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[2], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[2], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 2)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 2)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 2)]);
        x_n[static_cast<std::size_t>(i + 2)].scale() = target_scale;
    }

    for (int i = 4; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[3], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[3], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 3)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 3)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 3)]);
        x_n[static_cast<std::size_t>(i + 3)].scale() = target_scale;
    }

    for (int i = 8; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[4], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[4], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 4)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 4)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 4)]);
        x_n[static_cast<std::size_t>(i + 4)].scale() = target_scale;
    }

    for (int i = 8; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[5], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[5], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 5)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 5)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 5)]);
        x_n[static_cast<std::size_t>(i + 5)].scale() = target_scale;
    }

    for (int i = 8; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[6], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[6], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 6)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 6)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 6)]);
        x_n[static_cast<std::size_t>(i + 6)].scale() = target_scale;
    }

    for (int i = 8; i < 17; i *= 2) {
        evaluator.mod_switch_to_inplace(x_n[7], x_n[static_cast<std::size_t>(i)].parms_id());
        evaluator.multiply(x_n[7], x_n[static_cast<std::size_t>(i)],
                           x_n[static_cast<std::size_t>(i + 7)]);
        evaluator.relinearize_inplace(x_n[static_cast<std::size_t>(i + 7)],
                                      relin_keys);
        evaluator.rescale_to_next_inplace(x_n[static_cast<std::size_t>(i + 7)]);
        x_n[static_cast<std::size_t>(i + 7)].scale() = target_scale;
    }

    evaluator.mod_switch_to_inplace(x_n[8], x_n[16].parms_id());
    evaluator.multiply(x_n[8], x_n[16], x_n[24]);
    evaluator.relinearize_inplace(x_n[24], relin_keys);
    evaluator.rescale_to_next_inplace(x_n[24]);
    x_n[24].scale() = target_scale;

    seal::Ciphertext result;
    for (int i = 1; i < 25; ++i) {
        auto& power = x_n[static_cast<std::size_t>(i)];
        evaluator.mod_switch_to_inplace(power, x_n[24].parms_id());
        multiply_plain_rescale_inplace(
            context, encoder, evaluator, power,
            coeffs[static_cast<std::size_t>(24 - i)],
            power.scale(), target_scale);
        if (i == 1) {
            result = power;
        } else {
            evaluator.add_inplace(result, power);
        }
    }

    seal::Plaintext constant;
    encoder.encode(coeffs[24], result.parms_id(), result.scale(), constant);
    evaluator.add_plain_inplace(result, constant);
    result.scale() = target_scale;
    return result;
}

std::vector<seal::Ciphertext> eval_moai_gelu_polynomial(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const MoaiGeluConfig& config,
    const std::vector<seal::Ciphertext>& input,
    MoaiGeluStage& stage) {
    const auto start = Clock::now();
    std::vector<seal::Ciphertext> output(input.size());
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0;
             i < static_cast<std::int64_t>(input.size()); ++i) {
            output[static_cast<std::size_t>(i)] =
                eval_moai_gelu_v2_ciphertext(
                    context, encoder, evaluator, relin_keys, config,
                    input[static_cast<std::size_t>(i)]);
        }
    }
    stage.online_ms = elapsed_ms(start);
    return output;
}

linear::MpcMatrixShares slot_rlwe_to_mpc_shares(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MoaiGeluConfig& config,
    const std::vector<seal::Ciphertext>& ciphertexts,
    MoaiGeluStage& stage) {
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
    shares.p0 = unpack_gelu_slots(p0_slots, config);
    shares.p1 = unpack_gelu_slots(p1_slots, config);
    stage.online_ms = elapsed_ms(start);
    return shares;
}

double eval_moai_poly_scalar(double x) {
    const auto& coeffs = moai_gelu_coeff_high_to_low();
    double y = 0.0;
    for (double coeff : coeffs) {
        y = y * x + coeff;
    }
    return y;
}

double exact_gelu_scalar(double x) {
    return 0.5 * x * (1.0 + std::tanh(
        std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

}  // namespace

MoaiGeluConfig bert_large_128_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 128;
    return config;
}

MoaiGeluConfig bert_large_256_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 256;
    return config;
}

MoaiGeluConfig bert_base_64_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 64;
    config.intermediate_size = 3072;
    return config;
}

MoaiGeluConfig bert_base_128_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 128;
    config.intermediate_size = 3072;
    return config;
}

seal::SEALContext make_moai_gelu_context(
    const MoaiGeluConfig& config) {
    validate_config(config);
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(config.poly_modulus_degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(
        config.poly_modulus_degree, config.coeff_modulus_bits));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

void create_moai_gelu_keys(
    const seal::SEALContext&,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const MoaiGeluConfig&) {
    keygen.create_galois_keys(std::vector<int>{0}, galois_keys);
    keygen.create_relin_keys(relin_keys);
}

MoaiGeluResult run_moai_gelu(
    const MoaiGeluConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares) {
    validate_config(config);
    validate_mpc_shares(input_transposed_shares, config);
    const auto total_start = Clock::now();

    MoaiGeluResult result;
    result.groups_per_ciphertext = groups_per_ciphertext(config);
    result.slot_ciphertexts = slot_ciphertext_count(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;

    std::vector<seal::Ciphertext> input_cts =
        mpc_to_half_packed_slot_rlwe(context, public_key, galois_keys,
                                     config, input_transposed_shares,
                                     result.mpc_to_slot_rlwe);

    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        result.gelu_mpc =
            slot_rlwe_to_mpc_shares(context, secret_key, config, input_cts,
                                    result.slot_rlwe_to_mpc);
        result.gelu = open_moai_gelu_shares(result.gelu_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    std::vector<seal::Ciphertext> gelu_cts =
        eval_moai_gelu_polynomial(context, relin_keys, config, input_cts,
                                  result.he_polynomial);

    result.gelu_mpc =
        slot_rlwe_to_mpc_shares(context, secret_key, config, gelu_cts,
                                result.slot_rlwe_to_mpc);
    result.gelu = open_moai_gelu_shares(result.gelu_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

linear::HostMatrix open_moai_gelu_shares(
    const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "GELU p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

linear::HostMatrix reference_moai_gelu_polynomial(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.intermediate_size,
                          config.sequence_length, "GELU reference input");
    HostMatrix output(config.intermediate_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            output[row][col] = eval_moai_poly_scalar(input_transposed[row][col]);
        }
    }
    return output;
}

linear::HostMatrix reference_exact_gelu(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.intermediate_size,
                          config.sequence_length, "GELU exact reference input");
    HostMatrix output(config.intermediate_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            output[row][col] = exact_gelu_scalar(input_transposed[row][col]);
        }
    }
    return output;
}

}  // namespace transformer_ckks::nolinear
