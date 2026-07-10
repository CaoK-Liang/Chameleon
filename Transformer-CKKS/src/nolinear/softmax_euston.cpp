#include "nolinear/softmax_euston.hpp"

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
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

constexpr std::array<double, 8> kCipherExp5EustonCoeffs{
    0.9999176045120705,
    0.9987416303869157,
    0.4953285812872865,
    0.159281595830637,
    0.03551592614263832,
    0.00533666218566905,
    0.00048218432821377466,
    1.9546405829954175e-05};

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double ckks_scale(const EustonSoftmaxConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

std::size_t values_per_softmax(const EustonSoftmaxConfig& config) {
    return config.num_heads * config.sequence_length * config.sequence_length;
}

std::size_t softmax_groups(const EustonSoftmaxConfig& config) {
    return config.num_heads * config.sequence_length;
}

std::size_t groups_per_ciphertext(const EustonSoftmaxConfig& config) {
    return config.poly_modulus_degree / (2 * config.sequence_length);
}

std::vector<int> rotation_steps(const EustonSoftmaxConfig& config) {
    const std::size_t stride = groups_per_ciphertext(config);
    std::vector<int> steps;
    for (std::size_t block = 1; block < config.sequence_length; block <<= 1) {
        steps.push_back(static_cast<int>(block * stride));
    }
    return steps;
}

void validate_config(const EustonSoftmaxConfig& config) {
    if (config.sequence_length != 64 && config.sequence_length != 128) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently supports sequence length 64 or 128");
    }
    if (config.num_heads != 12 && config.num_heads != 16) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently targets 12 or 16 heads");
    }
    if (config.poly_modulus_degree != 16384) {
        throw std::invalid_argument("32-full-ciphertext Euston softmax requires CKKS N=16384");
    }
    if (config.poly_modulus_degree / 2 !=
        config.sequence_length * groups_per_ciphertext(config)) {
        throw std::invalid_argument("slot count must be exactly sequence_length * groups_per_ciphertext");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("softmax thread counts must be positive");
    }
    if (config.inverse_bound <= 0.0 || config.inverse_iters < 0 ||
        config.exp_range_reduction_power < 0 ||
        config.exp_range_reduction_power > 8) {
        throw std::invalid_argument("invalid Euston softmax approximation parameter");
    }
}

void validate_scores(const std::vector<HostMatrix>& scores,
                     const EustonSoftmaxConfig& config) {
    if (scores.size() != config.num_heads) {
        throw std::invalid_argument("softmax score head count mismatch");
    }
    for (const auto& head : scores) {
        if (head.size() != config.sequence_length ||
            (!head.empty() && head.front().size() != config.sequence_length)) {
            throw std::invalid_argument("softmax score shape mismatch");
        }
    }
}

void validate_score_shares(const linear::MpcScoreShares& shares,
                           const EustonSoftmaxConfig& config) {
    validate_scores(shares.p0, config);
    validate_scores(shares.p1, config);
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
        throw std::invalid_argument("Euston softmax CKKS chain has no work level");
    }
    return first->parms_id();
}

std::vector<std::vector<double>> pack_column_slots(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config,
    double public_exp_shift) {
    const std::size_t seq = config.sequence_length;
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t cts = softmax_groups(config) / groups_per_ct;
    std::vector<std::vector<double>> packed(cts, std::vector<double>(slots, 0.0));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const double value = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const std::size_t slot = key * groups_per_ct + group_offset;
                packed[ct_index][slot] =
                    config.attention_score_scale * value - public_exp_shift;
            }
        }
    }
    return packed;
}

std::vector<HostMatrix> unpack_column_slots(
    const std::vector<std::vector<std::complex<double>>>& decoded,
    const EustonSoftmaxConfig& config) {
    const std::size_t seq = config.sequence_length;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const std::size_t slot = key * groups_per_ct + group_offset;
                if (config.transposed_scores) {
                    out[head][key][query] = decoded[ct_index][slot].real();
                } else {
                    out[head][query][key] = decoded[ct_index][slot].real();
                }
            }
        }
    }
    return out;
}

std::vector<HostMatrix> unpack_column_real_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonSoftmaxConfig& config) {
    const std::size_t seq = config.sequence_length;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const std::size_t slot = key * groups_per_ct + group_offset;
                if (config.transposed_scores) {
                    out[head][key][query] = decoded[ct_index][slot];
                } else {
                    out[head][query][key] = decoded[ct_index][slot];
                }
            }
        }
    }
    return out;
}

std::vector<HostMatrix> open_mpc_scores(
    const linear::MpcScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("MPC score share head count mismatch");
    }
    std::vector<HostMatrix> out = shares.p0;
    for (std::size_t head = 0; head < out.size(); ++head) {
        if (shares.p0[head].size() != shares.p1[head].size()) {
            throw std::invalid_argument("MPC score share row count mismatch");
        }
        for (std::size_t row = 0; row < out[head].size(); ++row) {
            if (shares.p0[head][row].size() != shares.p1[head][row].size()) {
                throw std::invalid_argument("MPC score share column count mismatch");
            }
            for (std::size_t col = 0; col < out[head][row].size(); ++col) {
                out[head][row][col] =
                    shares.p0[head][row][col] + shares.p1[head][row][col];
            }
        }
    }
    return out;
}

bool softmax_debug_enabled() {
    return std::getenv("TRANSFORMER_CKKS_SOFTMAX_DEBUG") != nullptr;
}

void debug_ciphertext_sample(const char* label,
                             const seal::SEALContext& context,
                             const seal::SecretKey& secret_key,
                             const std::vector<seal::Ciphertext>& ciphertexts) {
    if (!softmax_debug_enabled() || ciphertexts.empty()) {
        return;
    }
    const auto context_data =
        context.get_context_data(ciphertexts.front().parms_id());
    seal::CKKSEncoder encoder(context);
    seal::Decryptor decryptor(context, secret_key);
    seal::Plaintext plain;
    decryptor.decrypt(ciphertexts.front(), plain);
    std::vector<std::complex<double>> decoded;
    encoder.decode(plain, decoded);
    std::size_t finite_count = 0;
    std::size_t nan_count = 0;
    double min_abs = std::numeric_limits<double>::infinity();
    double max_abs = 0.0;
    for (const auto& value : decoded) {
        const double abs_value = std::abs(value);
        if (std::isfinite(abs_value)) {
            ++finite_count;
            min_abs = std::min(min_abs, abs_value);
            max_abs = std::max(max_abs, abs_value);
        } else {
            ++nan_count;
        }
    }
    std::cerr << "[softmax-debug] " << label
              << " chain="
              << (context_data ? context_data->chain_index() : -1)
              << " log2_scale=" << std::log2(ciphertexts.front().scale())
              << " finite=" << finite_count
              << " nan=" << nan_count
              << " min_abs=" << min_abs
              << " max_abs=" << max_abs
              << " first=" << (decoded.empty() ? 0.0 : decoded.front().real())
              << '\n';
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

double cipher_exp_5_euston_plain(double x,
                                 const EustonSoftmaxConfig& config) {
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    const double u = 0.5 * (x / reduction);
    double power = 1.0;
    double poly = kCipherExp5EustonCoeffs[0];
    for (std::size_t i = 1; i < kCipherExp5EustonCoeffs.size(); ++i) {
        power *= u;
        poly += kCipherExp5EustonCoeffs[i] * power;
    }
    double value = poly * poly;
    for (int i = 0; i < config.exp_range_reduction_power; ++i) {
        value *= value;
    }
    return value;
}

double inverse_euston_plain(double sum,
                            const EustonSoftmaxConfig& config) {
    const double z = sum / config.inverse_bound;
    double y = 1.0 - z;
    double res = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        res *= 1.0 + y;
    }
    return res / config.inverse_bound;
}

std::vector<seal::Ciphertext> half_pack_encrypt_slots(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::GaloisKeys& galois_keys,
    const EustonSoftmaxConfig& config,
    const std::vector<std::vector<double>>& packed_slots,
    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    seal::CKKSEncoder encoder(context);
    seal::Encryptor encryptor(context, public_key);
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    const std::size_t slots = encoder.slot_count();
    const double scale = ckks_scale(config);
    const seal::parms_id_type parms_id = work_parms_id(context);
    const std::vector<double> imag_signs =
        make_x_n_over_2_imag_signs(config.poly_modulus_degree);

    std::vector<seal::Ciphertext> ciphertexts(packed_slots.size());
    std::vector<std::complex<double>> packed_pair(slots, {0.0, 0.0});
    const std::size_t transfer_cts = (packed_slots.size() + 1) / 2;
    for (std::size_t transfer = 0; transfer < transfer_cts; ++transfer) {
        const std::size_t real_idx = transfer * 2;
        const std::size_t imag_idx = real_idx + 1;
        const bool has_imag = imag_idx < packed_slots.size();
        std::fill(packed_pair.begin(), packed_pair.end(),
                  std::complex<double>{0.0, 0.0});
        for (std::size_t i = 0; i < slots; ++i) {
            const double real_factor = has_imag ? 0.5 : 1.0;
            packed_pair[i].real(real_factor * packed_slots[real_idx][i]);
            if (has_imag) {
                packed_pair[i].imag(0.5 * imag_signs[i] *
                                    packed_slots[imag_idx][i]);
            }
        }

        seal::Plaintext plain;
        encoder.encode(packed_pair, parms_id, scale, plain);
        seal::Ciphertext encrypted;
        encryptor.encrypt(plain, encrypted);
        stage.online_comm_bytes += static_cast<std::uint64_t>(
            encrypted.save_size(seal::compr_mode_type::none));

        if (!has_imag) {
            encrypted.scale() = scale;
            ciphertexts[real_idx] = std::move(encrypted);
            continue;
        }

        seal::Ciphertext conj;
        evaluator.complex_conjugate(encrypted, galois_keys, conj);
        seal::Ciphertext real_ct;
        evaluator.add(encrypted, conj, real_ct);
        real_ct.scale() = scale;
        ciphertexts[real_idx] = std::move(real_ct);

        seal::Ciphertext imag_ct;
        evaluator.sub(conj, encrypted, imag_ct);
        multiply_by_imaginary_unit_inplace(imag_ct, context);
        imag_ct.scale() = scale;
        ciphertexts[imag_idx] = std::move(imag_ct);
    }
    stage.online_ms = elapsed_ms(start);
    return ciphertexts;
}

std::vector<seal::Ciphertext> mpc_to_half_packed_slot_rlwe(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::GaloisKeys& galois_keys,
    const EustonSoftmaxConfig& config,
    const linear::MpcScoreShares& shares,
    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    const std::vector<std::vector<double>> p0_slots =
        pack_column_slots(shares.p0, config, config.public_exp_shift);
    const std::vector<std::vector<double>> p1_slots =
        pack_column_slots(shares.p1, config, 0.0);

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

void encode_constant(seal::CKKSEncoder& encoder,
                     double value,
                     const seal::Ciphertext& like,
                     double scale,
                     seal::Plaintext& plain) {
    encoder.encode(value, like.parms_id(), scale, plain);
}

void multiply_const_rescale(const seal::Ciphertext& src,
                            double constant,
                            const seal::SEALContext& context,
                            seal::CKKSEncoder& encoder,
                            seal::Evaluator& evaluator,
                            double target_scale,
                            seal::Ciphertext& dst) {
    seal::Plaintext plain;
    encode_constant(encoder, constant, src, target_scale, plain);
    evaluator.multiply_plain(src, plain, dst);
    evaluator.rescale_to_next_inplace(dst);
    dst.scale() = target_scale;
}

void multiply_const_rescale_natural(const seal::Ciphertext& src,
                                    double constant,
                                    seal::CKKSEncoder& encoder,
                                    seal::Evaluator& evaluator,
                                    seal::Ciphertext& dst) {
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
    (void)encoder;
    evaluator.multiply_const(src, constant, dst);
#else
    seal::Plaintext plain;
    encoder.encode(constant, src.parms_id(), src.scale(), plain);
    evaluator.multiply_plain(src, plain, dst);
#endif
    evaluator.rescale_to_next_inplace(dst);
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

void multiply_rescale_natural_inplace(seal::Ciphertext& lhs,
                                      seal::Ciphertext& rhs,
                                      seal::Evaluator& evaluator,
                                      const seal::RelinKeys& relin_keys) {
    evaluator.mod_switch_to_inplace(lhs, rhs.parms_id());
    evaluator.multiply_inplace(lhs, rhs);
    evaluator.relinearize_inplace(lhs, relin_keys);
    evaluator.rescale_to_next_inplace(lhs);
}

seal::Ciphertext cipher_exp_5_euston(const seal::SEALContext& context,
                                     const seal::RelinKeys& relin_keys,
                                     seal::CKKSEncoder& encoder,
                                     const EustonSoftmaxConfig& config,
                                     seal::Ciphertext x,
                                     double target_scale) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Ciphertext x_eval;
    x_eval = x;
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    x_eval.scale() *= 2.0 * reduction;
    constexpr int degree = 8;
    const auto& coeffs = kCipherExp5EustonCoeffs;

    std::vector<seal::Ciphertext> xs(degree);
    xs[1] = x_eval;
    xs[2] = x_eval;
    if (config.use_euston_scale_metadata_tricks) {
        square_rescale_natural_inplace(xs[2], evaluator, relin_keys);
    } else {
        square_rescale_inplace(xs[2], evaluator, relin_keys, target_scale);
    }
    xs[4] = xs[2];
    if (config.use_euston_scale_metadata_tricks) {
        square_rescale_natural_inplace(xs[4], evaluator, relin_keys);
    } else {
        square_rescale_inplace(xs[4], evaluator, relin_keys, target_scale);
    }

    for (int i : {1, 3, 5, 7}) {
        if (config.use_euston_scale_metadata_tricks) {
            multiply_const_rescale_natural(
                x_eval, coeffs[static_cast<std::size_t>(i)],
                encoder, evaluator, xs[static_cast<std::size_t>(i)]);
        } else {
            multiply_const_rescale(
                x_eval, coeffs[static_cast<std::size_t>(i)],
                context, encoder, evaluator,
                target_scale, xs[static_cast<std::size_t>(i)]);
        }
    }

    for (int i : {3, 7}) {
        seal::Ciphertext x2 = xs[2];
        if (config.use_euston_scale_metadata_tricks) {
            multiply_rescale_natural_inplace(
                xs[static_cast<std::size_t>(i)], x2,
                evaluator, relin_keys);
        } else {
            multiply_rescale_inplace(xs[static_cast<std::size_t>(i)], x2,
                                     evaluator, relin_keys, target_scale);
        }
    }

    if (config.use_euston_scale_metadata_tricks) {
        multiply_const_rescale_natural(xs[2], coeffs[6], encoder, evaluator,
                                       xs[6]);
    } else {
        multiply_const_rescale(xs[2], coeffs[6], context, encoder, evaluator,
                               target_scale, xs[6]);
    }

    for (int i : {5, 6, 7}) {
        seal::Ciphertext x4 = xs[4];
        if (config.use_euston_scale_metadata_tricks) {
            multiply_rescale_natural_inplace(
                xs[static_cast<std::size_t>(i)], x4,
                evaluator, relin_keys);
        } else {
            multiply_rescale_inplace(xs[static_cast<std::size_t>(i)], x4,
                                     evaluator, relin_keys, target_scale);
        }
    }

    if (config.use_euston_scale_metadata_tricks) {
        multiply_const_rescale_natural(xs[2], coeffs[2], encoder, evaluator,
                                       xs[2]);
        multiply_const_rescale_natural(xs[4], coeffs[4], encoder, evaluator,
                                       xs[4]);
    } else {
        multiply_const_rescale(xs[2], coeffs[2], context, encoder, evaluator,
                               target_scale, xs[2]);
        multiply_const_rescale(xs[4], coeffs[4], context, encoder, evaluator,
                               target_scale, xs[4]);
    }

    const auto parms_id = xs[7].parms_id();
    const double sum_scale = config.use_euston_scale_metadata_tricks
                                 ? xs[7].scale()
                                 : target_scale;
    seal::Ciphertext res = xs[1];
    evaluator.mod_switch_to_inplace(res, parms_id);
    res.scale() = sum_scale;
    for (int i = 2; i < degree; ++i) {
        evaluator.mod_switch_to_inplace(xs[static_cast<std::size_t>(i)], parms_id);
        xs[static_cast<std::size_t>(i)].scale() = sum_scale;
        evaluator.add_inplace(res, xs[static_cast<std::size_t>(i)]);
    }
    seal::Plaintext a0;
    encoder.encode(coeffs[0], parms_id, res.scale(), a0);
    evaluator.add_plain_inplace(res, a0);

    if (config.use_euston_scale_metadata_tricks) {
        square_rescale_natural_inplace(res, evaluator, relin_keys);
    } else {
        square_rescale_inplace(res, evaluator, relin_keys, target_scale);
    }
    for (int i = 0; i < config.exp_range_reduction_power; ++i) {
        if (config.use_euston_scale_metadata_tricks) {
            square_rescale_natural_inplace(res, evaluator, relin_keys);
        } else {
            square_rescale_inplace(res, evaluator, relin_keys, target_scale);
        }
    }
    return res;
}

seal::Ciphertext inverse_euston(const seal::SEALContext& context,
                                const seal::RelinKeys& relin_keys,
                                seal::CKKSEncoder& encoder,
                                const EustonSoftmaxConfig& config,
                                seal::Ciphertext x,
                                double target_scale) {
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    seal::Ciphertext z;
    z = x;
    z.scale() *= config.inverse_bound;
    seal::Plaintext one;
    encoder.encode(1.0, z.parms_id(), z.scale(), one);
    seal::Ciphertext y;
    evaluator.sub_plain(z, one, y);
    evaluator.negate_inplace(y);

    seal::Ciphertext tmp;
    evaluator.add_plain(y, one, tmp);
    seal::Ciphertext res = tmp;

    for (int i = 0; i < config.inverse_iters; ++i) {
        evaluator.square_inplace(y);
        evaluator.relinearize_inplace(y, relin_keys);
        evaluator.rescale_to_next_inplace(y);
        if (!config.use_euston_scale_metadata_tricks) {
            y.scale() = target_scale;
        }
        encoder.encode(1.0, y.parms_id(), y.scale(), one);
        evaluator.add_plain(y, one, tmp);
        evaluator.mod_switch_to_inplace(res, tmp.parms_id());
        if (!config.use_euston_scale_metadata_tricks) {
            res.scale() = tmp.scale();
        }
        evaluator.multiply_inplace(res, tmp);
        evaluator.relinearize_inplace(res, relin_keys);
        evaluator.rescale_to_next_inplace(res);
        if (!config.use_euston_scale_metadata_tricks) {
            res.scale() = target_scale;
        }
    }
    res.scale() *= config.inverse_bound;
    return res;
}

void eval_exp_inplace(const seal::SEALContext& context,
                      const seal::RelinKeys& relin_keys,
                      const EustonSoftmaxConfig& config,
                      std::vector<seal::Ciphertext>& ciphertexts,
                      EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    const double scale = ckks_scale(config);
    if (config.he_threads == 1) {
        seal::CKKSEncoder encoder(context);
        for (auto& ct : ciphertexts) {
            ct = cipher_exp_5_euston(context, relin_keys, encoder, config,
                                     ct, scale);
        }
        stage.online_ms = elapsed_ms(start);
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0;
             i < static_cast<std::int64_t>(ciphertexts.size());
             ++i) {
            ciphertexts[static_cast<std::size_t>(i)] =
                cipher_exp_5_euston(context, relin_keys, encoder, config,
                                    ciphertexts[static_cast<std::size_t>(i)],
                                    scale);
        }
    }
    stage.online_ms = elapsed_ms(start);
}

std::vector<seal::Ciphertext> row_sum_by_rotations(
    const seal::SEALContext& context,
    const seal::GaloisKeys& galois_keys,
    const EustonSoftmaxConfig& config,
    const std::vector<seal::Ciphertext>& exp_ciphertexts,
    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    const std::vector<int> steps = rotation_steps(config);
    std::vector<seal::Ciphertext> sums = exp_ciphertexts;
    if (config.he_threads == 1) {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        for (auto& sum : sums) {
            for (int step : steps) {
                seal::Ciphertext rotated;
                evaluator.rotate_vector(sum, step, galois_keys, rotated);
                evaluator.add_inplace(sum, rotated);
            }
        }
        stage.online_ms = elapsed_ms(start);
        return sums;
    }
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
    stage.online_ms = elapsed_ms(start);
    return sums;
}

std::vector<seal::Ciphertext> inverse_sums(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const EustonSoftmaxConfig& config,
    const std::vector<seal::Ciphertext>& sums,
    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    const double scale = ckks_scale(config);
    std::vector<seal::Ciphertext> inverses(sums.size());
    if (config.he_threads == 1) {
        seal::CKKSEncoder encoder(context);
        for (std::size_t i = 0; i < sums.size(); ++i) {
            inverses[i] = inverse_euston(context, relin_keys, encoder, config,
                                         sums[i], scale);
        }
        stage.online_ms = elapsed_ms(start);
        return inverses;
    }
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        seal::CKKSEncoder encoder(context);
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(sums.size()); ++i) {
            inverses[static_cast<std::size_t>(i)] =
                inverse_euston(context, relin_keys, encoder, config,
                               sums[static_cast<std::size_t>(i)], scale);
        }
    }
    stage.online_ms = elapsed_ms(start);
    return inverses;
}

void normalize_with_inverse_inplace(const seal::SEALContext& context,
                                    const seal::RelinKeys& relin_keys,
                                    const std::vector<seal::Ciphertext>& inverses,
                                    std::vector<seal::Ciphertext>& exp_ciphertexts,
                                    const EustonSoftmaxConfig& config,
                                    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    const double scale = ckks_scale(config);
    if (config.he_threads == 1) {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        for (std::size_t i = 0; i < exp_ciphertexts.size(); ++i) {
            auto& exp_ct = exp_ciphertexts[i];
            seal::Ciphertext inv_ct = inverses[i];
            evaluator.mod_switch_to_inplace(exp_ct, inv_ct.parms_id());
            if (!config.use_euston_scale_metadata_tricks) {
                exp_ct.scale() = scale;
                inv_ct.scale() = scale;
            }
            evaluator.multiply_inplace(exp_ct, inv_ct);
            evaluator.relinearize_inplace(exp_ct, relin_keys);
            evaluator.rescale_to_next_inplace(exp_ct);
            if (!config.use_euston_scale_metadata_tricks) {
                exp_ct.scale() = scale;
            }
        }
        stage.online_ms = elapsed_ms(start);
        return;
    }
#if defined(_OPENMP)
#pragma omp parallel num_threads(config.he_threads)
#endif
    {
        auto evaluator_handle = ckks_matrix::make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
#if defined(_OPENMP)
#pragma omp for schedule(dynamic)
#endif
        for (std::int64_t i = 0;
             i < static_cast<std::int64_t>(exp_ciphertexts.size());
             ++i) {
            auto& exp_ct = exp_ciphertexts[static_cast<std::size_t>(i)];
            seal::Ciphertext inv_ct = inverses[static_cast<std::size_t>(i)];
            evaluator.mod_switch_to_inplace(exp_ct, inv_ct.parms_id());
            if (!config.use_euston_scale_metadata_tricks) {
                exp_ct.scale() = scale;
                inv_ct.scale() = scale;
            }
            evaluator.multiply_inplace(exp_ct, inv_ct);
            evaluator.relinearize_inplace(exp_ct, relin_keys);
            evaluator.rescale_to_next_inplace(exp_ct);
            if (!config.use_euston_scale_metadata_tricks) {
                exp_ct.scale() = scale;
            }
        }
    }
    stage.online_ms = elapsed_ms(start);
}

std::vector<std::vector<std::complex<double>>> decrypt_slot_ciphertexts(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts) {
    seal::CKKSEncoder encoder(context);
    seal::Decryptor decryptor(context, secret_key);
    std::vector<std::vector<std::complex<double>>> decoded(ciphertexts.size());
    for (std::size_t i = 0; i < ciphertexts.size(); ++i) {
        seal::Plaintext plain;
        decryptor.decrypt(ciphertexts[i], plain);
        encoder.decode(plain, decoded[i]);
    }
    return decoded;
}

linear::MpcScoreShares slot_rlwe_to_mpc_shares(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const EustonSoftmaxConfig& config,
    const std::vector<seal::Ciphertext>& ciphertexts,
    EustonSoftmaxStage& stage) {
    const auto start = Clock::now();
    seal::CKKSEncoder encoder(context);
    auto evaluator_handle = ckks_matrix::make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    const std::size_t slots = encoder.slot_count();
    std::uint64_t seed = 0x455553544f4e4d50ULL;
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    const std::size_t ct_count =
        (runtime && runtime->is_alice())
            ? softmax_groups(config) / groups_per_ciphertext(config)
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

    linear::MpcScoreShares shares;
    shares.p0 = unpack_column_real_slots(p0_slots, config);
    shares.p1 = unpack_column_real_slots(p1_slots, config);
    stage.online_ms = elapsed_ms(start);
    return shares;
}

}  // namespace

EustonSoftmaxConfig bert_large_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    return config;
}

EustonSoftmaxConfig gpt2_64_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 64;
    config.num_heads = 12;
    return config;
}

EustonSoftmaxConfig bert_base_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 128;
    config.num_heads = 12;
    return config;
}

seal::SEALContext make_euston_softmax_context(
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(config.poly_modulus_degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(
        config.poly_modulus_degree, config.coeff_modulus_bits));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

void create_euston_softmax_keys(
    const seal::SEALContext&,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonSoftmaxConfig& config) {
    std::vector<int> steps = rotation_steps(config);
    steps.push_back(0);  // complex conjugation for half-packed transfer.
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    keygen.create_galois_keys(steps, galois_keys);
    keygen.create_relin_keys(relin_keys);
}

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const std::vector<HostMatrix>& shifted_scores) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const auto total_start = Clock::now();

    EustonSoftmaxResult result;
    const std::vector<std::vector<double>> packed =
        pack_column_slots(shifted_scores, config, config.public_exp_shift);
    result.slot_ciphertexts = packed.size();
    result.slot_transfer_ciphertexts = (packed.size() + 1) / 2;
    result.rotations_per_ciphertext = rotation_steps(config).size();
    result.total_rotations =
        result.slot_ciphertexts * result.rotations_per_ciphertext;

    std::vector<seal::Ciphertext> exp_ciphertexts =
        half_pack_encrypt_slots(context, public_key, galois_keys, config,
                                packed, result.mpc_to_slot_rlwe);

    eval_exp_inplace(context, relin_keys, config,
                     exp_ciphertexts, result.he_exp);
    debug_ciphertext_sample("after exp", context, secret_key, exp_ciphertexts);

    std::vector<seal::Ciphertext> sums =
        row_sum_by_rotations(context, galois_keys, config,
                             exp_ciphertexts, result.he_rotation_sum);
    debug_ciphertext_sample("after row sum", context, secret_key, sums);

    std::vector<seal::Ciphertext> inverses =
        inverse_sums(context, relin_keys, config,
                     sums, result.he_inverse);
    debug_ciphertext_sample("after inverse", context, secret_key, inverses);

    normalize_with_inverse_inplace(context, relin_keys, inverses,
                                   exp_ciphertexts, config,
                                   result.he_normalize);
    debug_ciphertext_sample("after normalize", context, secret_key,
                            exp_ciphertexts);

    result.probabilities_mpc =
        slot_rlwe_to_mpc_shares(context, secret_key, config,
                                exp_ciphertexts,
                                result.slot_rlwe_to_mpc);
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcScoreShares& shifted_score_shares) {
    validate_config(config);
    validate_score_shares(shifted_score_shares, config);
    const auto total_start = Clock::now();

    EustonSoftmaxResult result;
    result.slot_ciphertexts = softmax_groups(config) / groups_per_ciphertext(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
    result.rotations_per_ciphertext = rotation_steps(config).size();
    result.total_rotations =
        result.slot_ciphertexts * result.rotations_per_ciphertext;

    std::vector<seal::Ciphertext> exp_ciphertexts =
        mpc_to_half_packed_slot_rlwe(context, public_key, galois_keys, config,
                                     shifted_score_shares,
                                     result.mpc_to_slot_rlwe);

    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        result.probabilities_mpc =
            slot_rlwe_to_mpc_shares(context, secret_key, config,
                                    exp_ciphertexts,
                                    result.slot_rlwe_to_mpc);
        result.probabilities = open_mpc_scores(result.probabilities_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    eval_exp_inplace(context, relin_keys, config,
                     exp_ciphertexts, result.he_exp);
    debug_ciphertext_sample("after exp", context, secret_key, exp_ciphertexts);

    std::vector<seal::Ciphertext> sums =
        row_sum_by_rotations(context, galois_keys, config,
                             exp_ciphertexts, result.he_rotation_sum);
    debug_ciphertext_sample("after row sum", context, secret_key, sums);

    std::vector<seal::Ciphertext> inverses =
        inverse_sums(context, relin_keys, config,
                     sums, result.he_inverse);
    debug_ciphertext_sample("after inverse", context, secret_key, inverses);

    normalize_with_inverse_inplace(context, relin_keys, inverses,
                                   exp_ciphertexts, config,
                                   result.he_normalize);
    debug_ciphertext_sample("after normalize", context, secret_key,
                            exp_ciphertexts);

    result.probabilities_mpc =
        slot_rlwe_to_mpc_shares(context, secret_key, config,
                                exp_ciphertexts,
                                result.slot_rlwe_to_mpc);
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

std::vector<HostMatrix> reference_euston_softmax(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            double denom = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                denom += std::exp(
                    config.attention_score_scale * x -
                    config.public_exp_shift);
            }
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const double p = std::exp(
                    config.attention_score_scale * x -
                    config.public_exp_shift) / denom;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

std::vector<HostMatrix> reference_euston_softmax_approx(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            std::vector<double> exp_values(seq, 0.0);
            double sum = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double score = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const double x =
                    config.attention_score_scale * score -
                    config.public_exp_shift;
                const double exp_approx =
                    cipher_exp_5_euston_plain(x, config);
                exp_values[key] = exp_approx;
                sum += exp_approx;
            }

            const double inverse = inverse_euston_plain(sum, config);
            for (std::size_t key = 0; key < seq; ++key) {
                const double p = exp_values[key] * inverse;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

}  // namespace transformer_ckks::nolinear
