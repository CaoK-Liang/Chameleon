#pragma once

#include "linear/linear_QKV.hpp"
#include "modular_arith.hpp"
#include "runtime/sci_bridge.hpp"
#include "runtime/two_party_runtime.hpp"
#include "seal_helpers.hpp"

#include <seal/seal.h>

#include <chrono>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace transformer_ckks::runtime {

struct CoeffRlweBridgeResult {
    std::vector<seal::Ciphertext> ciphertexts;
    linear::ConversionProfile profile;
};

namespace detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::uint64_t sample_modulus_element(std::uint64_t& state,
                                            std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

inline int f2r_output_bits_for_scale(double active_scale,
                                     std::uint64_t modulus,
                                     int share_integer_bits) {
    if (!(active_scale > 0.0)) {
        throw std::invalid_argument("field-to-ring saw a non-positive CKKS scale");
    }
    if (share_integer_bits < 1 || share_integer_bits > 22) {
        throw std::invalid_argument("field-to-ring share_integer_bits out of range");
    }
    // Keep the ring just wide enough for the scaled CKKS message plus a
    // conservative value headroom. Larger rings create huge local shares;
    // those shares cancel only after CKKS addition and can destroy precision
    // in later MPC->RLWE bridges.
    const int modulus_bits = modulus_bit_length(modulus);
    const int scale_bits = std::max(0, static_cast<int>(std::llround(std::log2(active_scale))));
    return std::max(1, std::min({63, modulus_bits, scale_bits + share_integer_bits + 1}));
}

inline void add_ntt_plain_to_ct0(seal::Ciphertext& ciphertext,
                                 const std::vector<std::uint64_t>& plain_ntt,
                                 const std::vector<std::uint64_t>& moduli,
                                 std::size_t ring_degree) {
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            ciphertext.data(0)[base + i] =
                ckks_matrix::add_mod(ciphertext.data(0)[base + i],
                                     plain_ntt[base + i], modulus);
        }
    }
}

}  // namespace detail

inline CoeffRlweBridgeResult mpc_to_coeff_rlwe_bridge(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const linear::MpcMatrixShares& shares,
    std::size_t rows_per_ct,
    long double scale) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (ckks_matrix::row_count(shares.p1) != rows ||
        ckks_matrix::col_count(shares.p1) != cols) {
        throw std::invalid_argument("MPC->coeff-RLWE share shape mismatch");
    }
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("MPC->coeff-RLWE input cannot be empty");
    }

    const auto start = detail::Clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for MPC->coeff-RLWE");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ct == 0 || rows_per_ct * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for MPC->coeff-RLWE");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("MPC->coeff-RLWE saw empty modulus chain");
    }

    seal::Encryptor encryptor(context, public_key);
    const std::size_t strip_count = (rows + rows_per_ct - 1) / rows_per_ct;
    CoeffRlweBridgeResult result;
    result.ciphertexts.reserve(strip_count);
    TwoPartyRuntime* runtime = active_runtime();

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t r = 0; r < rows_per_ct; ++r) {
                const std::size_t row = strip * rows_per_ct + r;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + r;
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p0[row][col], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p1[row][col], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(
            context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(
            context, parms_id, p1_plain_ntt.data());

        const auto online_start = detail::Clock::now();
        if (runtime && !runtime->is_alice()) {
            seal::Ciphertext encrypted =
                runtime->recv_seal_object<seal::Ciphertext>(context);
            if (!encrypted.is_ntt_form()) {
                throw std::runtime_error("P1 received non-NTT MPC->coeff-RLWE ciphertext");
            }
            detail::add_ntt_plain_to_ct0(encrypted, p1_plain_ntt, moduli, ring_degree);
            result.ciphertexts.push_back(std::move(encrypted));
        } else {
            seal::Ciphertext encrypted;
            encryptor.encrypt_zero(parms_id, encrypted);
            encrypted.scale() = static_cast<double>(scale);
            detail::add_ntt_plain_to_ct0(encrypted, p0_plain_ntt, moduli, ring_degree);
            result.profile.online_comm_bytes += static_cast<std::uint64_t>(
                encrypted.save_size(seal::compr_mode_type::none));
            if (runtime && runtime->is_alice()) {
                runtime->send_seal_object(encrypted);
                result.profile.online_ms += detail::elapsed_ms(online_start);
                continue;
            }
            detail::add_ntt_plain_to_ct0(encrypted, p1_plain_ntt, moduli, ring_degree);
            result.ciphertexts.push_back(std::move(encrypted));
        }
        result.profile.online_ms += detail::elapsed_ms(online_start);
    }

    result.profile.total_ms = detail::elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
}

inline linear::MpcMatrixShares coeff_rlwe_to_mpc_bridge(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile,
    int share_integer_bits = 20) {
    TwoPartyRuntime* runtime = active_runtime();
    if (!runtime) {
        throw std::invalid_argument(
            "coeff_rlwe_to_mpc_bridge standalone path should use the local implementation");
    }

    const auto start = detail::Clock::now();
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (!runtime->is_alice() && ciphertexts.size() != expected_count) {
        throw std::invalid_argument("P1 CKKScoeff->MPC ciphertext count mismatch");
    }

    struct PendingFieldToRing {
        double active_scale = 0.0;
        std::uint64_t modulus = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<std::pair<std::size_t, std::size_t>> indices;
    };
    struct BatchedFieldToRingEntry {
        double active_scale = 0.0;
        std::size_t row = 0;
        std::size_t col = 0;
    };
    struct BatchedFieldToRingGroup {
        std::uint64_t modulus = 0;
        int bit_out = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<BatchedFieldToRingEntry> entries;
    };

    std::vector<PendingFieldToRing> pending(expected_count);

    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        if (runtime->is_alice()) {
            seal::Ciphertext masked =
                runtime->recv_seal_object<seal::Ciphertext>(context);
            const auto parms_id = masked.parms_id();
            const auto data = context.get_context_data(parms_id);
            if (!data) {
                throw std::invalid_argument("invalid masked parms_id in CKKScoeff->MPC");
            }
            const std::size_t ring_degree = data->parms().poly_modulus_degree();
            const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
            if (moduli.empty()) {
                throw std::invalid_argument("CKKScoeff->MPC saw empty modulus chain");
            }
            const std::uint64_t modulus = moduli.front();
            const double active_scale = masked.scale();
            if (rows_per_ct * cols > ring_degree) {
                throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
            }
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = active_scale;
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);

            seal::Decryptor decryptor(context, secret_key);
            seal::Plaintext plain;
            decryptor.decrypt(masked, plain);
            std::vector<std::uint64_t> coeffs(
                plain.data(), plain.data() + plain.coeff_count());
            ckks_matrix::transform_poly_from_ntt_inplace(context, parms_id, coeffs.data());
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(coeffs[coeff_index] % modulus);
                }
            }
        } else {
            const seal::Ciphertext& ct = ciphertexts[strip];
            if (!ct.is_ntt_form()) {
                throw std::invalid_argument("P1 CKKScoeff->MPC expects NTT ciphertexts");
            }
            const auto parms_id = ct.parms_id();
            const auto data = context.get_context_data(parms_id);
            if (!data) {
                throw std::invalid_argument("invalid parms_id in P1 CKKScoeff->MPC");
            }
            const std::size_t ring_degree = data->parms().poly_modulus_degree();
            const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
            std::vector<std::uint64_t> mask_coeffs;
            mask_coeffs.assign(moduli.size() * ring_degree, 0);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    mask_coeffs[base + i] =
                        detail::sample_modulus_element(seed, modulus);
                }
            }
            std::vector<std::uint64_t> mask_ntt = mask_coeffs;
            ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, mask_ntt.data());
            seal::Ciphertext masked = ct;
            detail::add_ntt_plain_to_ct0(masked, mask_ntt, moduli, ring_degree);
            profile.online_comm_bytes += static_cast<std::uint64_t>(
                masked.save_size(seal::compr_mode_type::none));
            runtime->send_seal_object(masked);

            const std::uint64_t modulus = moduli.front();
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = ct.scale();
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                    const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(p1_q);
                }
            }
        }
    }

    std::vector<BatchedFieldToRingGroup> f2r_groups;
    for (const PendingFieldToRing& strip_pending : pending) {
        if (strip_pending.q_share.empty()) {
            continue;
        }
        const int bit_out = detail::f2r_output_bits_for_scale(
            strip_pending.active_scale, strip_pending.modulus,
            share_integer_bits);
        BatchedFieldToRingGroup* group = nullptr;
        for (auto& candidate : f2r_groups) {
            if (candidate.modulus == strip_pending.modulus &&
                candidate.bit_out == bit_out) {
                group = &candidate;
                break;
            }
        }
        if (!group) {
            f2r_groups.push_back({strip_pending.modulus, bit_out, {}, {}});
            group = &f2r_groups.back();
        }
        if (strip_pending.q_share.size() != strip_pending.indices.size()) {
            throw std::runtime_error("CKKScoeff->MPC has mismatched pending F2R metadata");
        }
        group->q_share.reserve(group->q_share.size() + strip_pending.q_share.size());
        group->entries.reserve(group->entries.size() + strip_pending.indices.size());
        for (std::size_t i = 0; i < strip_pending.q_share.size(); ++i) {
            const auto [row, col] = strip_pending.indices[i];
            group->q_share.push_back(strip_pending.q_share[i]);
            group->entries.push_back({strip_pending.active_scale, row, col});
        }
    }

    for (const BatchedFieldToRingGroup& group : f2r_groups) {
        const FieldToRingResult ring = field_to_ring_local_share(
            group.q_share, group.modulus, group.bit_out);
        if (ring.ring_share.size() != group.entries.size()) {
            throw std::runtime_error("SCI field-to-ring returned an invalid share count");
        }
        profile.online_comm_bytes += ring.comm_bytes;
        profile.online_ms += ring.wall_ms;
        for (std::size_t i = 0; i < group.entries.size(); ++i) {
            const BatchedFieldToRingEntry& entry = group.entries[i];
            const double value =
                static_cast<double>(ring.ring_share[i]) /
                entry.active_scale;
            if (runtime->is_alice()) {
                shares.p0[entry.row][entry.col] = value;
            } else {
                shares.p1[entry.row][entry.col] = value;
            }
        }
    }
    profile.total_ms = detail::elapsed_ms(start);
    profile.online_ms = profile.total_ms;
    profile.total_comm_bytes = profile.offline_comm_bytes + profile.online_comm_bytes;
    return shares;
}

}  // namespace transformer_ckks::runtime
