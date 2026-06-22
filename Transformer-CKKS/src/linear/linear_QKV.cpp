#include "linear/linear_QKV.hpp"

#include "modular_arith.hpp"
#include "options.hpp"
#include "runtime/coefficient_bridge.hpp"
#include "runtime/two_party_runtime.hpp"
#include "seal_helpers.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace transformer_ckks::linear {
namespace {

using Clock = std::chrono::steady_clock;
namespace two_party = transformer_ckks::runtime;

constexpr std::size_t kBertLargeHiddenSize = 1024;
constexpr std::size_t kBertBaseHiddenSize = 768;
constexpr std::size_t kCoeffPolyModulusDegree = 8192;
constexpr int kCoeffScaleBits = 40;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

long long elapsed_micros(const Clock::time_point& start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

long double ckks_scale(const LinearQkvConfig& config) {
    return std::ldexp(1.0L, config.scale_bits);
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

void validate_mpc_shares(const MpcMatrixShares& shares,
                         std::size_t rows,
                         std::size_t cols,
                         const char* label) {
    validate_matrix_shape(shares.p0, rows, cols, (std::string(label) + ".p0").c_str());
    validate_matrix_shape(shares.p1, rows, cols, (std::string(label) + ".p1").c_str());
}

bool is_supported_hidden_size(std::size_t hidden_size) {
    return hidden_size == kBertLargeHiddenSize ||
           hidden_size == kBertBaseHiddenSize;
}

bool is_supported_sequence_length(std::size_t sequence_length) {
    return sequence_length == 64 ||
           sequence_length == 128 ||
           sequence_length == 256;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::uint64_t sample_modulus_element(std::uint64_t& state, std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

struct RingShareVectors {
    std::vector<std::int64_t> p0;
    std::vector<std::int64_t> p1;
    std::uint64_t comm_bytes = 0;
};

RingShareVectors field_to_ring_shares_local(const std::vector<std::uint64_t>& p0_q,
                                            const std::vector<std::uint64_t>& p1_q,
                                            std::uint64_t modulus) {
    if (p0_q.size() != p1_q.size()) {
        throw std::invalid_argument("field-to-ring share size mismatch");
    }
    RingShareVectors result;
    result.p0.resize(p0_q.size());
    result.p1.resize(p1_q.size());
    for (std::size_t i = 0; i < p0_q.size(); ++i) {
        const std::uint64_t combined = ckks_matrix::add_mod(p0_q[i], p1_q[i], modulus);
        const std::int64_t centered_combined = ckks_matrix::centered_from_mod(combined, modulus);
        result.p1[i] = ckks_matrix::centered_from_mod(p1_q[i], modulus);
        result.p0[i] = centered_combined - result.p1[i];
    }
    return result;
}

struct MpcToCoeffRlweResult {
    std::vector<seal::Ciphertext> ciphertexts;
    ConversionProfile profile;
};

seal::Ciphertext make_p0_ciphertext_for_mpc_to_rlwe(
    const seal::SEALContext& context,
    seal::Encryptor& encryptor,
    seal::parms_id_type parms_id,
    const std::vector<std::uint64_t>& p0_plain_ntt,
    const std::vector<std::uint64_t>& p1_plain_ntt,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree,
    double scale,
    ConversionProfile& profile) {
    if (p0_plain_ntt.size() != p1_plain_ntt.size() ||
        p0_plain_ntt.size() != moduli.size() * ring_degree) {
        throw std::invalid_argument("direct MPC->RLWE input size mismatch");
    }

    const auto online_start = Clock::now();
    seal::Ciphertext encrypted;
    encryptor.encrypt_zero(parms_id, encrypted);
    encrypted.scale() = scale;
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            encrypted.data(0)[base + i] =
                ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                     p0_plain_ntt[base + i], modulus);
        }
    }

    if (auto* runtime = two_party::active_runtime()) {
        profile.online_comm_bytes += static_cast<std::uint64_t>(
            encrypted.save_size(seal::compr_mode_type::none));
        if (runtime->is_alice()) {
            runtime->send_seal_object(encrypted);
            profile.online_ms += elapsed_ms(online_start);
            return seal::Ciphertext();
        }
        encrypted = runtime->recv_seal_object<seal::Ciphertext>(context);
        if (!encrypted.is_ntt_form()) {
            throw std::runtime_error("MPC->coeff-RLWE bridge received non-NTT ciphertext");
        }
        encrypted.scale() = scale;
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                         p1_plain_ntt[base + i], modulus);
            }
        }
        profile.online_ms += elapsed_ms(online_start);
        return encrypted;
    }

    // Standalone simulation: P0 sends Enc([[tmp]]_0^q), then P1 locally adds
    // [[tmp]]_1^q inside the same process.
    profile.online_comm_bytes += static_cast<std::uint64_t>(
        encrypted.save_size(seal::compr_mode_type::none));

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            encrypted.data(0)[base + i] =
                ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                     p1_plain_ntt[base + i], modulus);
        }
    }
    profile.online_ms += elapsed_ms(online_start);
    return encrypted;
}

MpcToCoeffRlweResult mpc_to_coeff_rlwe(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const MpcMatrixShares& shares,
    std::size_t rows_per_ct,
    long double scale) {
    if (two_party::active_runtime()) {
        auto bridged = two_party::mpc_to_coeff_rlwe_bridge(
            context, public_key, shares, rows_per_ct, scale);
        return {std::move(bridged.ciphertexts), bridged.profile};
    }
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_mpc_shares(shares, rows, cols, "MPC->coeff-RLWE input");
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("MPC->RLWE input cannot be empty");
    }

    const auto start = Clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for MPC->RLWE conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ct == 0 || rows_per_ct * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for MPC->RLWE");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("MPC->RLWE conversion saw empty modulus chain");
    }

    seal::Encryptor encryptor(context, public_key);
    const std::size_t strip_count = (rows + rows_per_ct - 1) / rows_per_ct;
    MpcToCoeffRlweResult result;
    result.ciphertexts.reserve(strip_count);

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
                        ckks_matrix::encode_scaled_to_mod(shares.p0[row][col], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(shares.p1[row][col], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());

        seal::Ciphertext encrypted = make_p0_ciphertext_for_mpc_to_rlwe(
            context, encryptor, parms_id, p0_plain_ntt, p1_plain_ntt, moduli,
            ring_degree, static_cast<double>(scale), result.profile);
        if (!(two_party::active_runtime() &&
              two_party::active_runtime()->is_alice())) {
            result.ciphertexts.push_back(std::move(encrypted));
        }
    }

    result.profile.total_ms = elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
}

MpcMatrixShares coeff_rlwe_to_mpc_two_party(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    ConversionProfile& profile,
    two_party::TwoPartyRuntime& runtime) {
    const auto start = Clock::now();
    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (!runtime.is_alice() && ciphertexts.size() != expected_count) {
        throw std::invalid_argument("P1 CKKScoeff->MPC ciphertext count mismatch");
    }

    seal::Decryptor decryptor(context, secret_key);
    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        seal::Ciphertext masked;
        std::vector<std::uint64_t> mask_coeffs;
        if (runtime.is_alice()) {
            masked = runtime.recv_seal_object<seal::Ciphertext>(context);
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
            mask_coeffs.assign(moduli.size() * ring_degree, 0);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    mask_coeffs[base + i] = sample_modulus_element(seed, modulus);
                }
            }
            std::vector<std::uint64_t> mask_ntt = mask_coeffs;
            ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, mask_ntt.data());
            masked = ct;
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    masked.data(0)[base + i] =
                        ckks_matrix::add_mod(masked.data(0)[base + i],
                                             mask_ntt[base + i], modulus);
                }
            }
            runtime.send_seal_object(masked);
        }

        profile.online_comm_bytes += static_cast<std::uint64_t>(
            masked.save_size(seal::compr_mode_type::none));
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

        if (runtime.is_alice()) {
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
                    shares.p0[row][col] =
                        static_cast<double>(ckks_matrix::centered_from_mod(
                            coeffs[coeff_index] % modulus, modulus)) /
                        active_scale;
                }
            }
        } else {
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                    const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                    shares.p1[row][col] =
                        static_cast<double>(ckks_matrix::centered_from_mod(
                            p1_q, modulus)) /
                        active_scale;
                }
            }
        }
    }
    profile.total_ms = elapsed_ms(start);
    profile.online_ms = profile.total_ms;
    profile.total_comm_bytes = profile.offline_comm_bytes + profile.online_comm_bytes;
    return shares;
}

MpcMatrixShares coeff_rlwe_to_mpc(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    ConversionProfile& profile) {
    if (auto* runtime = two_party::active_runtime()) {
        (void)runtime;
        return two_party::coeff_rlwe_to_mpc_bridge(
            context, secret_key, ciphertexts, rows, cols, rows_per_ct,
            seed, profile);
    }
    if (ciphertexts.empty()) {
        throw std::invalid_argument("CKKScoeff->MPC conversion needs ciphertexts");
    }
    const auto start = Clock::now();
    struct CoeffShareEntry {
        std::size_t row;
        std::size_t col;
        std::uint64_t p0_q;
        std::uint64_t p1_q;
    };

    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::vector<CoeffShareEntry> entries;
    entries.reserve(rows * cols);

    seal::Decryptor decryptor(context, secret_key);
    std::uint64_t active_modulus = 0;
    double active_scale = 0.0;
    std::uint64_t masked_ciphertext_comm_bytes = 0;

    for (std::size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        const seal::Ciphertext& ct = ciphertexts[strip];
        const auto parms_id = ct.parms_id();
        const auto data = context.get_context_data(parms_id);
        if (!data) {
            throw std::invalid_argument("invalid parms_id in CKKScoeff->MPC conversion");
        }
        if (!ct.is_ntt_form()) {
            throw std::invalid_argument("CKKScoeff->MPC conversion expects NTT ciphertexts");
        }
        const std::size_t ring_degree = data->parms().poly_modulus_degree();
        const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
        if (moduli.empty()) {
            throw std::invalid_argument("CKKScoeff->MPC conversion saw empty modulus chain");
        }
        if (rows_per_ct * cols > ring_degree) {
            throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
        }
        if (active_modulus == 0) {
            active_modulus = moduli.front();
            active_scale = ct.scale();
        } else if (active_modulus != moduli.front()) {
            throw std::invalid_argument("CKKScoeff->MPC conversion saw inconsistent moduli");
        }

        std::vector<std::uint64_t> mask_coeffs(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                mask_coeffs[base + i] = sample_modulus_element(seed, modulus);
            }
        }

        std::vector<std::uint64_t> mask_ntt = mask_coeffs;
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, mask_ntt.data());

        seal::Ciphertext masked = ct;
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                masked.data(0)[base + i] =
                    ckks_matrix::add_mod(masked.data(0)[base + i],
                                         mask_ntt[base + i], modulus);
            }
        }
        masked_ciphertext_comm_bytes += static_cast<std::uint64_t>(
            masked.save_size(seal::compr_mode_type::none));

        seal::Plaintext masked_plain;
        decryptor.decrypt(masked, masked_plain);
        std::vector<std::uint64_t> masked_coeffs(
            masked_plain.data(), masked_plain.data() + masked_plain.coeff_count());
        ckks_matrix::transform_poly_from_ntt_inplace(context, parms_id, masked_coeffs.data());

        const std::uint64_t modulus = moduli.front();
        for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
            const std::size_t row = strip * rows_per_ct + row_in_strip;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                const std::uint64_t p0_q = masked_coeffs[coeff_index] % modulus;
                const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                entries.push_back({row, col, p0_q, p1_q});
            }
        }
    }

    std::vector<std::uint64_t> p0_q(entries.size(), 0);
    std::vector<std::uint64_t> p1_q(entries.size(), 0);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        p0_q[i] = entries[i].p0_q;
        p1_q[i] = entries[i].p1_q;
    }
    const RingShareVectors ring_shares =
        field_to_ring_shares_local(p0_q, p1_q, active_modulus);

    profile.online_comm_bytes += masked_ciphertext_comm_bytes + ring_shares.comm_bytes;
    profile.total_comm_bytes = profile.offline_comm_bytes + profile.online_comm_bytes;
    profile.total_ms = elapsed_ms(start);
    profile.online_ms = profile.total_ms;

    for (std::size_t i = 0; i < entries.size(); ++i) {
        shares.p0[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p0[i]) / active_scale;
        shares.p1[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p1[i]) / active_scale;
    }
    return shares;
}

struct ProjectionWorkResult {
    std::vector<seal::Ciphertext> coeff_rlwe;
    MpcMatrixShares mpc;
    LinearQkvProjectionProfile profile;
};

ProjectionWorkResult run_projection(
    const char* name,
    const HostMatrix& weight_transposed,
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const ckks_matrix::MlweMatrixCiphertext& input_mlwe,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const ckks_matrix::MatmulShape& shape,
    std::size_t rows_per_ct,
    const LinearQkvConfig& config,
    const ckks_matrix::PtCtTimingStats& input_decomp,
    std::uint64_t mask_seed) {
    ProjectionWorkResult result;
    result.profile.name = name;
    result.profile.ptct.rlwe_to_mlwe_micros = input_decomp.rlwe_to_mlwe_micros;
    const auto total_start = Clock::now();

    try {
#if defined(_OPENMP)
        if (config.branch_openmp) {
            omp_set_dynamic(0);
            omp_set_num_threads(config.branch_threads);
        }
#endif
        ckks_matrix::MlweMatrixCiphertext product_mlwe =
            ckks_matrix::multiply_plain_mlwe_matrix_timed(
                context, input_mlwe, weight_transposed, shape,
                rows_per_ct, config.branch_openmp, &result.profile.ptct);

        result.coeff_rlwe = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, product_mlwe, modpack_switching_keys, rows_per_ct,
            config.branch_openmp, &result.profile.ptct);

        result.mpc = coeff_rlwe_to_mpc(
            context, secret_key, result.coeff_rlwe, shape.plaintext_rows,
            shape.ciphertext_cols, rows_per_ct, mask_seed,
            result.profile.output_rlwe_to_mpc);

        result.profile.total_ms = elapsed_ms(total_start);
        result.profile.ok = true;
    } catch (const std::exception& e) {
        result.profile.total_ms = elapsed_ms(total_start);
        result.profile.ok = false;
        result.profile.error_message = e.what();
    }
    return result;
}

ProjectionWorkResult receive_projection_from_server(
    const char* name,
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const ckks_matrix::MatmulShape& shape,
    std::size_t rows_per_ct,
    std::uint64_t mask_seed) {
    ProjectionWorkResult result;
    result.profile.name = name;
    const auto total_start = Clock::now();
    try {
        result.mpc = coeff_rlwe_to_mpc(
            context, secret_key, {}, shape.plaintext_rows,
            shape.ciphertext_cols, rows_per_ct, mask_seed,
            result.profile.output_rlwe_to_mpc);
        result.profile.total_ms = elapsed_ms(total_start);
        result.profile.ok = true;
    } catch (const std::exception& e) {
        result.profile.total_ms = elapsed_ms(total_start);
        result.profile.ok = false;
        result.profile.error_message = e.what();
    }
    return result;
}

HostMatrix stack_qkv_weights(const LinearQkvWeights& weights,
                             std::size_t hidden_size) {
    HostMatrix stacked(3 * hidden_size,
                       std::vector<double>(hidden_size, 0.0));
    for (std::size_t row = 0; row < hidden_size; ++row) {
        stacked[row] = weights.q_transposed[row];
        stacked[hidden_size + row] = weights.k_transposed[row];
        stacked[2 * hidden_size + row] = weights.v_transposed[row];
    }
    return stacked;
}

MpcMatrixShares move_share_rows(MpcMatrixShares& shares,
                                std::size_t row_begin,
                                std::size_t row_count) {
    if (row_begin + row_count > shares.p0.size() ||
        row_begin + row_count > shares.p1.size()) {
        throw std::invalid_argument("QKV fused share split row range mismatch");
    }
    MpcMatrixShares out;
    out.p0.reserve(row_count);
    out.p1.reserve(row_count);
    for (std::size_t row = 0; row < row_count; ++row) {
        out.p0.push_back(std::move(shares.p0[row_begin + row]));
        out.p1.push_back(std::move(shares.p1[row_begin + row]));
    }
    return out;
}

std::vector<seal::Ciphertext> move_ciphertext_range(
    std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t begin,
    std::size_t count) {
    if (begin + count > ciphertexts.size()) {
        throw std::invalid_argument("QKV fused ciphertext split range mismatch");
    }
    std::vector<seal::Ciphertext> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(std::move(ciphertexts[begin + i]));
    }
    return out;
}

void throw_if_projection_failed(const LinearQkvProjectionProfile& profile) {
    if (!profile.ok) {
        throw std::runtime_error(profile.name + " linear_QKV projection failed: " +
                                 profile.error_message);
    }
}

}  // namespace

LinearQkvConfig bert_large_128_config() {
    LinearQkvConfig config;
    config.sequence_length = 128;
    return config;
}

LinearQkvConfig bert_large_256_config() {
    LinearQkvConfig config;
    config.sequence_length = 256;
    return config;
}

LinearQkvConfig bert_base_64_config() {
    LinearQkvConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

LinearQkvConfig bert_base_128_config() {
    LinearQkvConfig config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

std::size_t rows_per_ciphertext(const LinearQkvConfig& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument("linear_QKV requires sequence_length to divide N");
    }
    const std::size_t rows = config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for linear_QKV");
    }
    return rows;
}

seal::SEALContext make_linear_qkv_context(const LinearQkvConfig& config) {
    ckks_matrix::Options options;
    options.poly_modulus_degree = config.poly_modulus_degree;
    options.scale_bits = static_cast<std::uint32_t>(config.scale_bits);
    options.coeff_modulus_bits = config.coeff_modulus_bits;
    return ckks_matrix::make_ckks_context(options);
}

std::vector<ckks_matrix::ModPackSwitchingKey> create_linear_qkv_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearQkvConfig& config) {
    return ckks_matrix::create_mod_pack_switching_keys(
        context, secret_key, rows_per_ciphertext(config));
}

LinearQkvResult run_linear_qkv(
    const LinearQkvConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    if (!is_supported_hidden_size(config.hidden_size)) {
        throw std::invalid_argument("linear_QKV supports hidden_size=1024 or 768");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument("linear_QKV requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (!is_supported_sequence_length(config.sequence_length)) {
        throw std::invalid_argument("linear_QKV supports sequence length 64, 128, or 256");
    }

    const auto total_start = Clock::now();
    const std::size_t rows_per_ct = rows_per_ciphertext(config);
    validate_mpc_shares(input_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_QKV H^T input");
    validate_matrix_shape(weights.q_transposed, config.hidden_size, config.hidden_size,
                          "linear_QKV W_Q^T");
    validate_matrix_shape(weights.k_transposed, config.hidden_size, config.hidden_size,
                          "linear_QKV W_K^T");
    validate_matrix_shape(weights.v_transposed, config.hidden_size, config.hidden_size,
                          "linear_QKV W_V^T");
    if (modpack_switching_keys.empty()) {
        throw std::invalid_argument("linear_QKV requires precomputed ModPack switching keys");
    }

    const ckks_matrix::MatmulShape shape{
        config.hidden_size, config.hidden_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(shape, config.poly_modulus_degree);
    const ckks_matrix::MatmulShape stacked_shape{
        3 * config.hidden_size, config.hidden_size, config.sequence_length};
    if (config.stack_fusion) {
        ckks_matrix::validate_panel_matmul_shape(
            stacked_shape, config.poly_modulus_degree);
        if (config.hidden_size % rows_per_ct != 0) {
            throw std::invalid_argument(
                "linear_QKV stack fusion requires hidden_size to align with ciphertext rows");
        }
    }

    LinearQkvResult output;

    const MpcToCoeffRlweResult input_rlwe = mpc_to_coeff_rlwe(
        context, public_key, input_transposed_shares, rows_per_ct, ckks_scale(config));
    output.input_mpc_to_coeff_rlwe = input_rlwe.profile;

    const bool client_receive_only =
        two_party::active_runtime() && two_party::active_runtime()->is_alice();

    if (config.stack_fusion) {
        ProjectionWorkResult stack_work;
        if (client_receive_only) {
            stack_work = receive_projection_from_server(
                "QKV-stack", context, secret_key, stacked_shape, rows_per_ct,
                config.mask_seed ^ 0x51564bULL);
        } else {
            ckks_matrix::MlweMatrixCiphertext input_mlwe =
                ckks_matrix::decompose_rlwe_to_mlwe_timed(
                    context, input_rlwe.ciphertexts, stacked_shape, rows_per_ct,
                    &output.shared_input_decomp);
            const HostMatrix stacked_weights =
                stack_qkv_weights(weights, config.hidden_size);
            stack_work = run_projection(
                "QKV-stack", stacked_weights, context, secret_key,
                input_mlwe, modpack_switching_keys, stacked_shape,
                rows_per_ct, config, output.shared_input_decomp,
                config.mask_seed ^ 0x51564bULL);
        }

        throw_if_projection_failed(stack_work.profile);

        const std::size_t strips_per_projection =
            config.hidden_size / rows_per_ct;
        output.stack_fused = true;
        output.q = move_share_rows(stack_work.mpc, 0, config.hidden_size);
        output.k = move_share_rows(stack_work.mpc, config.hidden_size,
                                   config.hidden_size);
        output.v = move_share_rows(stack_work.mpc, 2 * config.hidden_size,
                                   config.hidden_size);
        if (!stack_work.coeff_rlwe.empty()) {
            output.q_coeff_rlwe = move_ciphertext_range(
                stack_work.coeff_rlwe, 0, strips_per_projection);
            output.k_coeff_rlwe = move_ciphertext_range(
                stack_work.coeff_rlwe, strips_per_projection,
                strips_per_projection);
            output.v_coeff_rlwe = move_ciphertext_range(
                stack_work.coeff_rlwe, 2 * strips_per_projection,
                strips_per_projection);
        }
        output.stack_profile = std::move(stack_work.profile);
        output.q_profile.name = "Q";
        output.q_profile.ok = true;
        output.k_profile.name = "K";
        output.k_profile.ok = true;
        output.v_profile.name = "V";
        output.v_profile.ok = true;
        output.total_ms = elapsed_ms(total_start);
        return output;
    }

    ProjectionWorkResult q_work;
    ProjectionWorkResult k_work;
    ProjectionWorkResult v_work;
    const bool allow_parallel_projections =
        config.parallel_projections && !two_party::active_runtime();

    if (client_receive_only) {
        q_work = receive_projection_from_server(
            "Q", context, secret_key, shape, rows_per_ct,
            config.mask_seed ^ 0x1001ULL);
        k_work = receive_projection_from_server(
            "K", context, secret_key, shape, rows_per_ct,
            config.mask_seed ^ 0x2002ULL);
        v_work = receive_projection_from_server(
            "V", context, secret_key, shape, rows_per_ct,
            config.mask_seed ^ 0x3003ULL);
    } else if (allow_parallel_projections) {
        ckks_matrix::MlweMatrixCiphertext input_mlwe =
            ckks_matrix::decompose_rlwe_to_mlwe_timed(
                context, input_rlwe.ciphertexts, shape, rows_per_ct,
                &output.shared_input_decomp);
        std::exception_ptr q_eptr;
        std::exception_ptr k_eptr;
        std::exception_ptr v_eptr;
        std::thread q_thread([&]() {
            try {
                q_work = run_projection("Q", weights.q_transposed, context, secret_key,
                                        input_mlwe, modpack_switching_keys, shape,
                                        rows_per_ct, config, output.shared_input_decomp,
                                        config.mask_seed ^ 0x1001ULL);
            } catch (...) {
                q_eptr = std::current_exception();
            }
        });
        std::thread k_thread([&]() {
            try {
                k_work = run_projection("K", weights.k_transposed, context, secret_key,
                                        input_mlwe, modpack_switching_keys, shape,
                                        rows_per_ct, config, output.shared_input_decomp,
                                        config.mask_seed ^ 0x2002ULL);
            } catch (...) {
                k_eptr = std::current_exception();
            }
        });
        std::thread v_thread([&]() {
            try {
                v_work = run_projection("V", weights.v_transposed, context, secret_key,
                                        input_mlwe, modpack_switching_keys, shape,
                                        rows_per_ct, config, output.shared_input_decomp,
                                        config.mask_seed ^ 0x3003ULL);
            } catch (...) {
                v_eptr = std::current_exception();
            }
        });
        q_thread.join();
        k_thread.join();
        v_thread.join();
        if (q_eptr) std::rethrow_exception(q_eptr);
        if (k_eptr) std::rethrow_exception(k_eptr);
        if (v_eptr) std::rethrow_exception(v_eptr);
    } else {
        ckks_matrix::MlweMatrixCiphertext input_mlwe =
            ckks_matrix::decompose_rlwe_to_mlwe_timed(
                context, input_rlwe.ciphertexts, shape, rows_per_ct,
                &output.shared_input_decomp);
        q_work = run_projection("Q", weights.q_transposed, context, secret_key,
                                input_mlwe, modpack_switching_keys, shape,
                                rows_per_ct, config, output.shared_input_decomp,
                                config.mask_seed ^ 0x1001ULL);
        k_work = run_projection("K", weights.k_transposed, context, secret_key,
                                input_mlwe, modpack_switching_keys, shape,
                                rows_per_ct, config, output.shared_input_decomp,
                                config.mask_seed ^ 0x2002ULL);
        v_work = run_projection("V", weights.v_transposed, context, secret_key,
                                input_mlwe, modpack_switching_keys, shape,
                                rows_per_ct, config, output.shared_input_decomp,
                                config.mask_seed ^ 0x3003ULL);
    }

    throw_if_projection_failed(q_work.profile);
    throw_if_projection_failed(k_work.profile);
    throw_if_projection_failed(v_work.profile);

    output.q = std::move(q_work.mpc);
    output.k = std::move(k_work.mpc);
    output.v = std::move(v_work.mpc);
    output.q_coeff_rlwe = std::move(q_work.coeff_rlwe);
    output.k_coeff_rlwe = std::move(k_work.coeff_rlwe);
    output.v_coeff_rlwe = std::move(v_work.coeff_rlwe);
    output.q_profile = std::move(q_work.profile);
    output.k_profile = std::move(k_work.profile);
    output.v_profile = std::move(v_work.profile);
    output.total_ms = elapsed_ms(total_start);
    return output;
}

LinearQkvResult run_bert_large_128_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    return run_linear_qkv(bert_large_128_config(), context, public_key, secret_key,
                          modpack_switching_keys, input_transposed_shares, weights);
}

LinearQkvResult run_bert_large_256_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    return run_linear_qkv(bert_large_256_config(), context, public_key, secret_key,
                          modpack_switching_keys, input_transposed_shares, weights);
}

}  // namespace transformer_ckks::linear
