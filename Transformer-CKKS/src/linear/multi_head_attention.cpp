#include "linear/multi_head_attention.hpp"

#include "modular_arith.hpp"
#include "options.hpp"
#include "runtime/coefficient_bridge.hpp"
#include "seal_helpers.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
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

long double ckks_scale(const MultiHeadAttentionConfig& config) {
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
    const std::string base(label);
    validate_matrix_shape(shares.p0, rows, cols, (base + ".p0").c_str());
    validate_matrix_shape(shares.p1, rows, cols, (base + ".p1").c_str());
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::uint64_t sample_modulus_element(std::uint64_t& state,
                                     std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

struct RingShareVectors {
    std::vector<std::int64_t> p0;
    std::vector<std::int64_t> p1;
    std::uint64_t comm_bytes = 0;
};

RingShareVectors field_to_ring_shares_local(
    const std::vector<std::uint64_t>& p0_q,
    const std::vector<std::uint64_t>& p1_q,
    std::uint64_t modulus) {
    if (p0_q.size() != p1_q.size()) {
        throw std::invalid_argument("field-to-ring share size mismatch");
    }
    RingShareVectors result;
    result.p0.resize(p0_q.size());
    result.p1.resize(p1_q.size());
    for (std::size_t i = 0; i < p0_q.size(); ++i) {
        const std::uint64_t combined =
            ckks_matrix::add_mod(p0_q[i], p1_q[i], modulus);
        const std::int64_t centered_combined =
            ckks_matrix::centered_from_mod(combined, modulus);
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

        seal::Ciphertext encrypted = make_p0_ciphertext_for_mpc_to_rlwe(
            context, encryptor, parms_id, p0_plain_ntt, p1_plain_ntt, moduli,
            ring_degree, static_cast<double>(scale), result.profile);
        result.ciphertexts.push_back(std::move(encrypted));
    }

    result.profile.total_ms = elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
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
    if (two_party::active_runtime()) {
        return two_party::coeff_rlwe_to_mpc_bridge(
            context, secret_key, ciphertexts, rows, cols, rows_per_ct,
            seed, profile, 22);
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
        ckks_matrix::transform_poly_to_ntt_inplace(
            context, parms_id, mask_ntt.data());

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
        ckks_matrix::transform_poly_from_ntt_inplace(
            context, parms_id, masked_coeffs.data());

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
    profile.total_comm_bytes =
        profile.offline_comm_bytes + profile.online_comm_bytes;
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

void validate_config(const MultiHeadAttentionConfig& config) {
    if (config.hidden_size != kBertLargeHiddenSize &&
        config.hidden_size != kBertBaseHiddenSize) {
        throw std::invalid_argument(
            "multi_head_attention supports hidden_size=1024 or 768");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument(
            "multi_head_attention requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "multi_head_attention supports sequence length 64, 128, or 256");
    }
}

void throw_if_projection_failed(const MultiHeadAttentionProfile& profile) {
    if (!profile.ok) {
        throw std::runtime_error("multi_head_attention projection failed: " +
                                 profile.error_message);
    }
}

}  // namespace

MultiHeadAttentionConfig bert_large_128_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 128;
    return config;
}

MultiHeadAttentionConfig bert_large_256_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 256;
    return config;
}

MultiHeadAttentionConfig bert_base_64_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

MultiHeadAttentionConfig bert_base_128_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

std::size_t multi_head_attention_rows_per_ciphertext(
    const MultiHeadAttentionConfig& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument(
            "multi_head_attention requires sequence_length to divide N");
    }
    const std::size_t rows = config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument(
            "invalid rows_per_ciphertext for multi_head_attention");
    }
    return rows;
}

seal::SEALContext make_multi_head_attention_context(
    const MultiHeadAttentionConfig& config) {
    validate_config(config);
    ckks_matrix::Options options;
    options.poly_modulus_degree = config.poly_modulus_degree;
    options.scale_bits = static_cast<std::uint32_t>(config.scale_bits);
    options.coeff_modulus_bits = config.coeff_modulus_bits;
    return ckks_matrix::make_ckks_context(options);
}

std::vector<ckks_matrix::ModPackSwitchingKey>
create_multi_head_attention_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MultiHeadAttentionConfig& config) {
    validate_config(config);
    return ckks_matrix::create_mod_pack_switching_keys(
        context, secret_key, multi_head_attention_rows_per_ciphertext(config));
}

MultiHeadAttentionResult run_multi_head_attention(
    const MultiHeadAttentionConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    validate_config(config);
    const auto total_start = Clock::now();
    const std::size_t rows_per_ct =
        multi_head_attention_rows_per_ciphertext(config);
    validate_mpc_shares(attention_head_transposed_shares, config.hidden_size,
                        config.sequence_length,
                        "multi_head_attention O^T input");
    validate_matrix_shape(output_weight_transposed, config.hidden_size,
                          config.hidden_size, "multi_head_attention W_O^T");
    if (modpack_switching_keys.empty()) {
        throw std::invalid_argument(
            "multi_head_attention requires precomputed ModPack switching keys");
    }

    const ckks_matrix::MatmulShape shape{
        config.hidden_size, config.hidden_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(shape, config.poly_modulus_degree);

    MultiHeadAttentionResult output;
    const MpcToCoeffRlweResult input_rlwe = mpc_to_coeff_rlwe(
        context, public_key, attention_head_transposed_shares, rows_per_ct,
        ckks_scale(config));
    output.input_mpc_to_coeff_rlwe = input_rlwe.profile;

    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        const auto projection_start = Clock::now();
        try {
            output.output_transposed = coeff_rlwe_to_mpc(
                context, secret_key, {}, shape.plaintext_rows,
                shape.ciphertext_cols, rows_per_ct, config.mask_seed,
                output.projection.output_rlwe_to_mpc);
            output.projection.total_ms = elapsed_ms(projection_start);
            output.projection.ok = true;
        } catch (const std::exception& e) {
            output.projection.total_ms = elapsed_ms(projection_start);
            output.projection.ok = false;
            output.projection.error_message = e.what();
        }
        throw_if_projection_failed(output.projection);
        output.total_ms = elapsed_ms(total_start);
        return output;
    }

    ckks_matrix::MlweMatrixCiphertext input_mlwe =
        ckks_matrix::decompose_rlwe_to_mlwe_timed(
            context, input_rlwe.ciphertexts, shape, rows_per_ct,
            &output.input_decomp);

    output.projection.ptct.rlwe_to_mlwe_micros =
        output.input_decomp.rlwe_to_mlwe_micros;
    const auto projection_start = Clock::now();
    try {
#if defined(_OPENMP)
        if (config.branch_openmp) {
            omp_set_dynamic(0);
            omp_set_num_threads(config.branch_threads);
        }
#endif
        ckks_matrix::MlweMatrixCiphertext product_mlwe =
            ckks_matrix::multiply_plain_mlwe_matrix_timed(
                context, input_mlwe, output_weight_transposed, shape,
                rows_per_ct, config.branch_openmp, &output.projection.ptct);

        output.output_coeff_rlwe = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, product_mlwe, modpack_switching_keys, rows_per_ct,
            config.branch_openmp, &output.projection.ptct);

        output.output_transposed = coeff_rlwe_to_mpc(
            context, secret_key, output.output_coeff_rlwe, shape.plaintext_rows,
            shape.ciphertext_cols, rows_per_ct, config.mask_seed,
            output.projection.output_rlwe_to_mpc);

        output.projection.total_ms = elapsed_ms(projection_start);
        output.projection.ok = true;
    } catch (const std::exception& e) {
        output.projection.total_ms = elapsed_ms(projection_start);
        output.projection.ok = false;
        output.projection.error_message = e.what();
    }
    throw_if_projection_failed(output.projection);

    output.total_ms = elapsed_ms(total_start);
    return output;
}

MultiHeadAttentionResult run_bert_large_128_multi_head_attention(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    return run_multi_head_attention(bert_large_128_multi_head_attention_config(),
                                    context, public_key, secret_key,
                                    modpack_switching_keys,
                                    attention_head_transposed_shares,
                                    output_weight_transposed);
}

MultiHeadAttentionResult run_bert_large_256_multi_head_attention(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    return run_multi_head_attention(bert_large_256_multi_head_attention_config(),
                                    context, public_key, secret_key,
                                    modpack_switching_keys,
                                    attention_head_transposed_shares,
                                    output_weight_transposed);
}

HostMatrix open_multi_head_attention_shares(const MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "multi_head_attention p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix reference_multi_head_attention_from_transposed(
    const HostMatrix& output_weight_transposed,
    const HostMatrix& attention_head_transposed,
    const MultiHeadAttentionConfig& config) {
    validate_config(config);
    validate_matrix_shape(output_weight_transposed, config.hidden_size,
                          config.hidden_size, "reference W_O^T");
    validate_matrix_shape(attention_head_transposed, config.hidden_size,
                          config.sequence_length, "reference attention O^T");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row = 0;
         row < static_cast<std::ptrdiff_t>(config.hidden_size); ++row) {
        const std::size_t r = static_cast<std::size_t>(row);
        for (std::size_t k = 0; k < config.hidden_size; ++k) {
            const double lhs = output_weight_transposed[r][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < config.sequence_length; ++col) {
                output[r][col] += lhs * attention_head_transposed[k][col];
            }
        }
    }
    return output;
}

}  // namespace transformer_ckks::linear
