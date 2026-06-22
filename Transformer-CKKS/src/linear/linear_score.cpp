#include "linear/linear_score.hpp"

#include "modular_arith.hpp"
#include "options.hpp"
#include "runtime/two_party_runtime.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace transformer_ckks::linear {
namespace {

using Clock = std::chrono::steady_clock;
using ComplexMatrix = std::vector<std::vector<std::complex<double>>>;
namespace two_party = transformer_ckks::runtime;

constexpr std::size_t kBertLargeHiddenSize = 1024;
constexpr std::size_t kBertLargeHeads = 16;
constexpr std::size_t kBertLargeHeadDim = 64;
constexpr std::size_t kBertBaseHiddenSize = 768;
constexpr std::size_t kBertBaseHeads = 12;
constexpr std::size_t kBertBaseHeadDim = 64;
constexpr std::size_t kSincBlockDim = 64;
constexpr std::size_t kSincPolyModulusDegree = 8192;
constexpr int kSincScaleBits = 40;

bool is_supported_sinc_ckks_params(const LinearScoreConfig& config) {
    return (config.poly_modulus_degree == kSincPolyModulusDegree &&
            config.scale_bits == kSincScaleBits &&
            config.coeff_modulus_bits == std::vector<int>({60, 40, 60})) ||
           (config.poly_modulus_degree == 4096 &&
            config.scale_bits == 30 &&
            config.coeff_modulus_bits == std::vector<int>({39, 30, 39})) ||
           (config.poly_modulus_degree == 4096 &&
            config.scale_bits == 32 &&
            config.coeff_modulus_bits == std::vector<int>({38, 32, 38}));
}

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

long double ckks_scale(const LinearScoreConfig& config) {
    return std::ldexp(1.0L, config.scale_bits);
}

void add_profile(ConversionProfile& dst, const ConversionProfile& src) {
    dst.online_comm_bytes += src.online_comm_bytes;
    dst.offline_comm_bytes += src.offline_comm_bytes;
    dst.total_comm_bytes += src.total_comm_bytes;
    dst.online_ms += src.online_ms;
    dst.offline_ms += src.offline_ms;
    dst.total_ms += src.total_ms;
}

void finish_profile(ConversionProfile& profile) {
    profile.total_comm_bytes = profile.online_comm_bytes + profile.offline_comm_bytes;
    profile.total_ms = profile.online_ms + profile.offline_ms;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_mask_share(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2001ULL) - 1000;
    return 0.001 * static_cast<double>(centered) / 1000.0;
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

std::size_t complex_row_count(const ComplexMatrix& matrix) {
    return matrix.size();
}

std::size_t complex_col_count(const ComplexMatrix& matrix) {
    return matrix.empty() ? 0 : matrix.front().size();
}

void validate_complex_matrix_shape(const ComplexMatrix& matrix,
                                   std::size_t rows,
                                   std::size_t cols,
                                   const char* label) {
    if (complex_row_count(matrix) != rows) {
        throw std::invalid_argument(std::string(label) + " row mismatch");
    }
    for (const auto& row : matrix) {
        if (row.size() != cols) {
            throw std::invalid_argument(std::string(label) + " column mismatch");
        }
    }
}

void validate_complex_share_batches(const std::vector<ComplexMatrix>& p0_blocks,
                                    const std::vector<ComplexMatrix>& p1_blocks,
                                    std::size_t matrix_dim) {
    if (p0_blocks.empty() || p0_blocks.size() != p1_blocks.size()) {
        throw std::invalid_argument("complex SinC share batch size mismatch");
    }
    for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
        validate_complex_matrix_shape(p0_blocks[batch], matrix_dim, matrix_dim,
                                      "complex SinC p0 block");
        validate_complex_matrix_shape(p1_blocks[batch], matrix_dim, matrix_dim,
                                      "complex SinC p1 block");
    }
}

struct SincRealDftPlan {
    std::size_t slot_count = 0;
    std::size_t subring_degree = 0;
    std::vector<double> real_weights;
    std::vector<double> imag_weights;
};

SincRealDftPlan make_sinc_real_dft_plan(std::size_t slot_count) {
    if (slot_count == 0) {
        throw std::invalid_argument("SinC DFT plan needs at least one slot");
    }
    constexpr double pi = 3.141592653589793238462643383279502884;
    SincRealDftPlan plan;
    plan.slot_count = slot_count;
    plan.subring_degree = 2 * slot_count;
    plan.real_weights.assign(plan.subring_degree * plan.slot_count, 0.0);
    plan.imag_weights.assign(plan.subring_degree * plan.slot_count, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        for (std::size_t t = 0; t < plan.slot_count; ++t) {
            const double angle = pi * static_cast<double>((2 * t + 1) * n) /
                                 static_cast<double>(plan.subring_degree);
            plan.real_weights[n * plan.slot_count + t] =
                2.0 * std::cos(angle) / static_cast<double>(plan.subring_degree);
            plan.imag_weights[n * plan.slot_count + t] =
                2.0 * std::sin(angle) / static_cast<double>(plan.subring_degree);
        }
    }
    return plan;
}

void sinc_complex_slots_encode_with_plan(
    const SincRealDftPlan& plan,
    const std::vector<std::complex<double>>& slots,
    std::vector<double>& coeffs) {
    if (slots.size() > plan.slot_count) {
        throw std::invalid_argument("too many active complex SinC slots");
    }
    coeffs.assign(plan.subring_degree, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        const double* real_weights = plan.real_weights.data() + n * plan.slot_count;
        const double* imag_weights = plan.imag_weights.data() + n * plan.slot_count;
        double sum = 0.0;
        for (std::size_t t = 0; t < slots.size(); ++t) {
            sum += slots[t].real() * real_weights[t] + slots[t].imag() * imag_weights[t];
        }
        coeffs[n] = sum;
    }
}

std::vector<std::complex<double>> sinc_complex_slots_decode_with_plan(
    const SincRealDftPlan& plan,
    const std::vector<double>& coeffs) {
    if (coeffs.size() != plan.subring_degree) {
        throw std::invalid_argument("complex SinC decode coefficient count mismatch");
    }
    std::vector<std::complex<double>> slots(plan.slot_count, {0.0, 0.0});
    const double decode_scale = static_cast<double>(plan.subring_degree) / 2.0;
    for (std::size_t t = 0; t < plan.slot_count; ++t) {
        double real = 0.0;
        double imag = 0.0;
        for (std::size_t n = 0; n < plan.subring_degree; ++n) {
            const std::size_t index = n * plan.slot_count + t;
            real += coeffs[n] * plan.real_weights[index];
            imag += coeffs[n] * plan.imag_weights[index];
        }
        slots[t] = {decode_scale * real, decode_scale * imag};
    }
    return slots;
}

struct SincPackingPrecompute {
    std::size_t matrix_dim = 0;
    std::size_t ring_degree = 0;
    std::size_t subring_degree = 0;
    std::size_t slot_count = 0;
    SincRealDftPlan dft_plan;
    std::vector<std::size_t> coeff_index_map;
};

SincPackingPrecompute make_sinc_packing_precompute(
    const seal::SEALContext& context,
    std::size_t matrix_dim) {
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for SinC precompute");
    }
    SincPackingPrecompute precompute;
    precompute.matrix_dim = matrix_dim;
    precompute.ring_degree = data->parms().poly_modulus_degree();
    if (precompute.ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    precompute.subring_degree = precompute.ring_degree / matrix_dim;
    precompute.slot_count = precompute.subring_degree / 2;
    precompute.dft_plan = make_sinc_real_dft_plan(precompute.slot_count);
    precompute.coeff_index_map.assign(matrix_dim * precompute.subring_degree, 0);
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
            precompute.coeff_index_map[row * precompute.subring_degree + h] =
                row + h * matrix_dim;
        }
    }
    return precompute;
}

struct ComplexSincEncryption {
    std::vector<seal::Ciphertext> columns;
    ConversionProfile profile;
};

ComplexSincEncryption encrypt_complex_sinc_matrix_columns_from_mpc_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const std::vector<ComplexMatrix>& p0_blocks,
    const std::vector<ComplexMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    const SincPackingPrecompute& precompute,
    int column_threads) {
    validate_complex_share_batches(p0_blocks, p1_blocks, matrix_dim);
    if (p0_blocks.size() > precompute.slot_count) {
        throw std::invalid_argument("complex SinC packing exceeds local slot capacity");
    }
    const auto total_start = Clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for complex SinC packing");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (precompute.matrix_dim != matrix_dim ||
        precompute.ring_degree != ring_degree) {
        throw std::invalid_argument("complex SinC precompute mismatch");
    }

    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    const SincRealDftPlan& plan = precompute.dft_plan;
    std::vector<seal::Ciphertext> columns(matrix_dim);
    std::vector<std::uint64_t> column_comm_bytes(matrix_dim, 0);
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    const int threads = runtime ? 1 : std::max(1, column_threads);

    auto pack_column = [&](std::size_t col) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::complex<double>> p0_slots(p0_blocks.size(), {0.0, 0.0});
        std::vector<std::complex<double>> p1_slots(p1_blocks.size(), {0.0, 0.0});
        std::vector<double> p0_coeffs;
        std::vector<double> p1_coeffs;

        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
                p0_slots[batch] = p0_blocks[batch][row][col];
                p1_slots[batch] = p1_blocks[batch][row][col];
            }
            sinc_complex_slots_encode_with_plan(plan, p0_slots, p0_coeffs);
            sinc_complex_slots_encode_with_plan(plan, p1_slots, p1_coeffs);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
                    const std::size_t coeff_index =
                        precompute.coeff_index_map[row * precompute.subring_degree + h];
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p0_coeffs[h], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p1_coeffs[h], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());

        seal::Encryptor encryptor(context, public_key);
        seal::Ciphertext encrypted;
        if (runtime && !runtime->is_alice()) {
            encrypted = runtime->recv_seal_object<seal::Ciphertext>(context);
            if (!encrypted.is_ntt_form()) {
                throw std::runtime_error("P1 received non-NTT MPC->SinC ciphertext");
            }
        } else {
            encryptor.encrypt_zero(parms_id, encrypted);
            encrypted.scale() = static_cast<double>(scale);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    encrypted.data(0)[base + i] =
                        ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                             p0_plain_ntt[base + i], modulus);
                }
            }
            column_comm_bytes[col] = static_cast<std::uint64_t>(
                encrypted.save_size(seal::compr_mode_type::none));
            if (runtime && runtime->is_alice()) {
                runtime->send_seal_object(encrypted);
                return;
            }
        }
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                         p1_plain_ntt[base + i], modulus);
            }
        }
        columns[col] = std::move(encrypted);
    };

    if (threads > 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (long long col = 0; col < static_cast<long long>(matrix_dim); ++col) {
            pack_column(static_cast<std::size_t>(col));
        }
    } else {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            pack_column(col);
        }
    }

    ComplexSincEncryption result;
    result.columns = std::move(columns);
    if (runtime && runtime->is_alice()) {
        result.columns.clear();
    }
    for (std::uint64_t bytes : column_comm_bytes) {
        result.profile.online_comm_bytes += bytes;
    }
    result.profile.online_ms = elapsed_ms(total_start);
    finish_profile(result.profile);
    return result;
}

struct MpcComplexSincShares {
    std::vector<ComplexMatrix> p0;
    std::vector<ComplexMatrix> p1;
    ConversionProfile profile;
};

MpcComplexSincShares secure_complex_sinc_columns_to_mpc_shares(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    const SincPackingPrecompute& precompute,
    std::uint64_t seed) {
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    if ((!runtime || !runtime->is_alice()) &&
        (columns.empty() || columns.size() != matrix_dim)) {
        throw std::invalid_argument("complex SinC ciphertext column shape mismatch");
    }
    const auto total_start = Clock::now();
    seal::parms_id_type parms_id;
    if (runtime && runtime->is_alice()) {
        parms_id = context.first_parms_id();
    } else {
        parms_id = columns.front().parms_id();
    }
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid parms_id for SinC->MPC bridge");
    }
    if (!runtime || !runtime->is_alice()) {
        for (const auto& ct : columns) {
            if (ct.parms_id() != parms_id || !ct.is_ntt_form()) {
                throw std::invalid_argument("SinC->MPC expects matching NTT ciphertext columns");
            }
        }
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (precompute.matrix_dim != matrix_dim ||
        precompute.ring_degree != ring_degree ||
        batch_count > precompute.slot_count) {
        throw std::invalid_argument("SinC->MPC precompute or batch count mismatch");
    }

    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    double active_scale = 0.0;
    if (!runtime || !runtime->is_alice()) {
        active_scale = columns.front().scale();
    }

    MpcComplexSincShares shares;
    shares.p0.assign(
        batch_count,
        ComplexMatrix(matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0})));
    shares.p1.assign(
        batch_count,
        ComplexMatrix(matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0})));
    if (!runtime || !runtime->is_alice()) {
        for (std::size_t batch = 0; batch < batch_count; ++batch) {
            for (std::size_t row = 0; row < matrix_dim; ++row) {
                for (std::size_t col = 0; col < matrix_dim; ++col) {
                    shares.p1[batch][row][col] = {
                        sample_mask_share(seed),
                        sample_mask_share(seed)};
                }
            }
        }
    }

    const SincRealDftPlan& plan = precompute.dft_plan;
    std::vector<std::complex<double>> p1_slots(batch_count, {0.0, 0.0});
    std::vector<double> p1_coeffs;

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        seal::Ciphertext masked;
        if (runtime && runtime->is_alice()) {
            masked = runtime->recv_seal_object<seal::Ciphertext>(context);
            active_scale = masked.scale();
        } else {
            std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
            for (std::size_t row = 0; row < matrix_dim; ++row) {
                for (std::size_t batch = 0; batch < batch_count; ++batch) {
                    p1_slots[batch] = shares.p1[batch][row][col];
                }
                sinc_complex_slots_encode_with_plan(plan, p1_slots, p1_coeffs);
                for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                    const std::uint64_t modulus = moduli[tower];
                    const std::size_t base = tower * ring_degree;
                    for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
                        const std::size_t coeff_index =
                            precompute.coeff_index_map[row * precompute.subring_degree + h];
                        p1_plain_ntt[base + coeff_index] =
                            ckks_matrix::encode_scaled_to_mod(p1_coeffs[h],
                                                              active_scale, modulus);
                    }
                }
            }
            ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());

            masked = columns[col];
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    masked.data(0)[base + i] =
                        ckks_matrix::sub_mod(masked.data(0)[base + i],
                                             p1_plain_ntt[base + i], modulus);
                }
            }
            const std::uint64_t masked_bytes =
                static_cast<std::uint64_t>(
                    masked.save_size(seal::compr_mode_type::none));
            if (runtime) {
                runtime->send_seal_object(masked);
            }
            shares.profile.online_comm_bytes += masked_bytes;
        }

        if (!runtime || runtime->is_alice()) {
            seal::Decryptor decryptor(context, secret_key);
            seal::Plaintext plain;
            decryptor.decrypt(masked, plain);
            std::vector<std::uint64_t> coeffs(
                plain.data(), plain.data() + plain.coeff_count());
            ckks_matrix::transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
            const auto decode_moduli =
                ckks_matrix::coeff_moduli(context, plain.parms_id());
            const std::uint64_t decode_modulus = decode_moduli.front();
            for (std::size_t row = 0; row < matrix_dim; ++row) {
                std::vector<double> local_coeffs(precompute.subring_degree, 0.0);
                for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
                    const std::size_t coeff_index =
                        precompute.coeff_index_map[row * precompute.subring_degree + h];
                    local_coeffs[h] =
                        static_cast<double>(ckks_matrix::centered_from_mod(
                            coeffs[coeff_index], decode_modulus)) /
                        active_scale;
                }
                const auto slots = sinc_complex_slots_decode_with_plan(plan, local_coeffs);
                for (std::size_t batch = 0; batch < batch_count; ++batch) {
                    shares.p0[batch][row][col] = slots[batch];
                }
            }
        }
    }
    shares.profile.online_ms = elapsed_ms(total_start);
    finish_profile(shares.profile);
    return shares;
}

struct KqBlockTilingIndex {
    std::size_t head = 0;
    std::size_t row_block = 0;
    std::size_t col_block = 0;
};

std::size_t token_block_count(const LinearScoreConfig& config) {
    if (config.sequence_length == 0 ||
        config.sequence_length % config.block_dim != 0) {
        throw std::invalid_argument("linear_score requires sequence_length divisible by block_dim");
    }
    return config.sequence_length / config.block_dim;
}

std::size_t real_block_count(const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    return config.num_heads * token_blocks * token_blocks;
}

std::size_t complex_block_count(const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    return config.num_heads * ((token_blocks + 1) / 2) * token_blocks;
}

std::size_t real_block_index(const LinearScoreConfig& config,
                             std::size_t head,
                             std::size_t row_block,
                             std::size_t col_block) {
    const std::size_t token_blocks = token_block_count(config);
    return (head * token_blocks + row_block) * token_blocks + col_block;
}

std::vector<KqBlockTilingIndex> make_kq_block_tiling_indices(
    const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    std::vector<KqBlockTilingIndex> indices;
    indices.reserve(real_block_count(config));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_block = 0; row_block < token_blocks; ++row_block) {
            for (std::size_t col_block = 0; col_block < token_blocks; ++col_block) {
                indices.push_back({head, row_block, col_block});
            }
        }
    }
    return indices;
}

void make_kq_block_batches(const HostMatrix& q_transposed,
                           const HostMatrix& k_transposed,
                           const LinearScoreConfig& config,
                           std::vector<HostMatrix>& left_blocks,
                           std::vector<HostMatrix>& right_blocks) {
    const auto indices = make_kq_block_tiling_indices(config);
    left_blocks.clear();
    right_blocks.clear();
    left_blocks.reserve(indices.size());
    right_blocks.reserve(indices.size());
    for (const auto& index : indices) {
        const std::size_t head_base = index.head * config.head_dim;
        HostMatrix left(config.block_dim, std::vector<double>(config.block_dim, 0.0));
        HostMatrix right(config.block_dim, std::vector<double>(config.block_dim, 0.0));
        for (std::size_t i = 0; i < config.block_dim; ++i) {
            const std::size_t key_token = index.row_block * config.block_dim + i;
            for (std::size_t h = 0; h < config.block_dim; ++h) {
                left[i][h] = k_transposed[head_base + h][key_token];
            }
        }
        for (std::size_t h = 0; h < config.block_dim; ++h) {
            for (std::size_t j = 0; j < config.block_dim; ++j) {
                const std::size_t query_token = index.col_block * config.block_dim + j;
                right[h][j] = q_transposed[head_base + h][query_token];
            }
        }
        left_blocks.push_back(std::move(left));
        right_blocks.push_back(std::move(right));
    }
}

ComplexMatrix combine_real_imag_blocks(const HostMatrix& real_block,
                                       const HostMatrix& imag_block,
                                       std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim, "complex real block");
    validate_matrix_shape(imag_block, matrix_dim, matrix_dim, "complex imag block");
    ComplexMatrix result(
        matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], imag_block[row][col]};
        }
    }
    return result;
}

ComplexMatrix real_block_to_complex(const HostMatrix& real_block,
                                    std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim, "complex source block");
    ComplexMatrix result(
        matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], 0.0};
        }
    }
    return result;
}

ComplexMatrix transpose_complex_matrix(const ComplexMatrix& matrix) {
    const std::size_t rows = complex_row_count(matrix);
    const std::size_t cols = complex_col_count(matrix);
    ComplexMatrix result(cols, std::vector<std::complex<double>>(rows, {0.0, 0.0}));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::vector<ComplexMatrix> transpose_complex_block_batch(
    const std::vector<ComplexMatrix>& blocks) {
    std::vector<ComplexMatrix> result;
    result.reserve(blocks.size());
    for (const auto& block : blocks) {
        result.push_back(transpose_complex_matrix(block));
    }
    return result;
}

void make_kq_complex_block_batches(const std::vector<HostMatrix>& left_blocks,
                                   const std::vector<HostMatrix>& right_blocks,
                                   const LinearScoreConfig& config,
                                   std::vector<ComplexMatrix>& left_complex,
                                   std::vector<ComplexMatrix>& right_complex) {
    if (left_blocks.size() != real_block_count(config) ||
        right_blocks.size() != real_block_count(config)) {
        throw std::invalid_argument("QK real block count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    left_complex.clear();
    right_complex.clear();
    left_complex.reserve(complex_block_count(config));
    right_complex.reserve(complex_block_count(config));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_pair = 0; row_pair < (token_blocks + 1) / 2; ++row_pair) {
            const std::size_t row_even = 2 * row_pair;
            const std::size_t row_odd = row_even + 1;
            for (std::size_t col_block = 0; col_block < token_blocks; ++col_block) {
                const std::size_t even_index =
                    real_block_index(config, head, row_even, col_block);
                const HostMatrix zero_block(
                    config.block_dim, std::vector<double>(config.block_dim, 0.0));
                const HostMatrix& imag_block =
                    row_odd < token_blocks
                        ? left_blocks[real_block_index(config, head, row_odd, col_block)]
                        : zero_block;
                left_complex.push_back(combine_real_imag_blocks(
                    left_blocks[even_index], imag_block, config.block_dim));
                right_complex.push_back(real_block_to_complex(
                    right_blocks[even_index], config.block_dim));
            }
        }
    }
}

std::vector<HostMatrix> split_kq_complex_products(
    const std::vector<ComplexMatrix>& complex_blocks,
    const LinearScoreConfig& config) {
    if (complex_blocks.size() != complex_block_count(config)) {
        throw std::invalid_argument("QK complex product count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    std::vector<HostMatrix> real_blocks(
        real_block_count(config),
        HostMatrix(config.block_dim, std::vector<double>(config.block_dim, 0.0)));
    std::size_t complex_index = 0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_pair = 0; row_pair < (token_blocks + 1) / 2; ++row_pair) {
            const std::size_t row_even = 2 * row_pair;
            const std::size_t row_odd = row_even + 1;
            for (std::size_t col_block = 0; col_block < token_blocks; ++col_block) {
                const ComplexMatrix& src = complex_blocks[complex_index++];
                validate_complex_matrix_shape(src, config.block_dim, config.block_dim,
                                              "QK complex product block");
                HostMatrix& even_dst =
                    real_blocks[real_block_index(config, head, row_even, col_block)];
                HostMatrix* odd_dst =
                    row_odd < token_blocks
                        ? &real_blocks[real_block_index(config, head, row_odd, col_block)]
                        : nullptr;
                for (std::size_t row = 0; row < config.block_dim; ++row) {
                    for (std::size_t col = 0; col < config.block_dim; ++col) {
                        even_dst[row][col] = src[row][col].real();
                        if (odd_dst) {
                            (*odd_dst)[row][col] = src[row][col].imag();
                        }
                    }
                }
            }
        }
    }
    return real_blocks;
}

std::vector<HostMatrix> reassemble_scores(const std::vector<HostMatrix>& blocks,
                                          const LinearScoreConfig& config) {
    if (blocks.size() != real_block_count(config)) {
        throw std::invalid_argument("QK score reassemble block count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    std::vector<HostMatrix> scores(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_block = 0; row_block < token_blocks; ++row_block) {
            for (std::size_t col_block = 0; col_block < token_blocks; ++col_block) {
                const HostMatrix& src =
                    blocks[real_block_index(config, head, row_block, col_block)];
                for (std::size_t row = 0; row < config.block_dim; ++row) {
                    for (std::size_t col = 0; col < config.block_dim; ++col) {
                        scores[head][row_block * config.block_dim + row]
                                    [col_block * config.block_dim + col] =
                            src[row][col];
                    }
                }
            }
        }
    }
    return scores;
}

std::vector<ComplexMatrix> slice_complex_blocks(
    const std::vector<ComplexMatrix>& blocks,
    std::size_t offset,
    std::size_t count) {
    if (offset + count > blocks.size()) {
        throw std::invalid_argument("complex block slice out of range");
    }
    return std::vector<ComplexMatrix>(
        blocks.begin() + static_cast<std::ptrdiff_t>(offset),
        blocks.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

void validate_score_config(const LinearScoreConfig& config) {
    const bool bert_large =
        config.hidden_size == kBertLargeHiddenSize &&
        config.num_heads == kBertLargeHeads &&
        config.head_dim == kBertLargeHeadDim;
    const bool bert_base =
        config.hidden_size == kBertBaseHiddenSize &&
        config.num_heads == kBertBaseHeads &&
        config.head_dim == kBertBaseHeadDim;
    if ((!bert_large && !bert_base) ||
        config.block_dim != kSincBlockDim) {
        throw std::invalid_argument("linear_score supports BERT-large 16x64 or BERT-base 12x64 heads");
    }
    if (!is_supported_sinc_ckks_params(config)) {
        throw std::invalid_argument(
            "linear_score requires one of CKKS {N=8192,{60,40,60},scale=2^40}, "
            "{N=4096,{39,30,39},scale=2^30}, or {N=4096,{38,32,38},scale=2^32}");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument("linear_score supports sequence length 64, 128, or 256");
    }
    if (config.num_heads * config.head_dim != config.hidden_size) {
        throw std::invalid_argument("linear_score head layout does not match hidden size");
    }
    (void)complex_block_count(config);
}

}  // namespace

LinearScoreConfig bert_large_128_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 128;
    return config;
}

LinearScoreConfig bert_large_256_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 256;
    return config;
}

LinearScoreConfig bert_base_64_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    config.num_heads = kBertBaseHeads;
    config.head_dim = kBertBaseHeadDim;
    config.poly_modulus_degree = 4096;
    config.coeff_modulus_bits = {38, 32, 38};
    config.scale_bits = 32;
    return config;
}

LinearScoreConfig bert_base_128_score_config() {
    LinearScoreConfig config = bert_base_64_score_config();
    config.sequence_length = 128;
    return config;
}

seal::SEALContext make_linear_score_context(const LinearScoreConfig& config) {
    validate_score_config(config);
    ckks_matrix::Options options;
    options.poly_modulus_degree = config.poly_modulus_degree;
    options.scale_bits = static_cast<std::uint32_t>(config.scale_bits);
    options.coeff_modulus_bits = config.coeff_modulus_bits;
    return ckks_matrix::make_ckks_context(options);
}

std::vector<std::uint32_t> linear_score_galois_elts(
    const LinearScoreConfig& config) {
    validate_score_config(config);
    return ckks_matrix::rlwe_batch_cmt_galois_elts(
        config.poly_modulus_degree, config.block_dim);
}

void create_linear_score_keys(
    const seal::SEALContext&,
    seal::KeyGenerator& keygen,
    const LinearScoreConfig& config,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys) {
    validate_score_config(config);
    keygen.create_galois_keys(linear_score_galois_elts(config), galois_keys);
    keygen.create_relin_keys(relin_keys);
}

LinearScoreResult run_linear_score(
    const LinearScoreConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    validate_score_config(config);
    validate_mpc_shares(q_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_score Q^T");
    validate_mpc_shares(k_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_score K^T");

    const auto total_start = Clock::now();
    const SincPackingPrecompute precompute =
        make_sinc_packing_precompute(context, config.block_dim);
    const std::size_t slot_capacity = precompute.slot_count;
    if (slot_capacity == 0) {
        throw std::invalid_argument("SinC slot capacity cannot be zero");
    }

    std::vector<HostMatrix> left_blocks_p0;
    std::vector<HostMatrix> right_blocks_p0;
    std::vector<HostMatrix> left_blocks_p1;
    std::vector<HostMatrix> right_blocks_p1;
    make_kq_block_batches(q_transposed_shares.p0, k_transposed_shares.p0,
                          config, left_blocks_p0, right_blocks_p0);
    make_kq_block_batches(q_transposed_shares.p1, k_transposed_shares.p1,
                          config, left_blocks_p1, right_blocks_p1);

    std::vector<ComplexMatrix> left_complex_p0;
    std::vector<ComplexMatrix> right_complex_p0;
    std::vector<ComplexMatrix> left_complex_p1;
    std::vector<ComplexMatrix> right_complex_p1;
    make_kq_complex_block_batches(left_blocks_p0, right_blocks_p0, config,
                                  left_complex_p0, right_complex_p0);
    make_kq_complex_block_batches(left_blocks_p1, right_blocks_p1, config,
                                  left_complex_p1, right_complex_p1);

    if (config.pretranspose_right_mpc) {
        right_complex_p0 = transpose_complex_block_batch(right_complex_p0);
        right_complex_p1 = transpose_complex_block_batch(right_complex_p1);
    }

    LinearScoreResult result;
    std::vector<ComplexMatrix> product_complex_p0;
    std::vector<ComplexMatrix> product_complex_p1;
    product_complex_p0.reserve(complex_block_count(config));
    product_complex_p1.reserve(complex_block_count(config));

    const std::size_t total_complex_blocks = complex_block_count(config);
    for (std::size_t offset = 0; offset < total_complex_blocks; offset += slot_capacity) {
        const std::size_t chunk_count =
            std::min(slot_capacity, total_complex_blocks - offset);
        const auto chunk_start = Clock::now();

        LinearScoreChunkProfile chunk;
        chunk.offset = offset;
        chunk.complex_block_count = chunk_count;

        const auto left_p0 = slice_complex_blocks(left_complex_p0, offset, chunk_count);
        const auto left_p1 = slice_complex_blocks(left_complex_p1, offset, chunk_count);
        const auto right_p0 = slice_complex_blocks(right_complex_p0, offset, chunk_count);
        const auto right_p1 = slice_complex_blocks(right_complex_p1, offset, chunk_count);

        ComplexSincEncryption left_ct = encrypt_complex_sinc_matrix_columns_from_mpc_shares(
            context, public_key, left_p0, left_p1, config.block_dim,
            ckks_scale(config), precompute, config.sinc_pack_column_threads);
        ComplexSincEncryption right_ct = encrypt_complex_sinc_matrix_columns_from_mpc_shares(
            context, public_key, right_p0, right_p1, config.block_dim,
            ckks_scale(config), precompute, config.sinc_pack_column_threads);
        chunk.mpc_to_sinc_left = left_ct.profile;
        chunk.mpc_to_sinc_right = right_ct.profile;
        add_profile(result.mpc_to_sinc, left_ct.profile);
        add_profile(result.mpc_to_sinc, right_ct.profile);

        std::vector<seal::Ciphertext> product_ct;
        if (!(two_party::active_runtime() &&
              two_party::active_runtime()->is_alice())) {
            const auto ccmm_start = Clock::now();
            product_ct =
                config.pretranspose_right_mpc
                    ? ckks_matrix::rlwe_batch_ccmm_right_transposed(
                          context, galois_keys, relin_keys, left_ct.columns,
                          right_ct.columns, config.block_dim, &chunk.ccmm_stats)
                    : ckks_matrix::rlwe_batch_ccmm(
                          context, galois_keys, relin_keys, left_ct.columns,
                          right_ct.columns, config.block_dim, &chunk.ccmm_stats);
            chunk.ccmm_ms = elapsed_ms(ccmm_start);
            result.total_ccmm_ms += chunk.ccmm_ms;
        }

        MpcComplexSincShares product_shares =
            secure_complex_sinc_columns_to_mpc_shares(
                context, secret_key, product_ct, config.block_dim, chunk_count,
                precompute, config.mask_seed ^ (0x9e37ULL + offset));
        chunk.sinc_to_mpc = product_shares.profile;
        add_profile(result.sinc_to_mpc, product_shares.profile);

        product_complex_p0.insert(product_complex_p0.end(),
                                  std::make_move_iterator(product_shares.p0.begin()),
                                  std::make_move_iterator(product_shares.p0.end()));
        product_complex_p1.insert(product_complex_p1.end(),
                                  std::make_move_iterator(product_shares.p1.begin()),
                                  std::make_move_iterator(product_shares.p1.end()));
        result.score_sinc_columns.insert(result.score_sinc_columns.end(),
                                         std::make_move_iterator(product_ct.begin()),
                                         std::make_move_iterator(product_ct.end()));

        chunk.chunk_total_ms = elapsed_ms(chunk_start);
        result.chunks.push_back(std::move(chunk));
    }

    finish_profile(result.mpc_to_sinc);
    finish_profile(result.sinc_to_mpc);
    result.scores.p0 =
        reassemble_scores(split_kq_complex_products(product_complex_p0, config), config);
    result.scores.p1 =
        reassemble_scores(split_kq_complex_products(product_complex_p1, config), config);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

LinearScoreResult run_bert_large_128_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    return run_linear_score(bert_large_128_score_config(), context, public_key,
                            secret_key, galois_keys, relin_keys,
                            q_transposed_shares, k_transposed_shares);
}

LinearScoreResult run_bert_large_256_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    return run_linear_score(bert_large_256_score_config(), context, public_key,
                            secret_key, galois_keys, relin_keys,
                            q_transposed_shares, k_transposed_shares);
}

std::vector<HostMatrix> open_score_shares(const MpcScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("score share head count mismatch");
    }
    std::vector<HostMatrix> opened = shares.p0;
    for (std::size_t head = 0; head < opened.size(); ++head) {
        const std::size_t rows = ckks_matrix::row_count(opened[head]);
        const std::size_t cols = ckks_matrix::col_count(opened[head]);
        validate_matrix_shape(shares.p1[head], rows, cols, "score p1 head");
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                opened[head][row][col] += shares.p1[head][row][col];
            }
        }
    }
    return opened;
}

std::vector<HostMatrix> reference_scores_from_transposed_qk(
    const HostMatrix& q_transposed,
    const HostMatrix& k_transposed,
    const LinearScoreConfig& config) {
    validate_score_config(config);
    validate_matrix_shape(q_transposed, config.hidden_size, config.sequence_length,
                          "reference Q^T");
    validate_matrix_shape(k_transposed, config.hidden_size, config.sequence_length,
                          "reference K^T");
    std::vector<HostMatrix> scores(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        const std::size_t head_base = head * config.head_dim;
        for (std::size_t key = 0; key < config.sequence_length; ++key) {
            for (std::size_t feature = 0; feature < config.head_dim; ++feature) {
                const double k_value = k_transposed[head_base + feature][key];
                if (k_value == 0.0) {
                    continue;
                }
                for (std::size_t query = 0; query < config.sequence_length; ++query) {
                    scores[head][key][query] +=
                        k_value * q_transposed[head_base + feature][query];
                }
            }
        }
    }
    return scores;
}

}  // namespace transformer_ckks::linear
