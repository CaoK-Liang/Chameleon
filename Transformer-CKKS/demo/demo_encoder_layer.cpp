#include "linear/attention_head.hpp"
#include "linear/linear_QKV.hpp"
#include "linear/linear_fc1.hpp"
#include "linear/linear_fc2.hpp"
#include "linear/linear_score.hpp"
#include "linear/multi_head_attention.hpp"
#include "nolinear/gelu_moai.hpp"
#include "nolinear/layernorm_euston.hpp"
#include "nolinear/softmax_euston.hpp"
#include "runtime/sci_bridge.hpp"
#include "runtime/two_party_runtime.hpp"

#include <seal/seal.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = ckks_matrix::HostMatrix;
namespace linear = transformer_ckks::linear;
namespace nolinear = transformer_ckks::nolinear;
namespace runtime = transformer_ckks::runtime;

struct StageSummary {
    std::string name;
    double ms = 0.0;
    std::uint64_t comm_bytes = 0;
};

struct ErrorStats {
    double mse = 0.0;
    double max_abs_error = 0.0;
    std::size_t worst_head = 0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

struct LayerNormCalibrationStats {
    double min_sum_sq = 0.0;
    double avg_sum_sq = 0.0;
    double max_sum_sq = 0.0;
};

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double deterministic_value(std::uint64_t& state, double amplitude) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2001ULL) - 1000;
    return amplitude * static_cast<double>(centered) / 1000.0;
}

double uniform_amplitude_for_std(double stddev) {
    return std::sqrt(3.0) * stddev;
}

HostMatrix make_matrix(std::size_t rows,
                       std::size_t cols,
                       std::uint64_t seed,
                       double amplitude) {
    HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            matrix[r][c] = deterministic_value(seed, amplitude);
        }
    }
    return matrix;
}

linear::MpcMatrixShares make_matrix_shares(const HostMatrix& plain,
                                           std::uint64_t seed,
                                           double mask_amplitude) {
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            shares.p0[r][c] = deterministic_value(seed, mask_amplitude);
            shares.p1[r][c] = plain[r][c] - shares.p0[r][c];
        }
    }
    return shares;
}

linear::MpcMatrixShares add_shares(const linear::MpcMatrixShares& lhs,
                                   const linear::MpcMatrixShares& rhs) {
    const std::size_t rows = ckks_matrix::row_count(lhs.p0);
    const std::size_t cols = ckks_matrix::col_count(lhs.p0);
    if (rows != ckks_matrix::row_count(rhs.p0) ||
        cols != ckks_matrix::col_count(rhs.p0)) {
        throw std::invalid_argument("MPC residual add shape mismatch");
    }
    linear::MpcMatrixShares out = lhs;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out.p0[r][c] += rhs.p0[r][c];
            out.p1[r][c] += rhs.p1[r][c];
        }
    }
    return out;
}

HostMatrix open_shares(const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    HostMatrix opened(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            opened[r][c] = shares.p0[r][c] + shares.p1[r][c];
        }
    }
    return opened;
}

double max_abs_matrix(const HostMatrix& matrix) {
    double max_abs = 0.0;
    for (const auto& row : matrix) {
        for (double value : row) {
            max_abs = std::max(max_abs, std::abs(value));
        }
    }
    return max_abs;
}

double max_abs_scores(const std::vector<HostMatrix>& scores) {
    double max_abs = 0.0;
    for (const auto& head : scores) {
        max_abs = std::max(max_abs, max_abs_matrix(head));
    }
    return max_abs;
}

HostMatrix add_matrices(const HostMatrix& lhs, const HostMatrix& rhs) {
    const std::size_t rows = ckks_matrix::row_count(lhs);
    const std::size_t cols = ckks_matrix::col_count(lhs);
    if (rows != ckks_matrix::row_count(rhs) ||
        cols != ckks_matrix::col_count(rhs)) {
        throw std::invalid_argument("plaintext residual add shape mismatch");
    }
    HostMatrix out(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[r][c] = lhs[r][c] + rhs[r][c];
        }
    }
    return out;
}

LayerNormCalibrationStats layernorm_sum_sq_stats(
    const HostMatrix& input,
    const nolinear::EustonLayerNormConfig& config) {
    const std::size_t rows = ckks_matrix::row_count(input);
    const std::size_t cols = ckks_matrix::col_count(input);
    if (rows != config.hidden_size || cols != config.sequence_length) {
        throw std::invalid_argument("LayerNorm calibration input shape mismatch");
    }
    LayerNormCalibrationStats stats;
    stats.min_sum_sq = std::numeric_limits<double>::infinity();
    long double total = 0.0L;
    for (std::size_t token = 0; token < cols; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < rows; ++feature) {
            mean += input[feature][token];
        }
        mean /= static_cast<double>(rows);
        long double sum_sq = 0.0L;
        for (std::size_t feature = 0; feature < rows; ++feature) {
            const double centered = input[feature][token] - mean;
            sum_sq += static_cast<long double>(centered) * centered;
        }
        const double value = static_cast<double>(sum_sq);
        stats.min_sum_sq = std::min(stats.min_sum_sq, value);
        stats.max_sum_sq = std::max(stats.max_sum_sq, value);
        total += sum_sq;
    }
    stats.avg_sum_sq = static_cast<double>(total / static_cast<long double>(cols));
    return stats;
}

HostMatrix multiply_left_plain(const HostMatrix& left,
                               const HostMatrix& right) {
    const std::size_t rows = ckks_matrix::row_count(left);
    const std::size_t shared = ckks_matrix::col_count(left);
    const std::size_t cols = ckks_matrix::col_count(right);
    if (shared != ckks_matrix::row_count(right)) {
        throw std::invalid_argument("plaintext matmul shape mismatch");
    }
    HostMatrix out(rows, std::vector<double>(cols, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(rows); ++r) {
        for (std::size_t k = 0; k < shared; ++k) {
            const double lhs = left[static_cast<std::size_t>(r)][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t c = 0; c < cols; ++c) {
                out[static_cast<std::size_t>(r)][c] += lhs * right[k][c];
            }
        }
    }
    return out;
}

ErrorStats compare_matrices(const HostMatrix& actual,
                            const HostMatrix& expected) {
    const std::size_t rows = ckks_matrix::row_count(actual);
    const std::size_t cols = ckks_matrix::col_count(actual);
    if (rows != ckks_matrix::row_count(expected) ||
        cols != ckks_matrix::col_count(expected)) {
        throw std::invalid_argument("MSE comparison shape mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double diff = actual[r][c] - expected[r][c];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) * diff;
            if (abs_diff > stats.max_abs_error) {
                stats.max_abs_error = abs_diff;
                stats.worst_row = r;
                stats.worst_col = c;
                stats.worst_actual = actual[r][c];
                stats.worst_expected = expected[r][c];
            }
        }
    }
    stats.mse = static_cast<double>(
        squared / static_cast<long double>(rows * cols));
    return stats;
}

ErrorStats compare_score_matrices(
    const std::vector<HostMatrix>& actual,
    const std::vector<HostMatrix>& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("score MSE comparison head count mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    std::size_t count = 0;
    for (std::size_t h = 0; h < actual.size(); ++h) {
        const std::size_t rows = ckks_matrix::row_count(actual[h]);
        const std::size_t cols = ckks_matrix::col_count(actual[h]);
        if (rows != ckks_matrix::row_count(expected[h]) ||
            cols != ckks_matrix::col_count(expected[h])) {
            throw std::invalid_argument("score MSE comparison shape mismatch");
        }
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const double diff = actual[h][r][c] - expected[h][r][c];
                const double abs_diff = std::abs(diff);
                squared += static_cast<long double>(diff) * diff;
                ++count;
                if (abs_diff > stats.max_abs_error) {
                    stats.max_abs_error = abs_diff;
                    stats.worst_head = h;
                    stats.worst_row = r;
                    stats.worst_col = c;
                    stats.worst_actual = actual[h][r][c];
                    stats.worst_expected = expected[h][r][c];
                }
            }
        }
    }
    stats.mse = static_cast<double>(
        squared / static_cast<long double>(count));
    return stats;
}

std::string arg_value(int argc,
                      char** argv,
                      const std::string& prefix,
                      const std::string& fallback) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind(prefix, 0) == 0) {
            return arg.substr(prefix.size());
        }
    }
    return fallback;
}

bool has_arg(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

int parse_positive_thread_arg(int argc,
                              char** argv,
                              const std::string& prefix,
                              const std::string& fallback,
                              int max_allowed,
                              const char* label) {
    const int value = std::stoi(arg_value(argc, argv, prefix, fallback));
    if (value < 1) {
        throw std::invalid_argument(std::string(label) + " must be positive");
    }
    return std::min(value, max_allowed);
}

std::string modulus_bits_to_string(const std::vector<int>& bits) {
    std::string out = "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            out += ",";
        }
        out += std::to_string(bits[i]);
    }
    out += "}";
    return out;
}

void apply_score_attention_sinc_variant(
    const std::string& variant,
    linear::LinearScoreConfig& score_config,
    linear::AttentionHeadConfig& attention_config) {
    if (variant == "8192" || variant == "original" || variant == "default") {
        score_config.poly_modulus_degree = 8192;
        score_config.coeff_modulus_bits = {60, 40, 60};
        score_config.scale_bits = 40;
        attention_config.poly_modulus_degree = 8192;
        attention_config.coeff_modulus_bits = {60, 40, 60};
        attention_config.scale_bits = 40;
        return;
    }
    if (variant == "4096_30") {
        score_config.poly_modulus_degree = 4096;
        score_config.coeff_modulus_bits = {39, 30, 39};
        score_config.scale_bits = 30;
        attention_config.poly_modulus_degree = 4096;
        attention_config.coeff_modulus_bits = {39, 30, 39};
        attention_config.scale_bits = 30;
        return;
    }
    if (variant == "4096_32") {
        score_config.poly_modulus_degree = 4096;
        score_config.coeff_modulus_bits = {38, 32, 38};
        score_config.scale_bits = 32;
        attention_config.poly_modulus_degree = 4096;
        attention_config.coeff_modulus_bits = {38, 32, 38};
        attention_config.scale_bits = 32;
        return;
    }
    throw std::invalid_argument(
        "--score-sinc-variant must be one of 8192, 4096_30, or 4096_32");
}

std::uint64_t qkv_comm(const linear::LinearQkvResult& result) {
    if (result.stack_fused) {
        return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
               result.stack_profile.output_rlwe_to_mpc.total_comm_bytes;
    }
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.q_profile.output_rlwe_to_mpc.total_comm_bytes +
           result.k_profile.output_rlwe_to_mpc.total_comm_bytes +
           result.v_profile.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t linear_score_comm(const linear::LinearScoreResult& result) {
    return result.mpc_to_sinc.total_comm_bytes +
           result.sinc_to_mpc.total_comm_bytes;
}

std::uint64_t softmax_comm(const nolinear::EustonSoftmaxResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_exp.online_comm_bytes +
           result.he_rotation_sum.online_comm_bytes +
           result.he_inverse.online_comm_bytes +
           result.he_normalize.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t attention_head_comm(const linear::AttentionHeadResult& result) {
    return result.mpc_to_sinc.total_comm_bytes +
           result.sinc_to_mpc.total_comm_bytes;
}

std::uint64_t multi_head_comm(const linear::MultiHeadAttentionResult& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t layernorm_comm(const nolinear::EustonLayerNormResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_center.online_comm_bytes +
           result.he_square_sum.online_comm_bytes +
           result.he_sqrt.online_comm_bytes +
           result.he_inverse.online_comm_bytes +
           result.he_normalize.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t fc1_comm(const linear::LinearFc1Result& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t gelu_comm(const nolinear::MoaiGeluResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_polynomial.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t fc2_comm(const linear::LinearFc2Result& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

void print_stage(const StageSummary& stage) {
    std::cout << std::left << std::setw(34) << stage.name
              << " time_ms=" << std::right << std::setw(12)
              << std::fixed << std::setprecision(3) << stage.ms
              << " comm_MB=" << std::setw(10)
              << bytes_to_mb(stage.comm_bytes) << '\n';
}

void print_conversion_detail(const std::string& prefix,
                             const linear::ConversionProfile& profile) {
    std::cout << "  " << std::left << std::setw(30) << prefix
              << " time_ms=" << std::right << std::setw(10)
              << std::fixed << std::setprecision(3) << profile.total_ms
              << " comm_MB=" << std::setw(9)
              << bytes_to_mb(profile.total_comm_bytes) << '\n';
}

void print_matrix_error(const std::string& name, const ErrorStats& stats) {
    std::cout << std::left << std::setw(34) << name
              << std::scientific << std::setprecision(6)
              << " mse=" << stats.mse
              << " max_abs_error=" << stats.max_abs_error
              << " worst=(" << stats.worst_row << ','
              << stats.worst_col << ")"
              << " actual=" << stats.worst_actual
              << " expected=" << stats.worst_expected
              << '\n';
}

void print_score_error(const std::string& name, const ErrorStats& stats) {
    std::cout << std::left << std::setw(34) << name
              << std::scientific << std::setprecision(6)
              << " mse=" << stats.mse
              << " max_abs_error=" << stats.max_abs_error
              << " worst=(head " << stats.worst_head << ','
              << stats.worst_row << ',' << stats.worst_col << ")"
              << " actual=" << stats.worst_actual
              << " expected=" << stats.worst_expected
              << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t seq =
            static_cast<std::size_t>(std::stoull(arg_value(argc, argv, "--seq=", "128")));
        if (model == "bert-base") {
            if (seq != 64 && seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_layer supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_layer supports bert-large --seq=128 with softmax_euston");
            }
        } else {
            throw std::invalid_argument(
                "--model must be bert-large or bert-base");
        }
        const std::string legacy_threads =
            arg_value(argc, argv, "--threads=", "");
        const int he_threads = parse_positive_thread_arg(
            argc, argv, "--he-threads=",
            legacy_threads.empty() ? "64" : legacy_threads,
            64, "HE threads");
        const int mpc_threads = parse_positive_thread_arg(
            argc, argv, "--mpc-threads=",
            legacy_threads.empty() ? "32" : legacy_threads,
            32, "MPC threads");
        const bool verbose = has_arg(argc, argv, "--verbose");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        runtime::ScopedActiveRuntime active_runtime(two_party.get());
        const bool qkv_stack_fusion =
            !has_arg(argc, argv, "--no-qkv-stack-fusion");
        const bool qkv_parallel =
            !qkv_stack_fusion && !two_party &&
            has_arg(argc, argv, "--parallel-qkv") &&
            !has_arg(argc, argv, "--no-parallel-qkv");
        const int qkv_projection_threads = parse_positive_thread_arg(
            argc, argv, "--qkv-projection-threads=",
            std::to_string(qkv_parallel
                ? std::max(1, he_threads / 3)
                : he_threads),
            he_threads, "QKV projection threads");
#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(he_threads);
        omp_set_max_active_levels(2);
#endif

        linear::LinearQkvConfig qkv_config;
        linear::LinearScoreConfig score_config;
        nolinear::EustonSoftmaxConfig softmax_config;
        linear::AttentionHeadConfig attention_config;
        linear::MultiHeadAttentionConfig mha_config;
        nolinear::EustonLayerNormConfig layernorm_config;
        linear::LinearFc1Config fc1_config;
        nolinear::MoaiGeluConfig gelu_config;
        linear::LinearFc2Config fc2_config;

        if (model == "bert-base") {
            if (seq == 64) {
                qkv_config = linear::bert_base_64_config();
                score_config = linear::bert_base_64_score_config();
                softmax_config = nolinear::bert_base_64_euston_softmax_config();
                attention_config = linear::bert_base_64_attention_head_config();
                mha_config = linear::bert_base_64_multi_head_attention_config();
                layernorm_config = nolinear::bert_base_64_euston_layernorm_config();
                fc1_config = linear::bert_base_64_linear_fc1_config();
                gelu_config = nolinear::bert_base_64_moai_gelu_config();
                fc2_config = linear::bert_base_64_linear_fc2_config();
            } else {
                qkv_config = linear::bert_base_128_config();
                score_config = linear::bert_base_128_score_config();
                softmax_config = nolinear::bert_base_128_euston_softmax_config();
                attention_config = linear::bert_base_128_attention_head_config();
                mha_config = linear::bert_base_128_multi_head_attention_config();
                layernorm_config = nolinear::bert_base_128_euston_layernorm_config();
                fc1_config = linear::bert_base_128_linear_fc1_config();
                gelu_config = nolinear::bert_base_128_moai_gelu_config();
                fc2_config = linear::bert_base_128_linear_fc2_config();
            }
        } else {
            qkv_config = linear::bert_large_128_config();
            score_config = linear::bert_large_128_score_config();
            softmax_config = nolinear::bert_large_128_euston_softmax_config();
            attention_config = linear::bert_large_128_attention_head_config();
            mha_config = linear::bert_large_128_multi_head_attention_config();
            layernorm_config = nolinear::bert_large_128_euston_layernorm_config();
            fc1_config = linear::bert_large_128_linear_fc1_config();
            gelu_config = nolinear::bert_large_128_moai_gelu_config();
            fc2_config = linear::bert_large_128_linear_fc2_config();
        }

        qkv_config.branch_threads = qkv_projection_threads;
        qkv_config.branch_openmp = qkv_projection_threads > 1;
        qkv_config.parallel_projections = qkv_parallel;
        qkv_config.stack_fusion = qkv_stack_fusion;

        score_config.sinc_pack_column_threads = mpc_threads;
        const std::string score_sinc_variant =
            arg_value(argc, argv, "--score-sinc-variant=", "4096_32");

        softmax_config.he_threads = he_threads;
        softmax_config.mpc_threads = mpc_threads;
        softmax_config.attention_score_scale = 1.0 / std::sqrt(
            static_cast<double>(score_config.head_dim));
        softmax_config.public_exp_shift = 4.0;

        attention_config.sinc_pack_column_threads = mpc_threads;
        apply_score_attention_sinc_variant(
            score_sinc_variant, score_config, attention_config);

        mha_config.branch_threads = he_threads;
        mha_config.branch_openmp = he_threads > 1;

        layernorm_config.he_threads = he_threads;
        layernorm_config.mpc_threads = mpc_threads;

        fc1_config.branch_threads = he_threads;
        fc1_config.branch_openmp = he_threads > 1;

        gelu_config.he_threads = he_threads;
        gelu_config.mpc_threads = mpc_threads;

        fc2_config.branch_threads = he_threads;
        fc2_config.branch_openmp = he_threads > 1;

        std::cout << "demo_encoder_layer: model=" << model
                  << " seq=" << seq
                  << " hidden=" << qkv_config.hidden_size
                  << " intermediate=" << fc1_config.intermediate_size
                  << " heads=" << score_config.num_heads
                  << " he_threads=" << he_threads
                  << " mpc_threads=" << mpc_threads
                  << " qkv_stack_fusion="
                  << (qkv_stack_fusion ? "true" : "false")
                  << " qkv_parallel=" << (qkv_parallel ? "true" : "false")
                  << " qkv_projection_threads=" << qkv_projection_threads
                  << " softmax=softmax_euston_mpc"
                  << " score_sinc_variant=" << score_sinc_variant
                  << " two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << " patched_seal="
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
                  << "true"
#else
                  << "false"
#endif
                  << '\n';
        std::cout << "score/attention SinC CKKS: N="
                  << score_config.poly_modulus_degree
                  << " coeff_modulus_bits="
                  << modulus_bits_to_string(score_config.coeff_modulus_bits)
                  << " scale=2^" << score_config.scale_bits << '\n';

        const auto setup_start = Clock::now();
        seal::SEALContext qkv_context = linear::make_linear_qkv_context(qkv_config);
        seal::KeyGenerator qkv_keygen(qkv_context);
        seal::SecretKey qkv_secret_key = qkv_keygen.secret_key();
        seal::PublicKey qkv_public_key;
        qkv_keygen.create_public_key(qkv_public_key);
        auto qkv_modpack_keys =
            linear::create_linear_qkv_modpack_keys(
                qkv_context, qkv_secret_key, qkv_config);
        runtime::sync_seal_object_from_alice(two_party.get(), qkv_context,
                                             qkv_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), qkv_context,
                                             qkv_modpack_keys);

        seal::SEALContext score_context =
            linear::make_linear_score_context(score_config);
        seal::KeyGenerator score_keygen(score_context);
        seal::SecretKey score_secret_key = score_keygen.secret_key();
        seal::PublicKey score_public_key;
        score_keygen.create_public_key(score_public_key);
        seal::GaloisKeys score_galois_keys;
        seal::RelinKeys score_relin_keys;
        linear::create_linear_score_keys(score_context, score_keygen,
                                         score_config, score_galois_keys,
                                         score_relin_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), score_context,
                                             score_relin_keys);

        seal::SEALContext softmax_context =
            nolinear::make_euston_softmax_context(softmax_config);
        seal::KeyGenerator softmax_keygen(softmax_context);
        seal::SecretKey softmax_secret_key = softmax_keygen.secret_key();
        seal::PublicKey softmax_public_key;
        softmax_keygen.create_public_key(softmax_public_key);
        seal::GaloisKeys softmax_galois_keys;
        seal::RelinKeys softmax_relin_keys;
        nolinear::create_euston_softmax_keys(
            softmax_context, softmax_keygen, softmax_galois_keys,
            softmax_relin_keys, softmax_config);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), softmax_context,
                                             softmax_relin_keys);

        seal::SEALContext attention_context =
            linear::make_attention_head_context(attention_config);
        seal::KeyGenerator attention_keygen(attention_context);
        seal::SecretKey attention_secret_key = attention_keygen.secret_key();
        seal::PublicKey attention_public_key;
        attention_keygen.create_public_key(attention_public_key);
        seal::GaloisKeys attention_galois_keys;
        seal::RelinKeys attention_relin_keys;
        linear::create_attention_head_keys(attention_context, attention_keygen,
                                           attention_config, attention_galois_keys,
                                           attention_relin_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), attention_context,
                                             attention_relin_keys);

        seal::SEALContext mha_context =
            linear::make_multi_head_attention_context(mha_config);
        seal::KeyGenerator mha_keygen(mha_context);
        seal::SecretKey mha_secret_key = mha_keygen.secret_key();
        seal::PublicKey mha_public_key;
        mha_keygen.create_public_key(mha_public_key);
        auto mha_modpack_keys =
            linear::create_multi_head_attention_modpack_keys(
                mha_context, mha_secret_key, mha_config);
        runtime::sync_seal_object_from_alice(two_party.get(), mha_context,
                                             mha_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), mha_context,
                                             mha_modpack_keys);

        seal::SEALContext layernorm_context =
            nolinear::make_euston_layernorm_context(layernorm_config);
        seal::KeyGenerator layernorm_keygen(layernorm_context);
        seal::SecretKey layernorm_secret_key = layernorm_keygen.secret_key();
        seal::PublicKey layernorm_public_key;
        layernorm_keygen.create_public_key(layernorm_public_key);
        seal::GaloisKeys layernorm_galois_keys;
        seal::RelinKeys layernorm_relin_keys;
        nolinear::create_euston_layernorm_keys(
            layernorm_context, layernorm_keygen, layernorm_galois_keys,
            layernorm_relin_keys, layernorm_config);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), layernorm_context,
                                             layernorm_relin_keys);

        seal::SEALContext fc1_context =
            linear::make_linear_fc1_context(fc1_config);
        seal::KeyGenerator fc1_keygen(fc1_context);
        seal::SecretKey fc1_secret_key = fc1_keygen.secret_key();
        seal::PublicKey fc1_public_key;
        fc1_keygen.create_public_key(fc1_public_key);
        auto fc1_modpack_keys =
            linear::create_linear_fc1_modpack_keys(
                fc1_context, fc1_secret_key, fc1_config);
        runtime::sync_seal_object_from_alice(two_party.get(), fc1_context,
                                             fc1_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), fc1_context,
                                             fc1_modpack_keys);

        seal::SEALContext gelu_context =
            nolinear::make_moai_gelu_context(gelu_config);
        seal::KeyGenerator gelu_keygen(gelu_context);
        seal::SecretKey gelu_secret_key = gelu_keygen.secret_key();
        seal::PublicKey gelu_public_key;
        gelu_keygen.create_public_key(gelu_public_key);
        seal::GaloisKeys gelu_galois_keys;
        seal::RelinKeys gelu_relin_keys;
        nolinear::create_moai_gelu_keys(gelu_context, gelu_keygen,
                                        gelu_galois_keys, gelu_relin_keys,
                                        gelu_config);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), gelu_context,
                                             gelu_relin_keys);

        seal::SEALContext fc2_context =
            linear::make_linear_fc2_context(fc2_config);
        seal::KeyGenerator fc2_keygen(fc2_context);
        seal::SecretKey fc2_secret_key = fc2_keygen.secret_key();
        seal::PublicKey fc2_public_key;
        fc2_keygen.create_public_key(fc2_public_key);
        auto fc2_modpack_keys =
            linear::create_linear_fc2_modpack_keys(
                fc2_context, fc2_secret_key, fc2_config);
        runtime::sync_seal_object_from_alice(two_party.get(), fc2_context,
                                             fc2_public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), fc2_context,
                                             fc2_modpack_keys);
        if (two_party) {
            runtime::warmup_sci_bridge_runtime();
        }

        const double setup_ms = elapsed_ms(setup_start);

        const double hidden_state_std =
            std::stod(arg_value(argc, argv, "--hidden-std=", "1.0"));
        const double linear_weight_std =
            std::stod(arg_value(argc, argv, "--weight-std=", "0.02"));
        const double mpc_share_mask_std =
            std::stod(arg_value(argc, argv, "--share-mask-std=", "1.0"));
        const double hidden_amplitude =
            uniform_amplitude_for_std(hidden_state_std);
        const double weight_amplitude =
            uniform_amplitude_for_std(linear_weight_std);
        const double share_mask_amplitude =
            uniform_amplitude_for_std(mpc_share_mask_std);
        std::cout << std::fixed << std::setprecision(6)
                  << "randomization: hidden_std~" << hidden_state_std
                  << " uniform_amplitude=" << hidden_amplitude
                  << " weight_std~" << linear_weight_std
                  << " uniform_amplitude=" << weight_amplitude
                  << " share_mask_std~" << mpc_share_mask_std
                  << " uniform_amplitude=" << share_mask_amplitude
                  << std::defaultfloat << '\n';

        const HostMatrix input_transposed =
            make_matrix(qkv_config.hidden_size, qkv_config.sequence_length,
                        0x494e505554313238ULL, hidden_amplitude);
        linear::MpcMatrixShares input_shares =
            make_matrix_shares(input_transposed, 0x494e5055544d5043ULL,
                               share_mask_amplitude);
        if (two_party) {
            input_shares =
                runtime::keep_local_matrix_share(input_shares, two_party->party());
        }

        linear::LinearQkvWeights qkv_weights{
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x51574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x4b574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x56574549474854ULL, weight_amplitude)};
        const HostMatrix mha_weight_transposed =
            make_matrix(mha_config.hidden_size, mha_config.hidden_size,
                        0x4f574549474854ULL, weight_amplitude);
        const HostMatrix fc1_weight_transposed =
            make_matrix(fc1_config.intermediate_size, fc1_config.hidden_size,
                        0x4643315745494748ULL, weight_amplitude);
        const HostMatrix fc2_weight_transposed =
            make_matrix(fc2_config.hidden_size, fc2_config.intermediate_size,
                        0x4643325745494748ULL, weight_amplitude);

        const auto reference_start = Clock::now();
        const HostMatrix q_reference =
            multiply_left_plain(qkv_weights.q_transposed, input_transposed);
        const HostMatrix k_reference =
            multiply_left_plain(qkv_weights.k_transposed, input_transposed);
        const HostMatrix v_reference =
            multiply_left_plain(qkv_weights.v_transposed, input_transposed);
        const std::vector<HostMatrix> score_reference =
            linear::reference_scores_from_transposed_qk(
                q_reference, k_reference, score_config);
        const std::vector<HostMatrix> softmax_reference =
            nolinear::reference_euston_softmax(
                score_reference, softmax_config);
        const HostMatrix attention_reference =
            linear::reference_attention_head_from_transposed_softmax_v(
                softmax_reference, v_reference, attention_config);
        const HostMatrix mha_reference =
            linear::reference_multi_head_attention_from_transposed(
                mha_weight_transposed, attention_reference, mha_config);
        const HostMatrix attn_residual_reference =
            add_matrices(input_transposed, mha_reference);

        nolinear::EustonLayerNormConfig layernorm1_config = layernorm_config;
        nolinear::EustonLayerNormConfig layernorm2_config = layernorm_config;
        const LayerNormCalibrationStats layernorm1_calibration =
            layernorm_sum_sq_stats(attn_residual_reference, layernorm1_config);
        layernorm1_config.calibration_sum_sq =
            layernorm1_calibration.avg_sum_sq;

        const HostMatrix layernorm1_reference =
            nolinear::reference_euston_layernorm(
                attn_residual_reference, layernorm1_config);
        const HostMatrix layernorm1_approx_reference =
            nolinear::reference_euston_layernorm_approx(
                attn_residual_reference, layernorm1_config);
        const HostMatrix fc1_reference =
            linear::reference_linear_fc1_from_transposed(
                fc1_weight_transposed, layernorm1_reference, fc1_config);
        const HostMatrix gelu_reference =
            nolinear::reference_moai_gelu_polynomial(
                fc1_reference, gelu_config);
        const HostMatrix fc2_reference =
            linear::reference_linear_fc2_from_transposed(
                fc2_weight_transposed, gelu_reference, fc2_config);
        const HostMatrix ffn_residual_reference =
            add_matrices(layernorm1_reference, fc2_reference);
        const LayerNormCalibrationStats layernorm2_calibration =
            layernorm_sum_sq_stats(ffn_residual_reference, layernorm2_config);
        layernorm2_config.calibration_sum_sq =
            layernorm2_calibration.avg_sum_sq;
        const HostMatrix layernorm2_reference =
            nolinear::reference_euston_layernorm(
                ffn_residual_reference, layernorm2_config);
        const HostMatrix layernorm2_approx_reference =
            nolinear::reference_euston_layernorm_approx(
                ffn_residual_reference, layernorm2_config);
        const double reference_ms = elapsed_ms(reference_start);

        std::cout << std::scientific << std::setprecision(6)
                  << "LayerNorm calibration_sum_sq: LN1="
                  << layernorm1_config.calibration_sum_sq
                  << " LN2=" << layernorm2_config.calibration_sum_sq
                  << std::defaultfloat << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "LayerNorm sum_sq range: LN1 min/avg/max="
                  << layernorm1_calibration.min_sum_sq << " / "
                  << layernorm1_calibration.avg_sum_sq << " / "
                  << layernorm1_calibration.max_sum_sq
                  << " LN2 min/avg/max="
                  << layernorm2_calibration.min_sum_sq << " / "
                  << layernorm2_calibration.avg_sum_sq << " / "
                  << layernorm2_calibration.max_sum_sq
                  << std::defaultfloat << '\n';

        std::vector<StageSummary> stages;
        const auto total_start = Clock::now();

        if (verbose) {
            std::cerr << "[encoder] QKV\n";
        }
        linear::LinearQkvResult qkv = linear::run_linear_qkv(
            qkv_config, qkv_context, qkv_public_key, qkv_secret_key,
            qkv_modpack_keys, input_shares, qkv_weights);
        stages.push_back({"QKV", qkv.total_ms, qkv_comm(qkv)});

        if (verbose) {
            std::cerr << "[encoder] Attention score\n";
        }
        linear::LinearScoreResult score = linear::run_linear_score(
            score_config, score_context, score_public_key, score_secret_key,
            score_galois_keys, score_relin_keys, qkv.q, qkv.k);
        stages.push_back({"Attention score", score.total_ms,
                          linear_score_comm(score)});
        if (verbose) {
            std::cerr << "[encoder] score max_abs p0="
                      << max_abs_scores(score.scores.p0)
                      << " p1=" << max_abs_scores(score.scores.p1)
                      << " open="
                      << max_abs_scores(linear::open_score_shares(score.scores))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] softmax_euston\n";
        }
        nolinear::EustonSoftmaxResult softmax =
            nolinear::run_euston_softmax_mpc(
                softmax_config, softmax_context, softmax_public_key,
                softmax_secret_key, softmax_galois_keys, softmax_relin_keys,
                score.scores);
        stages.push_back({"softmax_euston", softmax.total_ms,
                          softmax_comm(softmax)});
        if (verbose) {
            std::cerr << "[encoder] softmax max_abs p0="
                      << max_abs_scores(softmax.probabilities_mpc.p0)
                      << " p1=" << max_abs_scores(softmax.probabilities_mpc.p1)
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] Attention head\n";
        }
        linear::AttentionHeadResult attention = linear::run_attention_head(
            attention_config, attention_context, attention_public_key,
            attention_secret_key, attention_galois_keys, attention_relin_keys,
            softmax.probabilities_mpc, qkv.v);
        stages.push_back({"Attention head", attention.total_ms,
                          attention_head_comm(attention)});

        if (verbose) {
            std::cerr << "[encoder] Multi-head attention\n";
        }
        linear::MultiHeadAttentionResult mha = linear::run_multi_head_attention(
            mha_config, mha_context, mha_public_key, mha_secret_key,
            mha_modpack_keys, attention.output_transposed, mha_weight_transposed);
        stages.push_back({"Multi-head attention", mha.total_ms,
                          multi_head_comm(mha)});
        if (verbose) {
            std::cerr << "[encoder] MHA max_abs p0="
                      << max_abs_matrix(mha.output_transposed.p0)
                      << " p1=" << max_abs_matrix(mha.output_transposed.p1)
                      << " open="
                      << max_abs_matrix(open_shares(mha.output_transposed))
                      << "\n";
        }

        const auto attn_residual_start = Clock::now();
        linear::MpcMatrixShares attn_residual =
            add_shares(input_shares, mha.output_transposed);
        stages.push_back({"Residual add after attention",
                          elapsed_ms(attn_residual_start), 0});
        if (verbose) {
            std::cerr << "[encoder] Attention residual max_abs p0="
                      << max_abs_matrix(attn_residual.p0)
                      << " p1=" << max_abs_matrix(attn_residual.p1)
                      << " open="
                      << max_abs_matrix(open_shares(attn_residual))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] LayerNorm 1\n";
        }
        nolinear::EustonLayerNormResult layernorm1 =
            nolinear::run_euston_layernorm(
                layernorm1_config, layernorm_context, layernorm_public_key,
                layernorm_secret_key, layernorm_galois_keys,
                layernorm_relin_keys, attn_residual);
        stages.push_back({"LayerNorm 1", layernorm1.total_ms,
                          layernorm_comm(layernorm1)});
        if (verbose) {
            std::cerr << "[encoder] LayerNorm1 max_abs p0="
                      << max_abs_matrix(layernorm1.normalized_mpc.p0)
                      << " p1=" << max_abs_matrix(layernorm1.normalized_mpc.p1)
                      << " open="
                      << max_abs_matrix(open_shares(layernorm1.normalized_mpc))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] FC1\n";
        }
        linear::LinearFc1Result fc1 = linear::run_linear_fc1(
            fc1_config, fc1_context, fc1_public_key, fc1_secret_key,
            fc1_modpack_keys, layernorm1.normalized_mpc,
            fc1_weight_transposed);
        stages.push_back({"FC1", fc1.total_ms, fc1_comm(fc1)});
        if (verbose) {
            std::cerr << "[encoder] FC1 max_abs p0="
                      << max_abs_matrix(fc1.output_transposed.p0)
                      << " p1=" << max_abs_matrix(fc1.output_transposed.p1)
                      << " open="
                      << max_abs_matrix(open_shares(fc1.output_transposed))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] GELU\n";
        }
        nolinear::MoaiGeluResult gelu = nolinear::run_moai_gelu(
            gelu_config, gelu_context, gelu_public_key, gelu_secret_key,
            gelu_galois_keys, gelu_relin_keys, fc1.output_transposed);
        stages.push_back({"GELU", gelu.total_ms, gelu_comm(gelu)});
        if (verbose) {
            std::cerr << "[encoder] GELU max_abs p0="
                      << max_abs_matrix(gelu.gelu_mpc.p0)
                      << " p1=" << max_abs_matrix(gelu.gelu_mpc.p1)
                      << " open="
                      << max_abs_matrix(open_shares(gelu.gelu_mpc))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] FC2\n";
        }
        linear::LinearFc2Result fc2 = linear::run_linear_fc2(
            fc2_config, fc2_context, fc2_public_key, fc2_secret_key,
            fc2_modpack_keys, gelu.gelu_mpc, fc2_weight_transposed);
        stages.push_back({"FC2", fc2.total_ms, fc2_comm(fc2)});

        const auto ffn_residual_start = Clock::now();
        linear::MpcMatrixShares ffn_residual =
            add_shares(layernorm1.normalized_mpc, fc2.output_transposed);
        stages.push_back({"Residual add after FFN",
                          elapsed_ms(ffn_residual_start), 0});

        if (verbose) {
            std::cerr << "[encoder] LayerNorm 2\n";
        }
        nolinear::EustonLayerNormResult layernorm2 =
            nolinear::run_euston_layernorm(
                layernorm2_config, layernorm_context, layernorm_public_key,
                layernorm_secret_key, layernorm_galois_keys,
                layernorm_relin_keys, ffn_residual);
        stages.push_back({"LayerNorm 2", layernorm2.total_ms,
                          layernorm_comm(layernorm2)});

        const double measured_total_ms = elapsed_ms(total_start);

        std::uint64_t total_comm = 0;
        double stage_total_ms = 0.0;
        for (const auto& stage : stages) {
            total_comm += stage.comm_bytes;
            stage_total_ms += stage.ms;
        }

        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n';
        std::cout << "stage breakdown:\n";
        for (const auto& stage : stages) {
            print_stage(stage);
        }

        std::cout << "conversion details:\n";
        print_conversion_detail("QKV input MPC->coeff", qkv.input_mpc_to_coeff_rlwe);
        if (qkv.stack_fused) {
            print_conversion_detail("QKV stack output coeff->MPC",
                                    qkv.stack_profile.output_rlwe_to_mpc);
        } else {
            print_conversion_detail("Q output coeff->MPC",
                                    qkv.q_profile.output_rlwe_to_mpc);
            print_conversion_detail("K output coeff->MPC",
                                    qkv.k_profile.output_rlwe_to_mpc);
            print_conversion_detail("V output coeff->MPC",
                                    qkv.v_profile.output_rlwe_to_mpc);
        }
        print_conversion_detail("Score MPC->SinC", score.mpc_to_sinc);
        print_conversion_detail("Score SinC->MPC", score.sinc_to_mpc);
        print_conversion_detail("Attention MPC->SinC", attention.mpc_to_sinc);
        print_conversion_detail("Attention SinC->MPC", attention.sinc_to_mpc);
        print_conversion_detail("MHA input MPC->coeff",
                                mha.input_mpc_to_coeff_rlwe);
        print_conversion_detail("MHA output coeff->MPC",
                                mha.projection.output_rlwe_to_mpc);
        print_conversion_detail("FC1 input MPC->coeff",
                                fc1.input_mpc_to_coeff_rlwe);
        print_conversion_detail("FC1 output coeff->MPC",
                                fc1.projection.output_rlwe_to_mpc);
        print_conversion_detail("FC2 input MPC->coeff",
                                fc2.input_mpc_to_coeff_rlwe);
        print_conversion_detail("FC2 output coeff->MPC",
                                fc2.projection.output_rlwe_to_mpc);

        std::cout << "nonlinear bridge details:\n";
        print_stage({"softmax MPC->slot RLWE",
                     softmax.mpc_to_slot_rlwe.online_ms,
                     softmax.mpc_to_slot_rlwe.online_comm_bytes});
        print_stage({"softmax slot RLWE->MPC",
                     softmax.slot_rlwe_to_mpc.online_ms,
                     softmax.slot_rlwe_to_mpc.online_comm_bytes});
        print_stage({"LayerNorm1 MPC->slot RLWE",
                     layernorm1.mpc_to_slot_rlwe.online_ms,
                     layernorm1.mpc_to_slot_rlwe.online_comm_bytes});
        print_stage({"LayerNorm1 slot RLWE->MPC",
                     layernorm1.slot_rlwe_to_mpc.online_ms,
                     layernorm1.slot_rlwe_to_mpc.online_comm_bytes});
        print_stage({"GELU MPC->slot RLWE",
                     gelu.mpc_to_slot_rlwe.online_ms,
                     gelu.mpc_to_slot_rlwe.online_comm_bytes});
        print_stage({"GELU slot RLWE->MPC",
                     gelu.slot_rlwe_to_mpc.online_ms,
                     gelu.slot_rlwe_to_mpc.online_comm_bytes});
        print_stage({"LayerNorm2 MPC->slot RLWE",
                     layernorm2.mpc_to_slot_rlwe.online_ms,
                     layernorm2.mpc_to_slot_rlwe.online_comm_bytes});
        print_stage({"LayerNorm2 slot RLWE->MPC",
                     layernorm2.slot_rlwe_to_mpc.online_ms,
                     layernorm2.slot_rlwe_to_mpc.online_comm_bytes});

        linear::MpcMatrixShares q_check = qkv.q;
        linear::MpcMatrixShares k_check = qkv.k;
        linear::MpcMatrixShares v_check = qkv.v;
        linear::MpcScoreShares score_check = score.scores;
        linear::MpcScoreShares softmax_check = softmax.probabilities_mpc;
        linear::MpcMatrixShares attention_check = attention.output_transposed;
        linear::MpcMatrixShares mha_check = mha.output_transposed;
        linear::MpcMatrixShares attn_residual_check = attn_residual;
        linear::MpcMatrixShares layernorm1_check = layernorm1.normalized_mpc;
        linear::MpcMatrixShares fc1_check = fc1.output_transposed;
        linear::MpcMatrixShares gelu_check = gelu.gelu_mpc;
        linear::MpcMatrixShares fc2_check = fc2.output_transposed;
        linear::MpcMatrixShares ffn_residual_check = ffn_residual;
        linear::MpcMatrixShares layernorm2_check = layernorm2.normalized_mpc;
        if (two_party) {
            q_check = two_party->reconstruct_matrix_shares_for_compat(
                qkv.q, "encoder Q validation");
            k_check = two_party->reconstruct_matrix_shares_for_compat(
                qkv.k, "encoder K validation");
            v_check = two_party->reconstruct_matrix_shares_for_compat(
                qkv.v, "encoder V validation");
            score_check = two_party->reconstruct_score_shares_for_compat(
                score.scores, "encoder score validation");
            softmax_check = two_party->reconstruct_score_shares_for_compat(
                softmax.probabilities_mpc, "encoder softmax validation");
            attention_check = two_party->reconstruct_matrix_shares_for_compat(
                attention.output_transposed, "encoder attention validation");
            mha_check = two_party->reconstruct_matrix_shares_for_compat(
                mha.output_transposed, "encoder MHA validation");
            attn_residual_check = two_party->reconstruct_matrix_shares_for_compat(
                attn_residual, "encoder attention residual validation");
            layernorm1_check = two_party->reconstruct_matrix_shares_for_compat(
                layernorm1.normalized_mpc, "encoder LayerNorm1 validation");
            fc1_check = two_party->reconstruct_matrix_shares_for_compat(
                fc1.output_transposed, "encoder FC1 validation");
            gelu_check = two_party->reconstruct_matrix_shares_for_compat(
                gelu.gelu_mpc, "encoder GELU validation");
            fc2_check = two_party->reconstruct_matrix_shares_for_compat(
                fc2.output_transposed, "encoder FC2 validation");
            ffn_residual_check = two_party->reconstruct_matrix_shares_for_compat(
                ffn_residual, "encoder FFN residual validation");
            layernorm2_check = two_party->reconstruct_matrix_shares_for_compat(
                layernorm2.normalized_mpc, "encoder LayerNorm2 validation");
        }

        const HostMatrix final_open = open_shares(layernorm2_check);
        const ErrorStats total_error =
            compare_matrices(final_open, layernorm2_reference);

        const ErrorStats q_error =
            compare_matrices(open_shares(q_check), q_reference);
        const ErrorStats k_error =
            compare_matrices(open_shares(k_check), k_reference);
        const ErrorStats v_error =
            compare_matrices(open_shares(v_check), v_reference);
        const ErrorStats score_error =
            compare_score_matrices(linear::open_score_shares(score_check),
                                   score_reference);
        const ErrorStats softmax_error =
            compare_score_matrices(
                linear::open_score_shares(softmax_check),
                softmax_reference);
        const ErrorStats attention_error =
            compare_matrices(open_shares(attention_check),
                             attention_reference);
        const ErrorStats mha_error =
            compare_matrices(open_shares(mha_check),
                             mha_reference);
        const ErrorStats attn_residual_error =
            compare_matrices(open_shares(attn_residual_check),
                             attn_residual_reference);
        const ErrorStats layernorm1_error =
            compare_matrices(open_shares(layernorm1_check),
                             layernorm1_reference);
        const ErrorStats layernorm1_vs_approx_error =
            compare_matrices(open_shares(layernorm1_check),
                             layernorm1_approx_reference);
        const ErrorStats layernorm1_approx_only_error =
            compare_matrices(layernorm1_approx_reference,
                             layernorm1_reference);
        const ErrorStats fc1_error =
            compare_matrices(open_shares(fc1_check),
                             fc1_reference);
        const ErrorStats gelu_error =
            compare_matrices(open_shares(gelu_check),
                             gelu_reference);
        const ErrorStats fc2_error =
            compare_matrices(open_shares(fc2_check),
                             fc2_reference);
        const ErrorStats ffn_residual_error =
            compare_matrices(open_shares(ffn_residual_check),
                             ffn_residual_reference);
        const ErrorStats layernorm2_vs_approx_error =
            compare_matrices(final_open, layernorm2_approx_reference);
        const ErrorStats layernorm2_approx_only_error =
            compare_matrices(layernorm2_approx_reference,
                             layernorm2_reference);

        long double checksum = 0.0L;
        for (const auto& row : final_open) {
            for (double value : row) {
                checksum += value;
            }
        }

        std::cout << "stage accuracy details (opened for demo only):\n";
        print_matrix_error("Q", q_error);
        print_matrix_error("K", k_error);
        print_matrix_error("V", v_error);
        print_score_error("Attention score", score_error);
        print_score_error("softmax_euston", softmax_error);
        print_matrix_error("Attention head", attention_error);
        print_matrix_error("Multi-head attention", mha_error);
        print_matrix_error("Residual after attention", attn_residual_error);
        print_matrix_error("LayerNorm 1", layernorm1_error);
        print_matrix_error("LayerNorm 1 vs approx", layernorm1_vs_approx_error);
        print_matrix_error("LayerNorm 1 approx only", layernorm1_approx_only_error);
        print_matrix_error("FC1", fc1_error);
        print_matrix_error("GELU", gelu_error);
        print_matrix_error("FC2", fc2_error);
        print_matrix_error("Residual after FFN", ffn_residual_error);
        print_matrix_error("LayerNorm 2", total_error);
        print_matrix_error("LayerNorm 2 vs approx", layernorm2_vs_approx_error);
        print_matrix_error("LayerNorm 2 approx only", layernorm2_approx_only_error);

        std::cout << std::left << std::setw(34) << "total(stage sum)"
                  << " time_ms=" << std::right << std::setw(12)
                  << std::fixed << std::setprecision(3) << stage_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(total_comm) << '\n';
        std::cout << std::left << std::setw(34) << "total(measured)"
                  << " time_ms=" << std::right << std::setw(12)
                  << measured_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(total_comm) << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "final_open_checksum_for_demo=" << static_cast<double>(checksum)
                  << '\n';
        std::cout << "reference_plain_ms=" << std::fixed << std::setprecision(3)
                  << reference_ms << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "total_MSE_vs_plain_reference=" << total_error.mse
                  << " max_abs_error=" << total_error.max_abs_error
                  << " worst=(" << total_error.worst_row << ','
                  << total_error.worst_col << ")"
                  << " actual=" << total_error.worst_actual
                  << " expected=" << total_error.worst_expected
                  << '\n';
        if (two_party) {
            two_party->sync();
            const runtime::SciBridgeStats sci_stats =
                runtime::sci_bridge_stats();
            const std::uint64_t main_runtime_rounds = two_party->rounds();
            std::cout << std::fixed << std::setprecision(3)
                      << "two_party_socket_comm_MB="
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << main_runtime_rounds
                      << " main_runtime_rounds=" << main_runtime_rounds
                      << " sci_f2r_rounds=" << sci_stats.f2r_rounds
                      << " sci_f2r_calls=" << sci_stats.f2r_calls
                      << " sci_f2r_comm_MB="
                      << bytes_to_mb(sci_stats.f2r_comm_bytes)
                      << " sci_bridge_setup_rounds="
                      << sci_stats.setup_rounds
                      << " sci_bridge_setup_comm_MB="
                      << bytes_to_mb(sci_stats.setup_comm_bytes)
                      << " sci_bridge_setup_ms="
                      << sci_stats.setup_ms
                      << std::defaultfloat << '\n';
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "demo_encoder_layer failed: " << ex.what() << '\n';
        return 1;
    }
}
