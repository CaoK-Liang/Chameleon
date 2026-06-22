#include "linear/linear_QKV.hpp"
#include "runtime/two_party_runtime.hpp"

#include <seal/seal.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using HostMatrix = ckks_matrix::HostMatrix;
namespace linear = transformer_ckks::linear;
namespace runtime = transformer_ckks::runtime;

struct ErrorStats {
    double max_abs_error = 0.0;
    double mse = 0.0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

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

linear::MpcMatrixShares make_mpc_shares(const HostMatrix& plain) {
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::uint64_t seed = 0x1234cafe9876ULL;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            shares.p0[r][c] = deterministic_value(seed, 0.005);
            shares.p1[r][c] = plain[r][c] - shares.p0[r][c];
        }
    }
    return shares;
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

HostMatrix multiply_left_plain(const HostMatrix& left, const HostMatrix& right) {
    const std::size_t rows = ckks_matrix::row_count(left);
    const std::size_t shared = ckks_matrix::col_count(left);
    const std::size_t cols = ckks_matrix::col_count(right);
    if (shared != ckks_matrix::row_count(right)) {
        throw std::invalid_argument("reference matmul shape mismatch");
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

ErrorStats compare_matrices(const HostMatrix& actual, const HostMatrix& expected) {
    const std::size_t rows = ckks_matrix::row_count(actual);
    const std::size_t cols = ckks_matrix::col_count(actual);
    if (rows != ckks_matrix::row_count(expected) ||
        cols != ckks_matrix::col_count(expected)) {
        throw std::invalid_argument("comparison shape mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double diff = actual[r][c] - expected[r][c];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) * static_cast<long double>(diff);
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

double micros_to_ms(long long micros) {
    return static_cast<double>(micros) / 1000.0;
}

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

void print_profile(const linear::LinearQkvProjectionProfile& profile,
                   const ErrorStats& stats) {
    std::cout << profile.name
              << ": UB=" << std::fixed << std::setprecision(3)
              << micros_to_ms(profile.ptct.ub_micros) << " ms"
              << ", UA=" << micros_to_ms(profile.ptct.ua_micros) << " ms"
              << ", MLWE->RLWE=" << micros_to_ms(profile.ptct.mlwe_to_rlwe_micros)
              << " ms"
              << ", RLWE->MPC=" << profile.output_rlwe_to_mpc.total_ms
              << " ms/" << bytes_to_mb(profile.output_rlwe_to_mpc.total_comm_bytes)
              << " MB"
              << ", total=" << profile.total_ms << " ms"
              << std::scientific
              << ", mse=" << stats.mse
              << ", max_abs_error=" << stats.max_abs_error
              << std::defaultfloat
              << " worst=(" << stats.worst_row << "," << stats.worst_col << ")"
              << "\n";
}

void print_stack_profile(const linear::LinearQkvProjectionProfile& profile) {
    std::cout << profile.name
              << ": UB=" << std::fixed << std::setprecision(3)
              << micros_to_ms(profile.ptct.ub_micros) << " ms"
              << ", UA=" << micros_to_ms(profile.ptct.ua_micros) << " ms"
              << ", MLWE->RLWE=" << micros_to_ms(profile.ptct.mlwe_to_rlwe_micros)
              << " ms"
              << ", RLWE->MPC=" << profile.output_rlwe_to_mpc.total_ms
              << " ms/" << bytes_to_mb(profile.output_rlwe_to_mpc.total_comm_bytes)
              << " MB"
              << ", total=" << profile.total_ms << " ms"
              << std::defaultfloat
              << "\n";
}

bool has_arg(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

std::string arg_value(int argc, char** argv, const std::string& prefix,
                      const std::string& fallback) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind(prefix, 0) == 0) {
            return arg.substr(prefix.size());
        }
    }
    return fallback;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t sequence_length =
            static_cast<std::size_t>(std::stoull(arg_value(argc, argv, "--seq=", "128")));
        linear::LinearQkvConfig config;
        if (model == "bert-base") {
            if (sequence_length == 64) {
                config = linear::bert_base_64_config();
            } else if (sequence_length == 128) {
                config = linear::bert_base_128_config();
            } else {
                throw std::invalid_argument(
                    "demo_linear_qkv supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (sequence_length == 128) {
                config = linear::bert_large_128_config();
            } else if (sequence_length == 256) {
                config = linear::bert_large_256_config();
            } else {
                throw std::invalid_argument(
                    "demo_linear_qkv supports bert-large --seq=128 or --seq=256");
            }
        } else {
            throw std::invalid_argument("--model must be bert-large or bert-base");
        }
        config.branch_threads =
            std::stoi(arg_value(argc, argv, "--threads=", "8"));
        config.branch_openmp = config.branch_threads > 1;
        config.stack_fusion = !has_arg(argc, argv, "--no-stack-fusion");
        config.parallel_projections =
            !config.stack_fusion && has_arg(argc, argv, "--parallel-projections");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        runtime::ScopedActiveRuntime active_runtime(two_party.get());

#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(config.branch_threads);
#endif

        std::cout << "demo_linear_qkv: model=" << model
                  << ", seq=" << config.sequence_length
                  << ", hidden=" << config.hidden_size
                  << ", N=" << config.poly_modulus_degree
                  << ", scale=2^" << config.scale_bits
                  << ", rows_per_ciphertext="
                  << linear::rows_per_ciphertext(config)
                  << ", stack_fusion="
                  << (config.stack_fusion ? "true" : "false")
                  << ", branch_threads=" << config.branch_threads
                  << ", parallel_projections="
                  << (config.parallel_projections ? "true" : "false")
                  << ", two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << "\n";

        const auto setup_start = std::chrono::steady_clock::now();
        seal::SEALContext context = linear::make_linear_qkv_context(config);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        auto modpack_keys =
            linear::create_linear_qkv_modpack_keys(context, secret_key, config);
        runtime::sync_seal_object_from_alice(two_party.get(), context, public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), context, modpack_keys);
        const double setup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - setup_start).count();
        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << std::defaultfloat << "\n";

        const HostMatrix h_transposed =
            make_matrix(config.hidden_size, config.sequence_length,
                        0x1111222233334444ULL, 0.01);
        linear::MpcMatrixShares h_shares = make_mpc_shares(h_transposed);
        if (two_party) {
            h_shares = runtime::keep_local_matrix_share(h_shares, two_party->party());
        }
        linear::LinearQkvWeights weights;
        weights.q_transposed =
            make_matrix(config.hidden_size, config.hidden_size,
                        0x5151515151515151ULL, 0.01);
        weights.k_transposed =
            make_matrix(config.hidden_size, config.hidden_size,
                        0x6262626262626262ULL, 0.01);
        weights.v_transposed =
            make_matrix(config.hidden_size, config.hidden_size,
                        0x7373737373737373ULL, 0.01);

        const auto reference_start = std::chrono::steady_clock::now();
        const HostMatrix q_ref = multiply_left_plain(weights.q_transposed, h_transposed);
        const HostMatrix k_ref = multiply_left_plain(weights.k_transposed, h_transposed);
        const HostMatrix v_ref = multiply_left_plain(weights.v_transposed, h_transposed);
        const double reference_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - reference_start).count();
        std::cout << "reference_ms=" << std::fixed << std::setprecision(3)
                  << reference_ms << std::defaultfloat << "\n";

        const linear::LinearQkvResult result =
            linear::run_linear_qkv(config, context, public_key, secret_key,
                                   modpack_keys, h_shares, weights);

        linear::MpcMatrixShares q_for_check = result.q;
        linear::MpcMatrixShares k_for_check = result.k;
        linear::MpcMatrixShares v_for_check = result.v;
        if (two_party) {
            q_for_check = two_party->reconstruct_matrix_shares_for_compat(
                result.q, "linear_QKV output Q validation");
            k_for_check = two_party->reconstruct_matrix_shares_for_compat(
                result.k, "linear_QKV output K validation");
            v_for_check = two_party->reconstruct_matrix_shares_for_compat(
                result.v, "linear_QKV output V validation");
        }
        const HostMatrix q_open = open_shares(q_for_check);
        const HostMatrix k_open = open_shares(k_for_check);
        const HostMatrix v_open = open_shares(v_for_check);
        const ErrorStats q_stats = compare_matrices(q_open, q_ref);
        const ErrorStats k_stats = compare_matrices(k_open, k_ref);
        const ErrorStats v_stats = compare_matrices(v_open, v_ref);

        std::cout << "input_mpc_to_coeff_rlwe="
                  << std::fixed << std::setprecision(3)
                  << result.input_mpc_to_coeff_rlwe.total_ms << " ms/"
                  << bytes_to_mb(result.input_mpc_to_coeff_rlwe.total_comm_bytes)
                  << " MB\n";
        std::cout << "shared_RLWE_to_MLWE="
                  << micros_to_ms(result.shared_input_decomp.rlwe_to_mlwe_micros)
                  << " ms\n";
        if (result.stack_fused) {
            print_stack_profile(result.stack_profile);
        } else {
            print_profile(result.q_profile, q_stats);
            print_profile(result.k_profile, k_stats);
            print_profile(result.v_profile, v_stats);
        }
        std::cout << "linear_qkv_total_ms=" << std::fixed << std::setprecision(3)
                  << result.total_ms << std::defaultfloat << "\n";
        if (two_party) {
            two_party->sync();
            std::cout << "two_party_socket_comm_MB="
                      << std::fixed << std::setprecision(3)
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << two_party->rounds()
                      << std::defaultfloat << "\n";
        }

        const double worst = std::max({q_stats.max_abs_error,
                                      k_stats.max_abs_error,
                                      v_stats.max_abs_error});
        if (!std::isfinite(worst) || worst > 1e-2) {
            std::cerr << "ERROR: demo_linear_qkv validation failed, worst="
                      << worst << "\n";
            return 1;
        }
        std::cout << "demo_linear_qkv passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
