#include "linear/linear_fc1.hpp"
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
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            matrix[row][col] = deterministic_value(seed, amplitude);
        }
    }
    return matrix;
}

linear::MpcMatrixShares make_mpc_shares(const HostMatrix& plain,
                                        std::uint64_t seed) {
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            shares.p0[row][col] = deterministic_value(seed, 0.004);
            shares.p1[row][col] = plain[row][col] - shares.p0[row][col];
        }
    }
    return shares;
}

ErrorStats compare_matrices(const HostMatrix& actual,
                            const HostMatrix& expected) {
    const std::size_t rows = ckks_matrix::row_count(actual);
    const std::size_t cols = ckks_matrix::col_count(actual);
    if (rows != ckks_matrix::row_count(expected) ||
        cols != ckks_matrix::col_count(expected)) {
        throw std::invalid_argument("comparison shape mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double diff = actual[row][col] - expected[row][col];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) *
                       static_cast<long double>(diff);
            if (abs_diff > stats.max_abs_error) {
                stats.max_abs_error = abs_diff;
                stats.worst_row = row;
                stats.worst_col = col;
                stats.worst_actual = actual[row][col];
                stats.worst_expected = expected[row][col];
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
            static_cast<std::size_t>(
                std::stoull(arg_value(argc, argv, "--seq=", "128")));

        linear::LinearFc1Config config;
        if (model == "bert-base") {
            if (sequence_length == 64) {
                config = linear::bert_base_64_linear_fc1_config();
            } else if (sequence_length == 128) {
                config = linear::bert_base_128_linear_fc1_config();
            } else {
                throw std::invalid_argument(
                    "demo_linear_fc1 supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (sequence_length == 128) {
                config = linear::bert_large_128_linear_fc1_config();
            } else if (sequence_length == 256) {
                config = linear::bert_large_256_linear_fc1_config();
            } else {
                throw std::invalid_argument(
                    "demo_linear_fc1 supports bert-large --seq=128 or --seq=256");
            }
        } else {
            throw std::invalid_argument("--model must be bert-large or bert-base");
        }
        config.branch_threads =
            std::stoi(arg_value(argc, argv, "--threads=", "8"));
        config.branch_openmp = config.branch_threads > 1;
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

        std::cout << "demo_linear_fc1: model=" << model
                  << ", seq="
                  << config.sequence_length
                  << ", hidden=" << config.hidden_size
                  << ", intermediate=" << config.intermediate_size
                  << ", N=" << config.poly_modulus_degree
                  << ", scale=2^" << config.scale_bits
                  << ", rows_per_ciphertext="
                  << linear::linear_fc1_rows_per_ciphertext(config)
                  << ", branch_threads=" << config.branch_threads
                  << ", two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << "\n";

        const auto setup_start = std::chrono::steady_clock::now();
        seal::SEALContext context =
            linear::make_linear_fc1_context(config);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        auto modpack_keys =
            linear::create_linear_fc1_modpack_keys(
                context, secret_key, config);
        runtime::sync_seal_object_from_alice(two_party.get(), context, public_key);
        runtime::sync_seal_vector_from_alice(two_party.get(), context, modpack_keys);
        const double setup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - setup_start).count();
        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << std::defaultfloat << "\n";

        const HostMatrix layernorm_transposed =
            make_matrix(config.hidden_size, config.sequence_length,
                        0x4c4e315452414e53ULL, 0.02);
        const HostMatrix fc1_weight_transposed =
            make_matrix(config.intermediate_size, config.hidden_size,
                        0x464331575452414eULL, 0.01);
        linear::MpcMatrixShares layernorm_shares =
            make_mpc_shares(layernorm_transposed, 0x4d50434c4e31ULL);
        if (two_party) {
            layernorm_shares =
                runtime::keep_local_matrix_share(layernorm_shares, two_party->party());
        }

        const auto reference_start = std::chrono::steady_clock::now();
        const HostMatrix reference =
            linear::reference_linear_fc1_from_transposed(
                fc1_weight_transposed, layernorm_transposed, config);
        const double reference_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - reference_start).count();
        std::cout << "reference_Wfc1T_times_LNT_ms=" << std::fixed
                  << std::setprecision(3) << reference_ms << std::defaultfloat
                  << "\n";

        const linear::LinearFc1Result result =
            linear::run_linear_fc1(config, context, public_key,
                                             secret_key, modpack_keys,
                                             layernorm_shares,
                                             fc1_weight_transposed);
        linear::MpcMatrixShares output_for_check = result.output_transposed;
        if (two_party) {
            output_for_check = two_party->reconstruct_matrix_shares_for_compat(
                result.output_transposed, "linear_fc1 output validation");
        }
        const HostMatrix opened =
            linear::open_linear_fc1_shares(output_for_check);
        const ErrorStats stats = compare_matrices(opened, reference);

        std::cout << "input_mpc_to_coeff_rlwe="
                  << std::fixed << std::setprecision(3)
                  << result.input_mpc_to_coeff_rlwe.total_ms << " ms/"
                  << bytes_to_mb(
                         result.input_mpc_to_coeff_rlwe.total_comm_bytes)
                  << " MB\n";
        std::cout << "input_RLWE_to_MLWE="
                  << micros_to_ms(result.input_decomp.rlwe_to_mlwe_micros)
                  << " ms\n";
        std::cout << "linear_fc1_PTCT: UB="
                  << micros_to_ms(result.projection.ptct.ub_micros)
                  << " ms, UA="
                  << micros_to_ms(result.projection.ptct.ua_micros)
                  << " ms, rescale="
                  << micros_to_ms(result.projection.ptct.mlwe_rescale_micros)
                  << " ms, MLWE->RLWE="
                  << micros_to_ms(result.projection.ptct.mlwe_to_rlwe_micros)
                  << " ms\n";
        std::cout << "output_coeff_rlwe_to_mpc="
                  << result.projection.output_rlwe_to_mpc.total_ms << " ms/"
                  << bytes_to_mb(
                         result.projection.output_rlwe_to_mpc.total_comm_bytes)
                  << " MB\n";
        std::cout << "linear_fc1_total_ms="
                  << result.total_ms << "\n";
        if (two_party) {
            two_party->sync();
            std::cout << "two_party_socket_comm_MB="
                      << std::fixed << std::setprecision(3)
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << two_party->rounds()
                      << std::defaultfloat << "\n";
        }
        std::cout << std::scientific
                  << "linear_fc1_mse=" << stats.mse
                  << ", max_abs_error=" << stats.max_abs_error
                  << std::defaultfloat
                  << ", worst=(row=" << stats.worst_row
                  << ", col=" << stats.worst_col
                  << ", actual=" << stats.worst_actual
                  << ", expected=" << stats.worst_expected
                  << ")\n";

        if (!std::isfinite(stats.max_abs_error) ||
            stats.max_abs_error > 1e-2) {
            std::cerr
                << "ERROR: demo_linear_fc1 validation failed.\n";
            return 1;
        }
        std::cout << "demo_linear_fc1 passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
