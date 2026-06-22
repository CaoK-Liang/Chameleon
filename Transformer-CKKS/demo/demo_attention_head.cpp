#include "linear/attention_head.hpp"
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

double deterministic_positive(std::uint64_t& state) {
    return 0.01 + static_cast<double>(splitmix64(state) % 10000ULL) / 10000.0;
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

std::vector<HostMatrix> make_softmax_transposed(
    const linear::AttentionHeadConfig& config) {
    std::uint64_t seed = 0x534f46544d415858ULL;
    std::vector<HostMatrix> softmax(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < config.sequence_length; ++query) {
            double denom = 0.0;
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double value = deterministic_positive(seed);
                softmax[head][key][query] = value;
                denom += value;
            }
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                softmax[head][key][query] /= denom;
            }
        }
    }
    return softmax;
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
            shares.p0[row][col] = deterministic_value(seed, 0.002);
            shares.p1[row][col] = plain[row][col] - shares.p0[row][col];
        }
    }
    return shares;
}

linear::MpcScoreShares make_score_shares(
    const std::vector<HostMatrix>& plain,
    std::uint64_t seed) {
    linear::MpcScoreShares shares;
    shares.p0.resize(plain.size());
    shares.p1.resize(plain.size());
    for (std::size_t head = 0; head < plain.size(); ++head) {
        const std::size_t rows = ckks_matrix::row_count(plain[head]);
        const std::size_t cols = ckks_matrix::col_count(plain[head]);
        shares.p0[head].assign(rows, std::vector<double>(cols, 0.0));
        shares.p1[head].assign(rows, std::vector<double>(cols, 0.0));
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                shares.p0[head][row][col] = deterministic_value(seed, 0.002);
                shares.p1[head][row][col] =
                    plain[head][row][col] - shares.p0[head][row][col];
            }
        }
    }
    return shares;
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
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double diff = actual[row][col] - expected[row][col];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) * diff;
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

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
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
        linear::AttentionHeadConfig config;
        if (model == "bert-base") {
            if (sequence_length == 64) {
                config = linear::bert_base_64_attention_head_config();
            } else if (sequence_length == 128) {
                config = linear::bert_base_128_attention_head_config();
            } else {
                throw std::invalid_argument(
                    "demo_attention_head supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (sequence_length == 128) {
                config = linear::bert_large_128_attention_head_config();
            } else if (sequence_length == 256) {
                config = linear::bert_large_256_attention_head_config();
            } else {
                throw std::invalid_argument(
                    "demo_attention_head supports bert-large --seq=128 or --seq=256");
            }
        } else {
            throw std::invalid_argument("--model must be bert-large or bert-base");
        }
        config.sinc_pack_column_threads =
            std::stoi(arg_value(argc, argv, "--threads=", "1"));
        config.pretranspose_right_mpc = !has_arg(argc, argv, "--baseline-right-cmt");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        runtime::ScopedActiveRuntime active_runtime(two_party.get());

#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(std::max(1, config.sinc_pack_column_threads));
#endif

        std::cout << "demo_attention_head: model=" << model
                  << ", seq=" << config.sequence_length
                  << ", hidden=" << config.hidden_size
                  << ", heads=" << config.num_heads
                  << ", head_dim=" << config.head_dim
                  << ", N=" << config.poly_modulus_degree
                  << ", scale=2^" << config.scale_bits
                  << ", pretranspose_right_mpc="
                  << (config.pretranspose_right_mpc ? "true" : "false")
                  << ", sinc_pack_threads=" << config.sinc_pack_column_threads
                  << ", two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << "\n";

        const auto setup_start = std::chrono::steady_clock::now();
        seal::SEALContext context = linear::make_attention_head_context(config);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        seal::GaloisKeys galois_keys;
        seal::RelinKeys relin_keys;
        linear::create_attention_head_keys(
            context, keygen, config, galois_keys, relin_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), context, public_key);
        runtime::sync_seal_object_from_alice(two_party.get(), context, galois_keys);
        runtime::sync_seal_object_from_alice(two_party.get(), context, relin_keys);
        const double setup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - setup_start).count();
        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << std::defaultfloat << "\n";

        const HostMatrix v_transposed =
            make_matrix(config.hidden_size, config.sequence_length,
                        0x5656564154544eULL, 0.02);
        const std::vector<HostMatrix> softmax_transposed =
            make_softmax_transposed(config);
        linear::MpcMatrixShares v_shares =
            make_mpc_shares(v_transposed, 0x111156565656ULL);
        linear::MpcScoreShares softmax_shares =
            make_score_shares(softmax_transposed, 0x2222534f4654ULL);
        if (two_party) {
            v_shares = runtime::keep_local_matrix_share(v_shares, two_party->party());
            softmax_shares =
                runtime::keep_local_score_share(softmax_shares, two_party->party());
        }

        const auto reference_start = std::chrono::steady_clock::now();
        const HostMatrix reference =
            linear::reference_attention_head_from_transposed_softmax_v(
                softmax_transposed, v_transposed, config);
        const double reference_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - reference_start).count();
        std::cout << "reference_VT_times_softmaxT_ms=" << std::fixed
                  << std::setprecision(3) << reference_ms << std::defaultfloat
                  << "\n";

        const linear::AttentionHeadResult result =
            linear::run_attention_head(config, context, public_key, secret_key,
                                       galois_keys, relin_keys,
                                       softmax_shares, v_shares);
        linear::MpcMatrixShares output_for_check = result.output_transposed;
        if (two_party) {
            output_for_check = two_party->reconstruct_matrix_shares_for_compat(
                result.output_transposed, "attention_head output validation");
        }
        const HostMatrix opened =
            linear::open_attention_head_shares(output_for_check);
        const ErrorStats stats = compare_matrices(opened, reference);

        for (const auto& chunk : result.chunks) {
            std::cout << "chunk offset=" << chunk.offset
                      << ", complex_blocks=" << chunk.complex_block_count
                      << ", V_mpc_to_sinc="
                      << std::fixed << std::setprecision(3)
                      << chunk.mpc_to_sinc_left.total_ms << " ms/"
                      << bytes_to_mb(chunk.mpc_to_sinc_left.total_comm_bytes)
                      << " MB"
                      << ", softmax_mpc_to_sinc="
                      << chunk.mpc_to_sinc_right.total_ms << " ms/"
                      << bytes_to_mb(chunk.mpc_to_sinc_right.total_comm_bytes)
                      << " MB"
                      << ", ccmm=" << chunk.ccmm_ms << " ms"
                      << ", sinc_to_mpc="
                      << chunk.sinc_to_mpc.total_ms << " ms/"
                      << bytes_to_mb(chunk.sinc_to_mpc.total_comm_bytes)
                      << " MB"
                      << ", chunk_total=" << chunk.chunk_total_ms << " ms"
                      << std::defaultfloat << "\n";
        }

        std::cout << "attention_head_mpc_to_sinc="
                  << std::fixed << std::setprecision(3)
                  << result.mpc_to_sinc.total_ms << " ms/"
                  << bytes_to_mb(result.mpc_to_sinc.total_comm_bytes)
                  << " MB\n";
        std::cout << "attention_head_batch_ccmm="
                  << result.total_ccmm_ms << " ms\n";
        std::cout << "attention_head_sinc_to_mpc="
                  << result.sinc_to_mpc.total_ms << " ms/"
                  << bytes_to_mb(result.sinc_to_mpc.total_comm_bytes)
                  << " MB\n";
        std::cout << "attention_head_total_ms=" << result.total_ms << "\n";
        if (two_party) {
            two_party->sync();
            std::cout << "two_party_socket_comm_MB="
                      << std::fixed << std::setprecision(3)
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << two_party->rounds()
                      << std::defaultfloat << "\n";
        }
        std::cout << std::scientific
                  << "attention_head_mse=" << stats.mse
                  << ", max_abs_error=" << stats.max_abs_error
                  << std::defaultfloat
                  << ", worst=(row=" << stats.worst_row
                  << ", col=" << stats.worst_col
                  << ", actual=" << stats.worst_actual
                  << ", expected=" << stats.worst_expected
                  << ")\n";

        if (!std::isfinite(stats.max_abs_error) || stats.max_abs_error > 1e-2) {
            std::cerr << "ERROR: demo_attention_head validation failed.\n";
            return 1;
        }
        std::cout << "demo_attention_head passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
