#include "nolinear/layernorm_euston.hpp"
#include "runtime/two_party_runtime.hpp"

#include <seal/seal.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using HostMatrix = transformer_ckks::linear::HostMatrix;
using MpcMatrixShares = transformer_ckks::linear::MpcMatrixShares;
using EustonLayerNormConfig =
    transformer_ckks::nolinear::EustonLayerNormConfig;
using EustonLayerNormStage =
    transformer_ckks::nolinear::EustonLayerNormStage;
namespace runtime = transformer_ckks::runtime;

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double deterministic_share(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return 0.01 * static_cast<double>(centered) / 1000000.0;
}

HostMatrix make_layernorm_input(const EustonLayerNormConfig& config,
                                bool normalize_each_token) {
    HostMatrix input(config.hidden_size,
                     std::vector<double>(config.sequence_length, 0.0));
    std::mt19937_64 rng(0x455553544f4e4c4eULL);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            input[feature][token] = dist(rng);
            mean += input[feature][token];
        }
        if (normalize_each_token) {
            mean /= static_cast<double>(config.hidden_size);
            double sum_sq = 0.0;
            for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
                input[feature][token] -= mean;
                sum_sq += input[feature][token] * input[feature][token];
            }
            const double inv_std =
                std::sqrt(static_cast<double>(config.hidden_size) / sum_sq);
            for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
                input[feature][token] *= inv_std;
            }
        }
    }
    return input;
}

double average_layernorm_sum_sq(const HostMatrix& input,
                                const EustonLayerNormConfig& config) {
    long double total = 0.0L;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            mean += input[feature][token];
        }
        mean /= static_cast<double>(config.hidden_size);
        long double sum_sq = 0.0L;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input[feature][token] - mean;
            sum_sq += static_cast<long double>(centered) * centered;
        }
        total += sum_sq;
    }
    return static_cast<double>(
        total / static_cast<long double>(config.sequence_length));
}

MpcMatrixShares make_mpc_shares(const HostMatrix& plain) {
    MpcMatrixShares shares;
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::uint64_t seed = 0x4c4e4d5043534841ULL;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            shares.p0[row][col] = deterministic_share(seed);
            shares.p1[row][col] = plain[row][col] - shares.p0[row][col];
        }
    }
    return shares;
}

struct ErrorStats {
    double mse = 0.0;
    double max_error = 0.0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

ErrorStats compare(const HostMatrix& got, const HostMatrix& expected) {
    long double sq = 0.0L;
    std::size_t count = 0;
    ErrorStats stats;
    for (std::size_t row = 0; row < got.size(); ++row) {
        for (std::size_t col = 0; col < got[row].size(); ++col) {
            const double err = got[row][col] - expected[row][col];
            sq += static_cast<long double>(err) * err;
            const double abs_err = std::abs(err);
            if (abs_err > stats.max_error) {
                stats.max_error = abs_err;
                stats.worst_row = row;
                stats.worst_col = col;
                stats.worst_actual = got[row][col];
                stats.worst_expected = expected[row][col];
            }
            ++count;
        }
    }
    stats.mse = static_cast<double>(sq / static_cast<long double>(count));
    return stats;
}

void print_stage(const std::string& name, const EustonLayerNormStage& stage) {
    std::cout << std::left << std::setw(28) << name
              << " time_ms=" << std::setw(12) << std::fixed
              << std::setprecision(3) << stage.online_ms
              << " comm_MB=" << std::setw(10)
              << bytes_to_mb(stage.online_comm_bytes) << '\n';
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

bool has_arg(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t sequence_length =
            static_cast<std::size_t>(
                std::stoull(arg_value(argc, argv, "--seq=", "128")));
        EustonLayerNormConfig config;
        if (model == "bert-base") {
            if (sequence_length == 64) {
                config = transformer_ckks::nolinear::
                    bert_base_64_euston_layernorm_config();
            } else if (sequence_length == 128) {
                config = transformer_ckks::nolinear::
                    bert_base_128_euston_layernorm_config();
            } else {
                throw std::invalid_argument(
                    "demo_nolinear_layernorm_euston supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (sequence_length == 128) {
                config = transformer_ckks::nolinear::
                    bert_large_128_euston_layernorm_config();
            } else if (sequence_length == 256) {
                config = transformer_ckks::nolinear::
                    bert_large_256_euston_layernorm_config();
            } else {
                throw std::invalid_argument(
                    "demo_nolinear_layernorm_euston supports bert-large --seq=128 or --seq=256");
            }
        } else {
            throw std::invalid_argument("--model must be bert-large or bert-base");
        }
        config.he_threads =
            std::stoi(arg_value(argc, argv, "--threads=", "8"));
        if (has_arg(argc, argv, "--no-scale-metadata")) {
            config.use_euston_scale_metadata_tricks = false;
        }
        config.epsilon =
            std::stod(arg_value(argc, argv, "--epsilon=", "1e-12"));
        const bool raw_input = has_arg(argc, argv, "--raw-input");
        const bool calibrate = has_arg(argc, argv, "--calibrate");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        const HostMatrix input = make_layernorm_input(config, !raw_input);
        if (calibrate) {
            config.calibration_sum_sq =
                average_layernorm_sum_sq(input, config);
        }

#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(config.he_threads);
#endif

        std::cout << "Euston column-packed LayerNorm demo\n";
        std::cout << "model=" << model
                  << " seq=" << config.sequence_length
                  << " hidden=" << config.hidden_size
                  << " N=" << config.poly_modulus_degree
                  << " scale=2^" << config.scale_bits
                  << " threads=" << config.he_threads
                  << " variance_magnify=" << config.variance_magnify
                  << " epsilon=" << config.epsilon
                  << " calibration_sum_sq=" << config.calibration_sum_sq
                  << " inverse_iters=" << config.inverse_iters
                  << " raw_input=" << (raw_input ? "true" : "false")
                  << " scale_metadata_tricks="
                  << (config.use_euston_scale_metadata_tricks ? "true" : "false")
                  << " two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << '\n';
        std::cout << "coeff_modulus_bits={";
        for (std::size_t i = 0; i < config.coeff_modulus_bits.size(); ++i) {
            if (i != 0) {
                std::cout << ',';
            }
            std::cout << config.coeff_modulus_bits[i];
        }
        std::cout << "}\n";

        seal::SEALContext context =
            transformer_ckks::nolinear::make_euston_layernorm_context(config);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        seal::GaloisKeys galois_keys;
        seal::RelinKeys relin_keys;
        transformer_ckks::nolinear::create_euston_layernorm_keys(
            context, keygen, galois_keys, relin_keys, config);

        MpcMatrixShares shares = make_mpc_shares(input);
        if (two_party) {
            shares = two_party->reconstruct_matrix_shares_for_compat(
                runtime::keep_local_matrix_share(shares, two_party->party()),
                "LayerNorm input");
        }
        const HostMatrix reference =
            transformer_ckks::nolinear::reference_euston_layernorm(input, config);
        const HostMatrix approx_reference =
            transformer_ckks::nolinear::reference_euston_layernorm_approx(
                input, config);

        const auto result =
            transformer_ckks::nolinear::run_euston_layernorm(
                config, context, public_key, secret_key,
                galois_keys, relin_keys, shares);
        const ErrorStats error = compare(result.normalized, reference);
        const ErrorStats approx_error =
            compare(result.normalized, approx_reference);
        const ErrorStats approximation_only =
            compare(approx_reference, reference);

        std::cout << "slot_ciphertexts=" << result.slot_ciphertexts
                  << " transfer_ciphertexts="
                  << result.slot_transfer_ciphertexts
                  << " groups_per_ciphertext="
                  << result.groups_per_ciphertext
                  << " rotations_per_sum=" << result.rotations_per_sum
                  << " total_rotations=" << result.total_rotations << '\n';
        print_stage("MPC->slot RLWE", result.mpc_to_slot_rlwe);
        print_stage("HE center", result.he_center);
        print_stage("HE square/sum", result.he_square_sum);
        print_stage("HE sqrt", result.he_sqrt);
        print_stage("HE inverse", result.he_inverse);
        print_stage("HE normalize", result.he_normalize);
        print_stage("slot RLWE->MPC", result.slot_rlwe_to_mpc);
        const std::uint64_t total_comm =
            result.mpc_to_slot_rlwe.online_comm_bytes +
            result.he_center.online_comm_bytes +
            result.he_square_sum.online_comm_bytes +
            result.he_sqrt.online_comm_bytes +
            result.he_inverse.online_comm_bytes +
            result.he_normalize.online_comm_bytes +
            result.slot_rlwe_to_mpc.online_comm_bytes;
        std::cout << std::left << std::setw(28) << "total"
                  << " time_ms=" << std::setw(12) << std::fixed
                  << std::setprecision(3) << result.total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(total_comm) << '\n';
        if (two_party) {
            two_party->sync();
            std::cout << "two_party_socket_comm_MB="
                      << std::fixed << std::setprecision(3)
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << two_party->rounds()
                      << std::defaultfloat << '\n';
        }
        std::cout << std::scientific << std::setprecision(6)
                  << "MSE_vs_plain_layernorm=" << error.mse
                  << " max_error=" << error.max_error
                  << std::defaultfloat
                  << " worst=(" << error.worst_row
                  << "," << error.worst_col
                  << ", actual=" << error.worst_actual
                  << ", expected=" << error.worst_expected << ")\n";
        std::cout << std::scientific << std::setprecision(6)
                  << "MSE_vs_approx_layernorm=" << approx_error.mse
                  << " max_error=" << approx_error.max_error
                  << " approximation_only_mse=" << approximation_only.mse
                  << " approximation_only_max=" << approximation_only.max_error
                  << std::defaultfloat << '\n';
        if (!std::isfinite(error.max_error) || error.max_error > 1e-2) {
            std::cerr << "ERROR: LayerNorm validation failed.\n";
            return 1;
        }
        std::cout << "demo_nolinear_layernorm_euston passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
