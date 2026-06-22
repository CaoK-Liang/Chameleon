#include "nolinear/gelu_moai.hpp"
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
using MoaiGeluConfig = transformer_ckks::nolinear::MoaiGeluConfig;
using MoaiGeluStage = transformer_ckks::nolinear::MoaiGeluStage;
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

HostMatrix make_gelu_input(const MoaiGeluConfig& config) {
    HostMatrix input(config.intermediate_size,
                     std::vector<double>(config.sequence_length, 0.0));
    std::mt19937_64 rng(0x47454c55494e5055ULL);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            double value = dist(rng);
            value = std::max(-6.0, std::min(6.0, value));
            input[row][col] = value;
        }
    }
    return input;
}

MpcMatrixShares make_mpc_shares(const HostMatrix& plain) {
    MpcMatrixShares shares;
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::uint64_t seed = 0x47454c554d504353ULL;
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

void print_stage(const std::string& name, const MoaiGeluStage& stage) {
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

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t sequence_length =
            static_cast<std::size_t>(
                std::stoull(arg_value(argc, argv, "--seq=", "128")));
        MoaiGeluConfig config;
        if (model == "bert-base") {
            if (sequence_length == 64) {
                config = transformer_ckks::nolinear::
                    bert_base_64_moai_gelu_config();
            } else if (sequence_length == 128) {
                config = transformer_ckks::nolinear::
                    bert_base_128_moai_gelu_config();
            } else {
                throw std::invalid_argument(
                    "demo_nolinear_gelu_moai supports bert-base --seq=64 or --seq=128");
            }
        } else if (model == "bert-large") {
            if (sequence_length == 128) {
                config = transformer_ckks::nolinear::
                    bert_large_128_moai_gelu_config();
            } else if (sequence_length == 256) {
                config = transformer_ckks::nolinear::
                    bert_large_256_moai_gelu_config();
            } else {
                throw std::invalid_argument(
                    "demo_nolinear_gelu_moai supports bert-large --seq=128 or --seq=256");
            }
        } else {
            throw std::invalid_argument("--model must be bert-large or bert-base");
        }
        config.he_threads =
            std::stoi(arg_value(argc, argv, "--threads=", "8"));
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }

#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(config.he_threads);
#endif

        std::cout << "MOAI slot-packed GELU demo\n";
        std::cout << "model=" << model
                  << " seq=" << config.sequence_length
                  << " intermediate=" << config.intermediate_size
                  << " N=" << config.poly_modulus_degree
                  << " scale=2^" << config.scale_bits
                  << " threads=" << config.he_threads
                  << " input_scale_factor=" << config.input_scale_factor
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
            transformer_ckks::nolinear::make_moai_gelu_context(config);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        seal::GaloisKeys galois_keys;
        seal::RelinKeys relin_keys;
        transformer_ckks::nolinear::create_moai_gelu_keys(
            context, keygen, galois_keys, relin_keys, config);

        const HostMatrix input = make_gelu_input(config);
        MpcMatrixShares shares = make_mpc_shares(input);
        if (two_party) {
            shares = two_party->reconstruct_matrix_shares_for_compat(
                runtime::keep_local_matrix_share(shares, two_party->party()),
                "GELU input");
        }
        const HostMatrix reference_poly =
            transformer_ckks::nolinear::reference_moai_gelu_polynomial(
                input, config);
        const HostMatrix reference_exact =
            transformer_ckks::nolinear::reference_exact_gelu(input, config);

        const auto result = transformer_ckks::nolinear::run_moai_gelu(
            config, context, public_key, secret_key,
            galois_keys, relin_keys, shares);
        const ErrorStats error_poly = compare(result.gelu, reference_poly);
        const ErrorStats error_exact = compare(result.gelu, reference_exact);

        std::cout << "slot_ciphertexts=" << result.slot_ciphertexts
                  << " transfer_ciphertexts="
                  << result.slot_transfer_ciphertexts
                  << " groups_per_ciphertext="
                  << result.groups_per_ciphertext << '\n';
        print_stage("MPC->slot RLWE", result.mpc_to_slot_rlwe);
        print_stage("HE MOAI GELU poly", result.he_polynomial);
        print_stage("slot RLWE->MPC", result.slot_rlwe_to_mpc);
        const std::uint64_t total_comm =
            result.mpc_to_slot_rlwe.online_comm_bytes +
            result.he_polynomial.online_comm_bytes +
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
                  << "MSE_vs_MOAI_poly=" << error_poly.mse
                  << " max_error=" << error_poly.max_error
                  << " worst=(" << error_poly.worst_row
                  << "," << error_poly.worst_col
                  << ", actual=" << error_poly.worst_actual
                  << ", expected=" << error_poly.worst_expected << ")\n";
        std::cout << "MSE_vs_exact_GELU=" << error_exact.mse
                  << " max_error=" << error_exact.max_error
                  << std::defaultfloat
                  << " worst=(" << error_exact.worst_row
                  << "," << error_exact.worst_col
                  << ", actual=" << error_exact.worst_actual
                  << ", expected=" << error_exact.worst_expected << ")\n";
        if (!std::isfinite(error_poly.max_error) ||
            error_poly.max_error > 1e-2) {
            std::cerr << "ERROR: MOAI GELU polynomial validation failed.\n";
            return 1;
        }
        std::cout << "demo_nolinear_gelu_moai passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
