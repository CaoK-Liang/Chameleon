#include "nolinear/softmax_euston.hpp"
#include "runtime/two_party_runtime.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using transformer_ckks::linear::HostMatrix;
using transformer_ckks::linear::MpcScoreShares;
using transformer_ckks::nolinear::EustonSoftmaxConfig;
using transformer_ckks::nolinear::EustonSoftmaxResult;
namespace runtime = transformer_ckks::runtime;

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

std::vector<HostMatrix> make_shifted_scores(const EustonSoftmaxConfig& config) {
    std::mt19937_64 rng(0x455553544f4e534dULL);
    std::uniform_real_distribution<double> dist(-10.0, 0.0);
    std::vector<HostMatrix> scores(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t h = 0; h < config.num_heads; ++h) {
        for (std::size_t r = 0; r < config.sequence_length; ++r) {
            for (std::size_t c = 0; c < config.sequence_length; ++c) {
                scores[h][r][c] = dist(rng);
            }
        }
    }
    return scores;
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

MpcScoreShares make_score_shares(const std::vector<HostMatrix>& plain) {
    MpcScoreShares shares;
    shares.p0.resize(plain.size());
    shares.p1.resize(plain.size());
    std::uint64_t seed = 0x534f46544d504353ULL;
    for (std::size_t h = 0; h < plain.size(); ++h) {
        const std::size_t rows = ckks_matrix::row_count(plain[h]);
        const std::size_t cols = ckks_matrix::col_count(plain[h]);
        shares.p0[h].assign(rows, std::vector<double>(cols, 0.0));
        shares.p1[h].assign(rows, std::vector<double>(cols, 0.0));
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                shares.p0[h][r][c] = deterministic_share(seed);
                shares.p1[h][r][c] = plain[h][r][c] - shares.p0[h][r][c];
            }
        }
    }
    return shares;
}

std::vector<HostMatrix> open_score_shares(const MpcScoreShares& shares) {
    std::vector<HostMatrix> opened = shares.p0;
    for (std::size_t h = 0; h < opened.size(); ++h) {
        for (std::size_t r = 0; r < opened[h].size(); ++r) {
            for (std::size_t c = 0; c < opened[h][r].size(); ++c) {
                opened[h][r][c] += shares.p1[h][r][c];
            }
        }
    }
    return opened;
}

struct ErrorStats {
    double mse = 0.0;
    double max_error = 0.0;
};

ErrorStats compare(const std::vector<HostMatrix>& got,
                   const std::vector<HostMatrix>& expected) {
    long double sq = 0.0L;
    std::size_t count = 0;
    double max_error = 0.0;
    for (std::size_t h = 0; h < got.size(); ++h) {
        for (std::size_t i = 0; i < got[h].size(); ++i) {
            for (std::size_t j = 0; j < got[h][i].size(); ++j) {
                const double err = got[h][i][j] - expected[h][i][j];
                sq += static_cast<long double>(err) * err;
                max_error = std::max(max_error, std::abs(err));
                ++count;
            }
        }
    }
    return {static_cast<double>(sq / static_cast<long double>(count)),
            max_error};
}

void print_stage(const std::string& name,
                 const transformer_ckks::nolinear::EustonSoftmaxStage& stage) {
    std::cout << std::left << std::setw(28) << name
              << " time_ms=" << std::setw(12) << std::fixed << std::setprecision(3)
              << stage.online_ms
              << " comm_MB=" << std::setw(10) << std::setprecision(3)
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
    const std::string model = arg_value(argc, argv, "--model=", "bert-large");
    const std::size_t sequence_length =
        static_cast<std::size_t>(std::stoull(arg_value(argc, argv, "--seq=", "128")));
    EustonSoftmaxConfig config;
    if (model == "bert-base") {
        if (sequence_length == 64) {
            config = transformer_ckks::nolinear::
                bert_base_64_euston_softmax_config();
        } else if (sequence_length == 128) {
            config = transformer_ckks::nolinear::
                bert_base_128_euston_softmax_config();
        } else {
            throw std::invalid_argument(
                "demo_nolinear_softmax_euston supports bert-base --seq=64 or --seq=128");
        }
    } else if (model == "bert-large") {
        if (sequence_length != 128) {
            throw std::invalid_argument(
                "demo_nolinear_softmax_euston supports bert-large --seq=128");
        }
        config = transformer_ckks::nolinear::
            bert_large_128_euston_softmax_config();
    } else {
        throw std::invalid_argument("--model must be bert-large or bert-base");
    }
    config.he_threads = 8;
    bool requested_euston_trick = false;
    runtime::TwoPartyConfig two_party_config =
        runtime::parse_two_party_config(argc, argv);
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--euston-trick") {
            requested_euston_trick = true;
        } else if (arg == "-r" || arg == "--party" ||
                   arg == "-p" || arg == "--port" ||
                   arg == "--ip" || arg == "--address") {
            ++i;
        } else if (arg == "--2pc" || arg == "--two-party" ||
                   arg == "--quiet-2pc" ||
                   arg.rfind("--party=", 0) == 0 ||
                   arg.rfind("--role=", 0) == 0 ||
                   arg.rfind("--port=", 0) == 0 ||
                   arg.rfind("--ip=", 0) == 0 ||
                   arg.rfind("--address=", 0) == 0) {
            continue;
        } else if (arg.rfind("--threads=", 0) == 0) {
            config.he_threads = std::max(1, std::stoi(arg.substr(10)));
        } else if (arg.rfind("--model=", 0) == 0 ||
                   arg.rfind("--seq=", 0) == 0) {
            continue;
        } else if (!arg.empty() && arg[0] != '-') {
            config.he_threads = std::max(1, std::stoi(arg));
        }
    }
    std::unique_ptr<runtime::TwoPartyRuntime> two_party;
    if (two_party_config.enabled) {
        two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
    }
    runtime::ScopedActiveRuntime active_runtime(two_party.get());
    if (requested_euston_trick) {
        std::cerr << "Euston patched-SEAL scale metadata tricks are already "
                     "enabled by default for this demo.\n";
    }

    std::cout << "Euston column-packed softmax demo\n";
    std::cout << "model=" << model
              << " seq=" << config.sequence_length
              << " heads=" << config.num_heads
              << " N=" << config.poly_modulus_degree
              << " scale=2^" << config.scale_bits
              << " public_exp_shift=" << config.public_exp_shift
              << " threads=" << config.he_threads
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

    auto context =
        transformer_ckks::nolinear::make_euston_softmax_context(config);
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);
    seal::GaloisKeys galois_keys;
    seal::RelinKeys relin_keys;
    transformer_ckks::nolinear::create_euston_softmax_keys(
        context, keygen, galois_keys, relin_keys, config);
    runtime::sync_seal_object_from_alice(two_party.get(), context, public_key);
    runtime::sync_seal_object_from_alice(two_party.get(), context, galois_keys);
    runtime::sync_seal_object_from_alice(two_party.get(), context, relin_keys);

    const std::vector<HostMatrix> shifted_scores = make_shifted_scores(config);
    MpcScoreShares shifted_score_shares = make_score_shares(shifted_scores);
    if (two_party) {
        shifted_score_shares =
            runtime::keep_local_score_share(shifted_score_shares,
                                            two_party->party());
    }
    const std::vector<HostMatrix> reference =
        transformer_ckks::nolinear::reference_euston_softmax(
            shifted_scores, config);

    EustonSoftmaxResult result =
        transformer_ckks::nolinear::run_euston_softmax_mpc(
            config, context, public_key, secret_key,
            galois_keys, relin_keys, shifted_score_shares);
    MpcScoreShares probabilities_for_check = result.probabilities_mpc;
    if (two_party) {
        probabilities_for_check = two_party->reconstruct_score_shares_for_compat(
            result.probabilities_mpc, "softmax output validation");
    }
    const ErrorStats error = compare(open_score_shares(probabilities_for_check),
                                     reference);

    std::cout << "slot_ciphertexts=" << result.slot_ciphertexts
              << " transfer_ciphertexts=" << result.slot_transfer_ciphertexts
              << " rotations_per_ciphertext=" << result.rotations_per_ciphertext
              << " total_rotations=" << result.total_rotations << '\n';
    print_stage("MPC->slot RLWE", result.mpc_to_slot_rlwe);
    print_stage("HE exp_5", result.he_exp);
    print_stage("HE rotation sum", result.he_rotation_sum);
    print_stage("HE inverse", result.he_inverse);
    print_stage("HE normalize", result.he_normalize);
    print_stage("slot RLWE->MPC", result.slot_rlwe_to_mpc);
    const std::uint64_t total_comm =
        result.mpc_to_slot_rlwe.online_comm_bytes +
        result.he_exp.online_comm_bytes +
        result.he_rotation_sum.online_comm_bytes +
        result.he_inverse.online_comm_bytes +
        result.he_normalize.online_comm_bytes +
        result.slot_rlwe_to_mpc.online_comm_bytes;
    std::cout << std::left << std::setw(28) << "total"
              << " time_ms=" << std::setw(12) << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << std::setw(10) << std::setprecision(3)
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
              << "MSE_vs_plain_softmax=" << error.mse
              << " max_error=" << error.max_error << '\n';
    return 0;
}
