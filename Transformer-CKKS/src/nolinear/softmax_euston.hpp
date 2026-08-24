#pragma once

#include "linear/mpc_types.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct EustonSoftmaxConfig {
    std::size_t sequence_length = 128;
    std::size_t num_heads = 16;

    // Scores are produced as K * Q^T in the transposed inference flow.  A
    // softmax column is therefore one query column over the key dimension.
    bool transposed_scores = true;
    double attention_score_scale = 1.0;
    double public_exp_shift = 0.0;

    std::size_t poly_modulus_degree = 32768;
    std::vector<int> coeff_modulus_bits =
        {58, 38, 38, 38, 38, 38, 38, 38, 38,
         38, 38, 38, 38, 38, 38, 38, 42, 58};
    int scale_bits = 38;
    int he_threads = 1;
    int mpc_threads = 32;

    // Euston cipher_exp_5 and inverse parameters. The exp input scaling
    // and inverse pre/post scaling are represented through CKKS scale
    // metadata, matching Euston's patched-SEAL evaluator style.
    double inverse_bound = 32.0;
    int inverse_iters = 4;
    bool use_euston_scale_metadata_tricks = true;
    int exp_range_reduction_power = 1;
};

struct EustonSoftmaxStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct EustonSoftmaxResult {
    linear::MpcScoreShares probabilities_mpc;
    std::vector<linear::HostMatrix> probabilities;

    EustonSoftmaxStage mpc_to_slot_rlwe;
    EustonSoftmaxStage he_exp;
    EustonSoftmaxStage he_rotation_sum;
    EustonSoftmaxStage he_inverse;
    EustonSoftmaxStage he_normalize;
    EustonSoftmaxStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t rotations_per_ciphertext = 0;
    std::size_t total_rotations = 0;
    double total_ms = 0.0;
};

EustonSoftmaxConfig bert_large_128_euston_softmax_config();
EustonSoftmaxConfig gpt2_64_euston_softmax_config();
EustonSoftmaxConfig bert_base_128_euston_softmax_config();

seal::SEALContext make_euston_softmax_context(
    const EustonSoftmaxConfig& config);

void create_euston_softmax_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonSoftmaxConfig& config);

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const std::vector<linear::HostMatrix>& shifted_scores);

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcScoreShares& shifted_score_shares);

std::vector<linear::HostMatrix> reference_euston_softmax(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config);

std::vector<linear::HostMatrix> reference_euston_softmax_approx(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config);

}  // namespace transformer_ckks::nolinear
