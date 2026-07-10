#pragma once

#include "linear/mpc_types.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct EustonLayerNormConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    bool transposed_input = true;

    std::size_t poly_modulus_degree = 16384;
    std::vector<int> coeff_modulus_bits =
        {58, 42, 42, 42, 42, 42, 42, 53, 53, 40, 58};
    int scale_bits = 40;
    int he_threads = 8;
    int mpc_threads = 32;
    bool use_euston_scale_metadata_tricks = true;

    double variance_magnify = 1024.0;
    double epsilon = 1e-12;
    // If positive, use this public calibration value as the expected
    // sum_i (x_i - mean)^2 before the sqrt approximation. With Euston
    // scale-metadata tricks enabled, the HE path snaps it to the nearest
    // power of two so CKKS scale metadata remains valid.
    double calibration_sum_sq = 0.0;
    double inverse_bound = 2.0;
    int inverse_iters = 2;
    int sqrt_poly_degree = 3;
    std::uint64_t mask_seed = 0x4c4e455553544f4eULL;

    // Optional public affine parameters. Empty vectors mean gamma=1, beta=0.
    std::vector<double> gamma;
    std::vector<double> beta;
};

struct EustonLayerNormStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct EustonLayerNormResult {
    linear::MpcMatrixShares normalized_mpc;
    linear::HostMatrix normalized;

    EustonLayerNormStage mpc_to_slot_rlwe;
    EustonLayerNormStage he_center;
    EustonLayerNormStage he_square_sum;
    EustonLayerNormStage he_sqrt;
    EustonLayerNormStage he_inverse;
    EustonLayerNormStage he_normalize;
    EustonLayerNormStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t groups_per_ciphertext = 0;
    std::size_t rotations_per_sum = 0;
    std::size_t total_rotations = 0;
    double total_ms = 0.0;
};

EustonLayerNormConfig bert_large_128_euston_layernorm_config();
EustonLayerNormConfig bert_large_256_euston_layernorm_config();
EustonLayerNormConfig gpt2_64_euston_layernorm_config();
EustonLayerNormConfig bert_base_128_euston_layernorm_config();

seal::SEALContext make_euston_layernorm_context(
    const EustonLayerNormConfig& config);

void create_euston_layernorm_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config);

EustonLayerNormResult run_euston_layernorm(
    const EustonLayerNormConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares);

linear::HostMatrix open_layernorm_shares(
    const linear::MpcMatrixShares& shares);

linear::HostMatrix reference_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config);

linear::HostMatrix reference_euston_layernorm_approx(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config);

}  // namespace transformer_ckks::nolinear
