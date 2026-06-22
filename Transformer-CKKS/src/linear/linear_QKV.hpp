#pragma once

#include "algorithm2.hpp"
#include "linear/mpc_types.hpp"
#include "matrix.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace transformer_ckks::linear {

struct ConversionProfile {
    std::uint64_t online_comm_bytes = 0;
    std::uint64_t offline_comm_bytes = 0;
    std::uint64_t total_comm_bytes = 0;
    double online_ms = 0.0;
    double offline_ms = 0.0;
    double total_ms = 0.0;
};

struct LinearQkvConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool branch_openmp = true;
    int branch_threads = 8;
    bool parallel_projections = false;
    bool stack_fusion = true;
    std::uint64_t mask_seed = 0x51564b564c494e45ULL;
};

struct LinearQkvWeights {
    // Bert-large uses H^T as input, so each projection is W_*^T * H^T.
    // Each matrix must have shape hidden_size x hidden_size.
    HostMatrix q_transposed;
    HostMatrix k_transposed;
    HostMatrix v_transposed;
};

struct LinearQkvProjectionProfile {
    std::string name;
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
    bool ok = false;
    std::string error_message;
};

struct LinearQkvResult {
    MpcMatrixShares q;
    MpcMatrixShares k;
    MpcMatrixShares v;

    // Coefficient-packed CKKS outputs before the final CKKS->MPC bridge.
    std::vector<seal::Ciphertext> q_coeff_rlwe;
    std::vector<seal::Ciphertext> k_coeff_rlwe;
    std::vector<seal::Ciphertext> v_coeff_rlwe;

    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats shared_input_decomp;
    bool stack_fused = false;
    LinearQkvProjectionProfile stack_profile;
    LinearQkvProjectionProfile q_profile;
    LinearQkvProjectionProfile k_profile;
    LinearQkvProjectionProfile v_profile;
    double total_ms = 0.0;
};

LinearQkvConfig bert_large_128_config();
LinearQkvConfig bert_large_256_config();
LinearQkvConfig bert_base_64_config();
LinearQkvConfig bert_base_128_config();

std::size_t rows_per_ciphertext(const LinearQkvConfig& config);

seal::SEALContext make_linear_qkv_context(const LinearQkvConfig& config);

std::vector<ckks_matrix::ModPackSwitchingKey> create_linear_qkv_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearQkvConfig& config);

LinearQkvResult run_linear_qkv(
    const LinearQkvConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

LinearQkvResult run_bert_large_128_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

LinearQkvResult run_bert_large_256_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

}  // namespace transformer_ckks::linear
