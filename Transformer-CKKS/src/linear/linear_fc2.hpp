#pragma once

#include "algorithm2.hpp"
#include "linear/linear_QKV.hpp"
#include "matrix.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace transformer_ckks::linear {

struct LinearFc2Config {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t intermediate_size = 4096;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool branch_openmp = true;
    int branch_threads = 8;
    std::uint64_t mask_seed = 0x4643324d41534bULL;
};

struct LinearFc2Profile {
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
    bool ok = false;
    std::string error_message;
};

struct LinearFc2Result {
    MpcMatrixShares output_transposed;
    std::vector<seal::Ciphertext> output_coeff_rlwe;

    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats input_decomp;
    LinearFc2Profile projection;
    double total_ms = 0.0;
};

LinearFc2Config bert_large_128_linear_fc2_config();
LinearFc2Config bert_large_256_linear_fc2_config();
LinearFc2Config bert_base_64_linear_fc2_config();
LinearFc2Config bert_base_128_linear_fc2_config();

std::size_t linear_fc2_rows_per_ciphertext(
    const LinearFc2Config& config);

seal::SEALContext make_linear_fc2_context(
    const LinearFc2Config& config);

std::vector<ckks_matrix::ModPackSwitchingKey>
create_linear_fc2_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearFc2Config& config);

LinearFc2Result run_linear_fc2(
    const LinearFc2Config& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed);

LinearFc2Result run_bert_large_128_linear_fc2(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed);

LinearFc2Result run_bert_large_256_linear_fc2(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed);

HostMatrix open_linear_fc2_shares(const MpcMatrixShares& shares);

HostMatrix reference_linear_fc2_from_transposed(
    const HostMatrix& fc2_weight_transposed,
    const HostMatrix& gelu_transposed,
    const LinearFc2Config& config);

}  // namespace transformer_ckks::linear
