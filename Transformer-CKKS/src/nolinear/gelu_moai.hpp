#pragma once

#include "linear/mpc_types.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct MoaiGeluConfig {
    std::size_t sequence_length = 128;
    std::size_t intermediate_size = 4096;
    bool transposed_input = true;

    std::size_t poly_modulus_degree = 32768;
    std::vector<int> coeff_modulus_bits =
        {60, 40, 40, 40, 40, 40, 40, 40, 60};
    int scale_bits = 40;
    int he_threads = 8;
    int mpc_threads = 32;

    double input_scale_factor = 0.1;
    std::uint64_t mask_seed = 0x47454c554d4f4149ULL;
};

struct MoaiGeluStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct MoaiGeluResult {
    linear::MpcMatrixShares gelu_mpc;
    linear::HostMatrix gelu;

    MoaiGeluStage mpc_to_slot_rlwe;
    MoaiGeluStage he_polynomial;
    MoaiGeluStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t groups_per_ciphertext = 0;
    double total_ms = 0.0;
};

MoaiGeluConfig bert_large_128_moai_gelu_config();
MoaiGeluConfig bert_large_256_moai_gelu_config();
MoaiGeluConfig bert_base_64_moai_gelu_config();
MoaiGeluConfig bert_base_128_moai_gelu_config();

seal::SEALContext make_moai_gelu_context(
    const MoaiGeluConfig& config);

void create_moai_gelu_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const MoaiGeluConfig& config);

MoaiGeluResult run_moai_gelu(
    const MoaiGeluConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares);

linear::HostMatrix open_moai_gelu_shares(
    const linear::MpcMatrixShares& shares);

linear::HostMatrix reference_moai_gelu_polynomial(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config);

linear::HostMatrix reference_exact_gelu(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config);

}  // namespace transformer_ckks::nolinear
