#pragma once

#include "linear/linear_QKV.hpp"
#include "rlwe_batch_ccmm.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::linear {

struct LinearScoreConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t num_heads = 16;
    std::size_t head_dim = 64;
    std::size_t block_dim = 64;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool pretranspose_right_mpc = true;
    int sinc_pack_column_threads = 1;
    std::uint64_t mask_seed = 0x53434f52454c494eULL;
};

struct LinearScoreChunkProfile {
    std::size_t offset = 0;
    std::size_t complex_block_count = 0;
    ConversionProfile mpc_to_sinc_left;
    ConversionProfile mpc_to_sinc_right;
    ConversionProfile sinc_to_mpc;
    ckks_matrix::RlweBatchCcmmStats ccmm_stats;
    double ccmm_ms = 0.0;
    double chunk_total_ms = 0.0;
};

struct LinearScoreResult {
    MpcScoreShares scores;
    std::vector<seal::Ciphertext> score_sinc_columns;
    ConversionProfile mpc_to_sinc;
    ConversionProfile sinc_to_mpc;
    std::vector<LinearScoreChunkProfile> chunks;
    double total_ccmm_ms = 0.0;
    double total_ms = 0.0;
};

LinearScoreConfig bert_large_128_score_config();
LinearScoreConfig bert_large_256_score_config();
LinearScoreConfig bert_base_64_score_config();
LinearScoreConfig bert_base_128_score_config();

seal::SEALContext make_linear_score_context(const LinearScoreConfig& config);

std::vector<std::uint32_t> linear_score_galois_elts(
    const LinearScoreConfig& config);

void create_linear_score_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    const LinearScoreConfig& config,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys);

LinearScoreResult run_linear_score(
    const LinearScoreConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

LinearScoreResult run_bert_large_128_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

LinearScoreResult run_bert_large_256_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

std::vector<HostMatrix> open_score_shares(const MpcScoreShares& shares);

std::vector<HostMatrix> reference_scores_from_transposed_qk(
    const HostMatrix& q_transposed,
    const HostMatrix& k_transposed,
    const LinearScoreConfig& config);

}  // namespace transformer_ckks::linear
