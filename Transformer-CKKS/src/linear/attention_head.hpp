#pragma once

#include "linear/linear_score.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::linear {

struct AttentionHeadConfig {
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
    std::uint64_t mask_seed = 0x4154564845414455ULL;
};

struct AttentionHeadChunkProfile {
    std::size_t offset = 0;
    std::size_t complex_block_count = 0;
    ConversionProfile mpc_to_sinc_left;
    ConversionProfile mpc_to_sinc_right;
    ConversionProfile sinc_to_mpc;
    ckks_matrix::RlweBatchCcmmStats ccmm_stats;
    double ccmm_ms = 0.0;
    double chunk_total_ms = 0.0;
};

struct AttentionHeadResult {
    MpcMatrixShares output_transposed;
    std::vector<seal::Ciphertext> output_sinc_columns;
    ConversionProfile mpc_to_sinc;
    ConversionProfile sinc_to_mpc;
    std::vector<AttentionHeadChunkProfile> chunks;
    double total_ccmm_ms = 0.0;
    double total_ms = 0.0;
};

AttentionHeadConfig bert_large_128_attention_head_config();
AttentionHeadConfig bert_large_256_attention_head_config();
AttentionHeadConfig bert_base_64_attention_head_config();
AttentionHeadConfig bert_base_128_attention_head_config();

seal::SEALContext make_attention_head_context(const AttentionHeadConfig& config);

std::vector<std::uint32_t> attention_head_galois_elts(
    const AttentionHeadConfig& config);

void create_attention_head_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    const AttentionHeadConfig& config,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys);

AttentionHeadResult run_attention_head(
    const AttentionHeadConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

AttentionHeadResult run_bert_large_128_attention_head(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

AttentionHeadResult run_bert_large_256_attention_head(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

HostMatrix open_attention_head_shares(const MpcMatrixShares& shares);

HostMatrix reference_attention_head_from_transposed_softmax_v(
    const std::vector<HostMatrix>& softmax_transposed,
    const HostMatrix& v_transposed,
    const AttentionHeadConfig& config);

}  // namespace transformer_ckks::linear
