#pragma once

#include <cstdint>
#include <vector>

#include <seal/seal.h>

namespace ckks_matrix {

struct RlweTransposeStats {
  double pre_millis = 0.0;
  double tweak1_millis = 0.0;
  double automorphism_millis = 0.0;
  double tweak2_millis = 0.0;
  double finalize_millis = 0.0;
};

std::vector<std::uint32_t> rlwe_transpose_galois_elts(std::size_t ring_degree);

std::vector<seal::Ciphertext> rlwe_tweak(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &ciphertexts);

std::vector<seal::Ciphertext> rlwe_fast_transpose(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const std::vector<seal::Ciphertext> &ciphertexts,
    RlweTransposeStats *stats = nullptr);

std::vector<seal::Ciphertext> rlwe_fast_transpose_dim(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t logical_dim,
    RlweTransposeStats *stats = nullptr);

} // namespace ckks_matrix
