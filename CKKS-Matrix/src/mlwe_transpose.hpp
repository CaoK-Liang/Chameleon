#pragma once

#include "algorithm2.hpp"
#include "rlwe_transpose.hpp"

#include <cstddef>

#include <seal/seal.h>

namespace ckks_matrix {

struct MlweTransposeStats {
  double to_rlwe_millis = 0.0;
  RlweTransposeStats rlwe;
  double to_mlwe_millis = 0.0;
};

MlweMatrixCiphertext mlwe_fast_transpose(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const MlweMatrixCiphertext &state,
    std::size_t rows_per_ciphertext,
    MlweTransposeStats *stats = nullptr);

MlweMatrixCiphertext mlwe_fast_transpose_square(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const MlweMatrixCiphertext &state,
    std::size_t rows_per_ciphertext,
    MlweTransposeStats *stats = nullptr);

} // namespace ckks_matrix
