#pragma once

#include "matrix.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix {

struct MlweMatrixCiphertext {
    seal::parms_id_type parms_id;
    double scale = 1.0;
    size_t rows = 0;
    size_t cols = 0;
    std::vector<std::vector<uint64_t>> a_towers;
    std::vector<std::vector<uint64_t>> b_towers;
};

struct PtCtTimingStats {
    long long rlwe_to_mlwe_micros = 0;
    long long ub_micros = 0;
    long long ua_micros = 0;
    long long mlwe_rescale_micros = 0;
    long long mlwe_to_rlwe_micros = 0;
};

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale);

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_parallel(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale);

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp);

MlweMatrixCiphertext decompose_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings);

MlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

MlweMatrixCiphertext encrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const HostMatrix& matrix,
    size_t rows_per_ciphertext,
    long double scale,
    bool open_mp);

MlweMatrixCiphertext multiply_plain_matrix_mlwe_chain(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& initial_state,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp);

HostMatrix decrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& state,
    size_t rows_per_ciphertext);

MlweMatrixCiphertext add_plain_matrix_to_mlwe(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext);

MlweMatrixCiphertext add_mlwe_to_plain_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& ciphertext,
    const HostMatrix& plain_matrix);

MlweMatrixCiphertext add_mlwe_ciphertexts(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& lhs,
    const MlweMatrixCiphertext& rhs);

}  // namespace ckks_matrix
