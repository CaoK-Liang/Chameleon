#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <seal/seal.h>

namespace ckks_matrix {

struct RlweBatchCcmmStats {
    double right_cmt_ms = 0.0;
    double ppmm_ms = 0.0;
    double first_result_cmt_ms = 0.0;
    double second_result_cmt_ms = 0.0;
    double relin_ms = 0.0;
    double combine_rescale_ms = 0.0;
};

struct RlweBatchCcmmPrecision {
    double max_abs_error = 0.0;
    double relative_accuracy_bits = 0.0;
    double mse = 0.0;
    double max_reference = 0.0;
};

struct RlweBatchCcmmProbeStage {
    std::string name;
    RlweBatchCcmmPrecision precision;
};

struct RlweBatchCcmmProbeReport {
    std::vector<RlweBatchCcmmProbeStage> stages;
    RlweBatchCcmmStats full_ccmm_stats;
};

std::vector<std::uint32_t> rlwe_batch_cmt_galois_elts(
    std::size_t ring_degree, std::size_t matrix_dim);

std::vector<seal::Ciphertext> rlwe_encrypt_rk_constant_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<std::vector<double>> &matrix,
    std::size_t matrix_dim,
    long double scale);

std::vector<seal::Ciphertext> rlwe_encrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<HostMatrix> &batch_matrices,
    std::size_t matrix_dim,
    long double scale);

std::vector<seal::Ciphertext> rlwe_batch_ccmm(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);

std::vector<seal::Ciphertext> rlwe_batch_ccmm_right_transposed(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_transposed_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);

std::vector<std::vector<std::vector<double>>> rlwe_decrypt_rk_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim);

std::vector<HostMatrix> rlwe_decrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim,
    std::size_t batch_count);

RlweBatchCcmmProbeReport rlwe_batch_ccmm_precision_probe(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    const std::vector<HostMatrix> &left_batch,
    const std::vector<HostMatrix> &right_batch,
    std::size_t matrix_dim);

}  // namespace ckks_matrix
