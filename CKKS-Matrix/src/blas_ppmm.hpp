#pragma once

#include "matrix.hpp"
#include "modular_arith.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix {

#if defined(CKKS_MATRIX_USE_OPENBLAS)
std::vector<int64_t> encode_plain_matrix_for_blas(const HostMatrix& plain_matrix, long double plain_scale);

int get_blas_thread_count();
void set_blas_thread_count(int thread_count);

void compute_blas_ub_tower(const std::vector<uint64_t>& b_tower_matrix, const std::vector<int64_t>& encoded_u,
                        const MontgomeryReducer& reducer, std::vector<uint64_t>& result, size_t plaintext_rows,
                        size_t shared_dim, size_t ciphertext_cols);

void pack_blas_ub_strip(const std::vector<std::vector<uint64_t>>& tower_products,
                     std::vector<std::vector<uint64_t>>& b_coeffs, size_t strip, size_t ciphertext_cols,
                     size_t rows_per_ciphertext);

void compute_blas_ua_tower(const std::vector<uint64_t>& a_tower_matrix, const std::vector<int64_t>& encoded_u,
                        const MontgomeryReducer& reducer, std::vector<uint64_t>& result, size_t plaintext_rows,
                        size_t shared_dim, size_t poly_modulus_degree);

void compute_blas_ua_tower_parallel(const std::vector<uint64_t>& a_tower_matrix, const std::vector<int64_t>& encoded_u,
                              const MontgomeryReducer& reducer, std::vector<uint64_t>& result,
                              size_t plaintext_rows, size_t shared_dim, size_t poly_modulus_degree, int thread_count);

void compute_blas_ua_tower_from_coeff_view(
    const std::vector<seal::Ciphertext>& coeff_ciphertexts,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols,
    size_t rows_per_ciphertext,
    size_t poly_modulus_degree,
    size_t tower,
    int thread_count);

void compute_blas_right_multiply_tower(const std::vector<uint64_t>& left_tower_matrix,
                                   const std::vector<int64_t>& encoded_right,
                                   const MontgomeryReducer& reducer,
                                   std::vector<uint64_t>& result,
                                   size_t left_rows, size_t shared_dim, size_t right_cols);

void pack_blas_ua_component_strip(const std::vector<std::vector<uint64_t>>& tower_products,
                              std::vector<std::vector<uint64_t>>& coeffs, size_t component, size_t strip,
                              size_t ciphertext_cols, size_t rows_per_ciphertext, size_t poly_modulus_degree);
#endif

}  // namespace ckks_matrix
