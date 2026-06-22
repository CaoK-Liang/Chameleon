#pragma once

#include "matrix.hpp"
#include "options.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ckks_matrix {

seal::SEALContext make_ckks_context(const Options& options);

std::vector<seal::Ciphertext> encrypt_matrix_strips(
    const seal::SEALContext& context, const seal::PublicKey& public_key, const HostMatrix& matrix,
    size_t rows_per_ciphertext, long double scale);

void mod_decomp_to_matrices(const seal::SEALContext& context, const std::vector<seal::Ciphertext>& ciphertexts,
                           size_t rows, size_t cols, size_t rows_per_ciphertext,
                           std::vector<std::vector<uint64_t>>& a_matrix,
                           std::vector<std::vector<uint64_t>>& b_matrix);

seal::Ciphertext make_ciphertext_from_coeff_polys(const seal::SEALContext& context, seal::parms_id_type parms_id,
                                              const std::vector<std::vector<uint64_t>>& c0_coeffs,
                                              const std::vector<std::vector<uint64_t>>& c1_coeffs,
                                              double scale);

HostMatrix decrypt_coefficient_packed_matrix(const seal::SEALContext& context, const seal::SecretKey& secret_key,
                                           const std::vector<seal::Ciphertext>& ciphertexts,
                                           size_t rows, size_t cols, size_t rows_per_ciphertext);

std::vector<uint32_t> ciphertext_modulus_bits(const seal::SEALContext& context, const seal::Ciphertext& ciphertext);
uint32_t sum_bits(const std::vector<uint32_t>& bits);
double ciphertext_modulus_log2(const seal::SEALContext& context, const seal::Ciphertext& ciphertext);
long double last_ciphertext_modulus(const seal::SEALContext& context, const seal::Ciphertext& ciphertext);
void print_ciphertext_chain(const seal::SEALContext& context, const std::string& label,
                          const seal::Ciphertext& ciphertext);

}  // namespace ckks_matrix
