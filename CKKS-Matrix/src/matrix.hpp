#pragma once

#include <cstddef>
#include <vector>

namespace ckks_matrix {

using HostMatrix = std::vector<std::vector<double>>;

struct MatmulShape {
    size_t plaintext_rows = 0;
    size_t shared_dim = 0;
    size_t ciphertext_cols = 0;
};

size_t row_count(const HostMatrix& matrix);
size_t col_count(const HostMatrix& matrix);
size_t output_rows(const MatmulShape& shape);
size_t output_cols(const MatmulShape& shape);

void validate_matrix_for_packing(size_t rows, size_t cols, size_t poly_modulus_degree, const char* label);
void validate_matmul_shape(const MatmulShape& shape, size_t poly_modulus_degree);
void validate_panel_matmul_shape(const MatmulShape& shape, size_t poly_modulus_degree);

HostMatrix make_cipher_matrix(size_t rows, size_t cols);
HostMatrix make_plain_matrix(size_t rows, size_t cols);
HostMatrix make_cipher_matrix(size_t dim);
HostMatrix make_plain_matrix(size_t dim);
HostMatrix multiply_plain_matrices(const HostMatrix& u, const HostMatrix& m);
void check_close(const HostMatrix& actual, const HostMatrix& expected, double tolerance);

}  // namespace ckks_matrix
