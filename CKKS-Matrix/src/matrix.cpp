#include "matrix.hpp"

#include "timing.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ckks_matrix {

namespace {

bool is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

}  // namespace

size_t row_count(const HostMatrix& matrix) {
    return matrix.size();
}

size_t col_count(const HostMatrix& matrix) {
    return matrix.empty() ? 0 : matrix.front().size();
}

size_t output_rows(const MatmulShape& shape) {
    return shape.plaintext_rows;
}

size_t output_cols(const MatmulShape& shape) {
    return shape.ciphertext_cols;
}

void validate_matrix_for_packing(size_t rows, size_t cols, size_t poly_modulus_degree, const char* label) {
    if (!is_power_of_two(rows) || !is_power_of_two(cols))
        throw std::invalid_argument(std::string(label) + " rows and columns must be powers of two");
    if (cols > poly_modulus_degree)
        throw std::invalid_argument(std::string(label) + " column count must be no larger than ring dimension");
    if ((rows * cols) % poly_modulus_degree != 0)
        throw std::invalid_argument(std::string(label) + " row_count * column_count must be a multiple of ring dimension");

    const size_t rows_per_ciphertext = poly_modulus_degree / cols;
    if (rows % rows_per_ciphertext != 0)
        throw std::invalid_argument(std::string(label) + " row count must be a multiple of rows_per_ciphertext");
}

void validate_matmul_shape(const MatmulShape& shape, size_t poly_modulus_degree) {
    validate_matrix_for_packing(shape.shared_dim, shape.ciphertext_cols, poly_modulus_degree, "ciphertext matrix");
    validate_matrix_for_packing(shape.plaintext_rows, shape.ciphertext_cols, poly_modulus_degree, "output matrix");
    if (!is_power_of_two(shape.plaintext_rows) || !is_power_of_two(shape.shared_dim))
        throw std::invalid_argument("plaintext matrix rows and columns must be powers of two");
}

void validate_panel_matmul_shape(const MatmulShape& shape, size_t poly_modulus_degree) {
    if (shape.plaintext_rows == 0 || shape.shared_dim == 0 || shape.ciphertext_cols == 0)
        throw std::invalid_argument("panel MatmulShape dimensions must be non-zero");
    if (!is_power_of_two(shape.ciphertext_cols))
        throw std::invalid_argument("panel ciphertext matrix columns must be a power of two");
    if (shape.ciphertext_cols > poly_modulus_degree)
        throw std::invalid_argument("panel ciphertext matrix column count must be no larger than ring dimension");
    if (poly_modulus_degree % shape.ciphertext_cols != 0)
        throw std::invalid_argument("panel ciphertext columns must divide ring dimension");

    const size_t rows_per_ciphertext = poly_modulus_degree / shape.ciphertext_cols;
    if (shape.shared_dim % rows_per_ciphertext != 0)
        throw std::invalid_argument("panel ciphertext row count must be a multiple of rows_per_ciphertext");
    if (shape.plaintext_rows % rows_per_ciphertext != 0)
        throw std::invalid_argument("panel output row count must be a multiple of rows_per_ciphertext");
}

HostMatrix make_cipher_matrix(size_t rows, size_t cols) {
    HostMatrix m(rows, std::vector<double>(cols));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            const int bucket = static_cast<int>((13 * i + 7 * j + 5 * ((i * j + 3) % 19) + 3) % 37);
            m[i][j] = (static_cast<double>(bucket) - 18.5) / 48.0;
        }
    }
    return m;
}

HostMatrix make_plain_matrix(size_t rows, size_t cols) {
    HostMatrix u(rows, std::vector<double>(cols));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            const int bucket = static_cast<int>((11 * i + 17 * j + 7 * ((i + 1) * (j + 3) % 23) + 5) % 43);
            u[i][j] = (static_cast<double>(bucket) - 21.5) / 96.0;
        }
    }
    return u;
}

HostMatrix make_cipher_matrix(size_t dim) {
    return make_cipher_matrix(dim, dim);
}

HostMatrix make_plain_matrix(size_t dim) {
    return make_plain_matrix(dim, dim);
}

HostMatrix multiply_plain_matrices(const HostMatrix& u, const HostMatrix& m) {
    Timer timer("Plain reference multiply");
    const size_t left_rows = row_count(u);
    const size_t shared_dim = col_count(u);
    const size_t right_rows = row_count(m);
    const size_t right_cols = col_count(m);
    if (shared_dim != right_rows)
        throw std::invalid_argument("multiply_plain_matrices dimension mismatch");

    HostMatrix result(left_rows, std::vector<double>(right_cols, 0.0));
    for (size_t i = 0; i < left_rows; ++i) {
        for (size_t k = 0; k < shared_dim; ++k) {
            const double s = u[i][k];
            if (s == 0.0)
                continue;
            for (size_t j = 0; j < right_cols; ++j)
                result[i][j] += s * m[k][j];
        }
    }
    return result;
}

void check_close(const HostMatrix& actual, const HostMatrix& expected, double tolerance) {
    const size_t rows = row_count(actual);
    const size_t cols = col_count(actual);
    if (rows != row_count(expected) || cols != col_count(expected))
        throw std::invalid_argument("check_close dimension mismatch");

    double max_abs_error = 0.0;
    long double squared_error_sum = 0.0L;
    size_t max_i = 0;
    size_t max_j = 0;

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            const double error = std::abs(actual[i][j] - expected[i][j]);
            squared_error_sum += static_cast<long double>(error) * static_cast<long double>(error);
            if (error > max_abs_error) {
                max_abs_error = error;
                max_i = i;
                max_j = j;
            }
        }
    }

    const long double mse = squared_error_sum / (static_cast<long double>(rows) * static_cast<long double>(cols));
    std::cout << "Max abs error: " << max_abs_error << " at (" << max_i << ", " << max_j << ")" << std::endl;
    std::cout << "At max error: actual=" << actual[max_i][max_j]
              << ", expected=" << expected[max_i][max_j] << std::endl;
    std::cout << "MSE: " << std::scientific << std::setprecision(6) << static_cast<double>(mse) << std::defaultfloat
              << std::endl;
    if (max_abs_error > tolerance)
        throw std::runtime_error("Verification failed: max error exceeds tolerance");
}

}  // namespace ckks_matrix
