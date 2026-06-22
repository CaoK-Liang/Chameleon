// 该 demo 测试 demo4 参数下的 MLWE CT-PT 矩阵乘法。
// 它直接在 MLWE 下加密 128x128 密文矩阵，通过 C-MT 转置、W^T 的 PT-CT、再 C-MT 转回实现密文右乘明文。
// 输出 PT-CT 内部 UA/UB 计时、第一次转置时间和计算后转置回来的时间。

#include "algorithm2.hpp"
#include "demo_common.hpp"
#include "matrix.hpp"
#include "mlwe_transpose.hpp"
#include "options.hpp"
#include "rlwe_transpose.hpp"
#include "seal_helpers.hpp"
#include "timing.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_millis(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

ckks_matrix::HostMatrix transpose_plain(const ckks_matrix::HostMatrix& matrix) {
    const size_t rows = ckks_matrix::row_count(matrix);
    const size_t cols = ckks_matrix::col_count(matrix);
    ckks_matrix::HostMatrix result(cols, std::vector<double>(rows, 0.0));
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col)
            result[col][row] = matrix[row][col];
    }
    return result;
}

ckks_matrix::HostMatrix multiply_right_plain(const ckks_matrix::HostMatrix& left,
                                             const ckks_matrix::HostMatrix& right) {
    const size_t rows = ckks_matrix::row_count(left);
    const size_t shared = ckks_matrix::col_count(left);
    if (ckks_matrix::row_count(right) != shared)
        throw std::invalid_argument("right plaintext matrix shape mismatch");
    const size_t cols = ckks_matrix::col_count(right);

    ckks_matrix::HostMatrix result(rows, std::vector<double>(cols, 0.0));
    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < shared; ++k) {
            const double value = left[row][k];
            for (size_t col = 0; col < cols; ++col)
                result[row][col] += value * right[k][col];
        }
    }
    return result;
}

double total_transpose_millis(const ckks_matrix::MlweTransposeStats& stats) {
    const auto& rlwe = stats.rlwe;
    return stats.to_rlwe_millis + rlwe.pre_millis + rlwe.tweak1_millis +
           rlwe.automorphism_millis + rlwe.tweak2_millis + rlwe.finalize_millis +
           stats.to_mlwe_millis;
}

ckks_matrix::Options make_demo_options(const ckks_matrix::DemoParameters& parameters, size_t dim) {
    ckks_matrix::Options options;
    options.dim = dim;
    options.poly_modulus_degree = parameters.poly_modulus_degree;
    options.scale_bits = static_cast<uint32_t>(parameters.input_scale_bits);
    options.coeff_modulus_bits = parameters.coeff_modulus_bits;
    options.tolerance = parameters.tolerance;
    return options;
}

void print_bits(const std::vector<int>& bits) {
    std::cout << "{";
    for (size_t i = 0; i < bits.size(); ++i) {
        if (i != 0)
            std::cout << ",";
        std::cout << bits[i];
    }
    std::cout << "}";
}

void print_context_moduli(const seal::SEALContext& context) {
    const auto data = context.first_context_data();
    if (!data)
        throw std::invalid_argument("missing first context data");
    std::cout << "First data level coeff_modulus bits={";
    const auto& moduli = data->parms().coeff_modulus();
    for (size_t i = 0; i < moduli.size(); ++i) {
        if (i != 0)
            std::cout << ",";
        std::cout << moduli[i].bit_count();
    }
    std::cout << "}" << std::endl;
}

}  // namespace

int main() {
    try {
#if defined(_OPENMP)
        std::cout << "OpenMP max threads=" << omp_get_max_threads();
#else
        std::cout << "OpenMP unavailable";
#endif
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        const char* threads = std::getenv("OPENBLAS_NUM_THREADS");
        if (threads != nullptr && threads[0] != '\0') {
            const int requested = std::atoi(threads);
            if (requested > 0)
                openblas_set_num_threads(requested);
        }
        std::cout << ", OpenBLAS threads=" << openblas_get_num_threads();
#endif
        std::cout << std::endl;

        const ckks_matrix::DemoParameters parameters{
            16384,
            38,
            {60, 40, 60, 40, 60, 60},
            0.1,
        };
        constexpr size_t dim = 128;
        const size_t rows_per_ciphertext = parameters.poly_modulus_degree / dim;
        const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);

        std::cout << "===== demo_4-CT-PT: MLWE CT-PT via C-MT + PT-CT =====" << std::endl;
        std::cout << "poly_modulus_degree(N)=" << parameters.poly_modulus_degree
                  << ", dim=" << dim
                  << ", rows_per_ciphertext=" << rows_per_ciphertext
                  << ", input_scale=2^" << parameters.input_scale_bits
                  << ", SEAL coeff_modulus_bits=";
        print_bits(parameters.coeff_modulus_bits);
        std::cout << std::endl;

        auto context = ckks_matrix::make_ckks_context(make_demo_options(parameters, dim));
        print_context_moduli(context);
        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();

        std::cout << "Generating " << (dim - 1) << " C-MT Galois keys..." << std::endl;
        seal::GaloisKeys galois_keys;
        keygen.create_galois_keys(ckks_matrix::rlwe_transpose_galois_elts(dim), galois_keys);

        ckks_matrix::HostMatrix cipher_plain = ckks_matrix::make_cipher_matrix(dim, dim);
        ckks_matrix::HostMatrix right_plain = ckks_matrix::make_plain_matrix(dim, dim);
        ckks_matrix::HostMatrix expected = multiply_right_plain(cipher_plain, right_plain);
        ckks_matrix::HostMatrix right_plain_transposed = transpose_plain(right_plain);

        ckks_matrix::MlweMatrixCiphertext encrypted =
            ckks_matrix::encrypt_matrix_mlwe(context, secret_key, cipher_plain,
                                             rows_per_ciphertext, input_scale, true);

        ckks_matrix::MlweTransposeStats transpose_stats;
        const auto transpose_start = Clock::now();
        ckks_matrix::MlweMatrixCiphertext transposed =
            ckks_matrix::mlwe_fast_transpose_square(context, galois_keys, encrypted,
                                                    rows_per_ciphertext, &transpose_stats);
        const auto transpose_end = Clock::now();
        const double first_transpose_ms = elapsed_millis(transpose_start, transpose_end);
        std::cout << "CT-PT first C-MT transpose time: " << first_transpose_ms
                  << " ms (measured), " << total_transpose_millis(transpose_stats)
                  << " ms (staged)" << std::endl;

        const std::vector<ckks_matrix::HostMatrix> pt_matrices = {right_plain_transposed};
        const std::vector<ckks_matrix::MatmulShape> shapes = {
            {dim, dim, dim},
        };
        ckks_matrix::MlweMatrixCiphertext product_transposed =
            ckks_matrix::multiply_plain_matrix_mlwe_chain(
                context, transposed, pt_matrices, shapes, rows_per_ciphertext, true);

        ckks_matrix::MlweTransposeStats transpose_back_stats;
        const auto transpose_back_start = Clock::now();
        ckks_matrix::MlweMatrixCiphertext product =
            ckks_matrix::mlwe_fast_transpose_square(context, galois_keys, product_transposed,
                                                    rows_per_ciphertext, &transpose_back_stats);
        const auto transpose_back_end = Clock::now();
        const double second_transpose_ms = elapsed_millis(transpose_back_start, transpose_back_end);
        std::cout << "CT-PT transpose-back C-MT time: " << second_transpose_ms
                  << " ms (measured), " << total_transpose_millis(transpose_back_stats)
                  << " ms (staged)" << std::endl;

        const ckks_matrix::HostMatrix actual =
            ckks_matrix::decrypt_matrix_mlwe(context, secret_key, product, rows_per_ciphertext);
        ckks_matrix::check_close(actual, expected, parameters.tolerance);

        std::cout << "demo_4-CT-PT passed." << std::endl;
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
