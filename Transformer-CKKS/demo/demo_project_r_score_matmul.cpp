#include "matrix.hpp"
#include "options.hpp"
#include "rlwe_batch_ccmm.hpp"
#include "seal_helpers.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifndef BENCH_NUM_HEADS
#error "BENCH_NUM_HEADS must be defined by CMake"
#endif
#ifndef BENCH_RING_DEGREE
#error "BENCH_RING_DEGREE must be defined by CMake"
#endif
#ifndef BENCH_SCALE_BITS
#error "BENCH_SCALE_BITS must be defined by CMake"
#endif
#ifndef BENCH_MODEL_NAME
#error "BENCH_MODEL_NAME must be defined by CMake"
#endif
#ifndef BENCH_OPERATOR_NAME
#define BENCH_OPERATOR_NAME "Attention_score_CT_CT"
#endif
#ifndef BENCH_LOGICAL_SHAPE
#define BENCH_LOGICAL_SHAPE "heads*128x64*64x128"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using ckks_matrix::HostMatrix;

constexpr std::size_t kSequenceLength = 128;
constexpr std::size_t kBlockDim = 64;
constexpr std::size_t kNumHeads = BENCH_NUM_HEADS;
constexpr std::size_t kRingDegree = BENCH_RING_DEGREE;
constexpr int kScaleBits = BENCH_SCALE_BITS;
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
constexpr const char *kBlasBackend = "AOCL-BLAS";
#else
constexpr const char *kBlasBackend = "OpenBLAS";
#endif

double elapsed_ms(const Clock::time_point &start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

HostMatrix deterministic_matrix(std::size_t dim, std::uint64_t seed) {
    HostMatrix matrix(dim, std::vector<double>(dim, 0.0));
    std::uint64_t state = seed;
    for (auto &row : matrix) {
        for (double &value : row) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const int centered = static_cast<int>((state >> 32) % 2001ULL) - 1000;
            value = 0.05 * static_cast<double>(centered) / 1000.0;
        }
    }
    return matrix;
}

HostMatrix transpose(const HostMatrix &matrix) {
    HostMatrix result(matrix.front().size(), std::vector<double>(matrix.size(), 0.0));
    for (std::size_t row = 0; row < matrix.size(); ++row) {
        for (std::size_t col = 0; col < matrix[row].size(); ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::uint64_t serialized_bytes(const std::vector<seal::Ciphertext> &ciphertexts) {
    std::uint64_t bytes = 0;
    for (const auto &ciphertext : ciphertexts) {
        std::ostringstream stream(std::ios::binary);
        bytes += ciphertext.save(stream, seal::compr_mode_type::none);
    }
    return bytes;
}

int parse_repeats(int argc, char **argv) {
    int repeats = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind("--repeat=", 0) == 0) {
            repeats = std::stoi(arg.substr(9));
        } else {
            throw std::invalid_argument("usage: demo [--repeat=N]");
        }
    }
    if (repeats <= 0) {
        throw std::invalid_argument("--repeat must be positive");
    }
    return repeats;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const int repeats = parse_repeats(argc, argv);
#if defined(_OPENMP)
        const int threads = std::max(1, std::min(64, omp_get_max_threads()));
        omp_set_num_threads(threads);
#else
        const int threads = 1;
#endif

#if defined(BENCH_FORCE_MODULUS_60_40_60)
        const std::vector<int> modulus_bits{60, 40, 60};
#else
        const std::vector<int> modulus_bits =
            kRingDegree == 4096 ? std::vector<int>{38, 32, 38}
                                : std::vector<int>{60, 40, 60};
#endif
        ckks_matrix::Options options;
        options.poly_modulus_degree = kRingDegree;
        options.scale_bits = kScaleBits;
        options.coeff_modulus_bits = modulus_bits;

        const auto setup_start = Clock::now();
        seal::SEALContext context = ckks_matrix::make_ckks_context(options);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        seal::GaloisKeys galois_keys;
        seal::RelinKeys relin_keys;
        keygen.create_galois_keys(
            ckks_matrix::rlwe_batch_cmt_galois_elts(kRingDegree, kBlockDim),
            galois_keys);
        keygen.create_relin_keys(relin_keys);

        const std::size_t token_blocks = kSequenceLength / kBlockDim;
        const std::size_t packed_score_blocks =
            kNumHeads * ((token_blocks + 1) / 2) * token_blocks;
        std::vector<HostMatrix> left_batch;
        std::vector<HostMatrix> right_transposed_batch;
        left_batch.reserve(packed_score_blocks);
        right_transposed_batch.reserve(packed_score_blocks);
        for (std::size_t block = 0; block < packed_score_blocks; ++block) {
            left_batch.push_back(deterministic_matrix(
                kBlockDim, 0x50524f4a53434f31ULL + block));
            right_transposed_batch.push_back(transpose(deterministic_matrix(
                kBlockDim, 0x50524f4a53434f32ULL + block)));
        }
        const long double scale = std::ldexp(1.0L, kScaleBits);
        const auto left_columns = ckks_matrix::rlwe_encrypt_sinc_matrix_columns(
            context, public_key, left_batch, kBlockDim, scale);
        const auto right_columns = ckks_matrix::rlwe_encrypt_sinc_matrix_columns(
            context, public_key, right_transposed_batch, kBlockDim, scale);
        const double setup_ms = elapsed_ms(setup_start);

        double total_ms_sum = 0.0;
        ckks_matrix::RlweBatchCcmmStats sum;
        std::vector<seal::Ciphertext> output_columns;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            ckks_matrix::RlweBatchCcmmStats stats;
            const auto operator_start = Clock::now();
            output_columns = ckks_matrix::rlwe_batch_ccmm_right_transposed(
                context, galois_keys, relin_keys, left_columns, right_columns,
                kBlockDim, &stats);
            const double operator_ms = elapsed_ms(operator_start);
            total_ms_sum += operator_ms;
            sum.right_cmt_ms += stats.right_cmt_ms;
            sum.ppmm_ms += stats.ppmm_ms;
            sum.first_result_cmt_ms += stats.first_result_cmt_ms;
            sum.second_result_cmt_ms += stats.second_result_cmt_ms;
            sum.relin_ms += stats.relin_ms;
            sum.combine_rescale_ms += stats.combine_rescale_ms;
            std::cout << "repeat=" << (repeat + 1)
                      << ",operator_ms=" << std::fixed << std::setprecision(3)
                      << operator_ms << '\n';
        }

        const double divisor = static_cast<double>(repeats);
        const auto input_context_data =
            context.get_context_data(left_columns.front().parms_id());
        const auto output_context_data =
            context.get_context_data(output_columns.front().parms_id());
        std::cout << "implementation=Project-R/CKKS-Matrix\n"
                  << "operator=" << BENCH_OPERATOR_NAME << '\n'
                  << "model=" << BENCH_MODEL_NAME << '\n'
                  << "logical_shape=" << BENCH_LOGICAL_SHAPE << '\n'
                  << "heads=" << kNumHeads << '\n'
                  << "packed_64x64_products=" << packed_score_blocks << '\n'
                  << "poly_modulus_degree=" << kRingDegree << '\n'
                  << "coeff_modulus_bits={" << modulus_bits[0] << ','
                  << modulus_bits[1] << ',' << modulus_bits[2] << "}\n"
                  << "scale_bits=" << kScaleBits << '\n'
                  << "blas_backend=" << kBlasBackend << '\n'
                  << "threads=" << threads << '\n'
                  << "setup_keygen_encode_encrypt_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n'
                  << "avg_right_cmt_ms=" << sum.right_cmt_ms / divisor << '\n'
                  << "avg_ppmm_ms=" << sum.ppmm_ms / divisor << '\n'
                  << "avg_first_result_cmt_ms=" << sum.first_result_cmt_ms / divisor << '\n'
                  << "avg_second_result_cmt_ms=" << sum.second_result_cmt_ms / divisor << '\n'
                  << "avg_relinearize_ms=" << sum.relin_ms / divisor << '\n'
                  << "avg_combine_rescale_ms=" << sum.combine_rescale_ms / divisor << '\n'
                  << "avg_operator_ms=" << total_ms_sum / divisor << '\n'
                  << "input_ciphertexts=" << (left_columns.size() + right_columns.size()) << '\n'
                  << "output_ciphertexts=" << output_columns.size() << '\n'
                  << "input_scale_bits="
                  << std::log2(left_columns.front().scale()) << '\n'
                  << "input_active_modulus_bits="
                  << input_context_data->total_coeff_modulus_bit_count() << '\n'
                  << "output_scale_bits="
                  << std::log2(output_columns.front().scale()) << '\n'
                  << "output_active_modulus_bits="
                  << output_context_data->total_coeff_modulus_bit_count() << '\n'
                  << "input_ciphertext_bytes="
                  << (serialized_bytes(left_columns) + serialized_bytes(right_columns)) << '\n'
                  << "output_ciphertext_bytes=" << serialized_bytes(output_columns) << '\n'
                  << "output_domain=CKKS_SinC_RLWE\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
