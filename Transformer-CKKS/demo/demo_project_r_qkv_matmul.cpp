#include "algorithm2.hpp"
#include "blas_ppmm.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifndef BENCH_OUTPUT_SIZE
#error "BENCH_OUTPUT_SIZE must be defined by CMake"
#endif

#ifndef BENCH_SHARED_SIZE
#error "BENCH_SHARED_SIZE must be defined by CMake"
#endif

#ifndef BENCH_MODEL_NAME
#error "BENCH_MODEL_NAME must be defined by CMake"
#endif

#ifndef BENCH_OPERATOR_NAME
#error "BENCH_OPERATOR_NAME must be defined by CMake"
#endif

namespace {

using Clock = std::chrono::steady_clock;
using ckks_matrix::HostMatrix;

constexpr std::size_t kSequenceLength = 128;
constexpr std::size_t kRingDegree = 4096;
constexpr int kScaleBits = 32;
constexpr std::size_t kOutputSize = BENCH_OUTPUT_SIZE;
constexpr std::size_t kSharedSize = BENCH_SHARED_SIZE;
constexpr std::size_t kRowsPerCiphertext = kRingDegree / kSequenceLength;
#if defined(CKKS_MATRIX_USE_AOCL_BLAS)
constexpr const char *kBlasBackend = "AOCL-BLAS";
#else
constexpr const char *kBlasBackend = "OpenBLAS";
#endif

double elapsed_ms(const Clock::time_point &start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

HostMatrix deterministic_matrix(std::size_t rows, std::size_t cols,
                                std::uint64_t seed, double magnitude) {
    HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    std::uint64_t state = seed;
    for (auto &row : matrix) {
        for (double &value : row) {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= z >> 31;
            const int centered = static_cast<int>(z % 2001ULL) - 1000;
            value = magnitude * static_cast<double>(centered) / 1000.0;
        }
    }
    return matrix;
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

        ckks_matrix::Options options;
        options.poly_modulus_degree = kRingDegree;
        options.scale_bits = kScaleBits;
        options.coeff_modulus_bits = {38, 32, 38};

        const auto setup_start = Clock::now();
        seal::SEALContext context = ckks_matrix::make_ckks_context(options);
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        const auto switching_keys = ckks_matrix::create_mod_pack_switching_keys(
            context, secret_key, kRowsPerCiphertext);

        const long double scale = std::ldexp(1.0L, kScaleBits);
        const HostMatrix input = deterministic_matrix(
            kSharedSize, kSequenceLength, 0x50524f4a51564b31ULL, 0.25);
        const HostMatrix weights = deterministic_matrix(
            kOutputSize, kSharedSize, 0x50524f4a51564b32ULL, 0.02);
        const std::vector<seal::Ciphertext> input_ciphertexts =
            ckks_matrix::encrypt_matrix_strips(
                context, public_key, input, kRowsPerCiphertext, scale);
        const std::vector<int64_t> encoded_weights =
            ckks_matrix::encode_plain_matrix_for_blas(
                weights,
                ckks_matrix::last_ciphertext_modulus(
                    context, input_ciphertexts.front()));
        const double setup_ms = elapsed_ms(setup_start);

        const ckks_matrix::MatmulShape shape{
            kOutputSize, kSharedSize, kSequenceLength};
        ckks_matrix::validate_panel_matmul_shape(shape, kRingDegree);

        double total_ms_sum = 0.0;
        ckks_matrix::PtCtTimingStats sum;
        std::vector<seal::Ciphertext> output_ciphertexts;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            ckks_matrix::PtCtTimingStats stats;
            const auto operator_start = Clock::now();
            const auto input_mlwe = ckks_matrix::decompose_rlwe_to_mlwe_timed(
                context, input_ciphertexts, shape, kRowsPerCiphertext, &stats);
            const auto output_mlwe =
                ckks_matrix::multiply_encoded_plain_mlwe_matrix_timed(
                    context, input_mlwe, encoded_weights, shape,
                    kRowsPerCiphertext, true, &stats);
            output_ciphertexts = ckks_matrix::pack_mlwe_to_rlwe_timed(
                context, output_mlwe, switching_keys, kRowsPerCiphertext, true, &stats);
            const double operator_ms = elapsed_ms(operator_start);
            total_ms_sum += operator_ms;
            sum.rlwe_to_mlwe_micros += stats.rlwe_to_mlwe_micros;
            sum.ub_micros += stats.ub_micros;
            sum.ua_micros += stats.ua_micros;
            sum.mlwe_rescale_micros += stats.mlwe_rescale_micros;
            sum.mlwe_to_rlwe_micros += stats.mlwe_to_rlwe_micros;
            std::cout << "repeat=" << (repeat + 1)
                      << ",operator_ms=" << std::fixed << std::setprecision(3)
                      << operator_ms << '\n';
        }

        const double divisor = static_cast<double>(repeats);
        const auto input_context_data =
            context.get_context_data(input_ciphertexts.front().parms_id());
        const auto output_context_data =
            context.get_context_data(output_ciphertexts.front().parms_id());
        std::cout << "implementation=Project-R/CKKS-Matrix\n"
                  << "operator=" << BENCH_OPERATOR_NAME << '\n'
                  << "model=" << BENCH_MODEL_NAME << '\n'
                  << "shape=(" << kOutputSize << "x" << kSharedSize
                  << ")*(" << kSharedSize << "x" << kSequenceLength << ")\n"
                  << "poly_modulus_degree=" << kRingDegree << '\n'
                  << "coeff_modulus_bits={38,32,38}\n"
                  << "scale_bits=" << kScaleBits << '\n'
                  << "blas_backend=" << kBlasBackend << '\n'
                  << "threads=" << threads << '\n'
                  << "plaintext_matrix_encoding=excluded_from_operator_time\n"
                  << "setup_keygen_encode_encrypt_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n'
                  << "avg_rlwe_to_mlwe_ms=" << sum.rlwe_to_mlwe_micros / divisor / 1000.0 << '\n'
                  << "avg_plain_times_b_ms=" << sum.ub_micros / divisor / 1000.0 << '\n'
                  << "avg_plain_times_a_ms=" << sum.ua_micros / divisor / 1000.0 << '\n'
                  << "avg_mlwe_rescale_ms=" << sum.mlwe_rescale_micros / divisor / 1000.0 << '\n'
                  << "avg_mlwe_to_rlwe_ms=" << sum.mlwe_to_rlwe_micros / divisor / 1000.0 << '\n'
                  << "avg_operator_ms=" << total_ms_sum / divisor << '\n'
                  << "input_ciphertexts=" << input_ciphertexts.size() << '\n'
                  << "output_ciphertexts=" << output_ciphertexts.size() << '\n'
                  << "input_scale_bits="
                  << std::log2(input_ciphertexts.front().scale()) << '\n'
                  << "input_active_modulus_bits="
                  << input_context_data->total_coeff_modulus_bit_count() << '\n'
                  << "output_scale_bits="
                  << std::log2(output_ciphertexts.front().scale()) << '\n'
                  << "output_active_modulus_bits="
                  << output_context_data->total_coeff_modulus_bit_count() << '\n'
                  << "input_ciphertext_bytes=" << serialized_bytes(input_ciphertexts) << '\n'
                  << "output_ciphertext_bytes=" << serialized_bytes(output_ciphertexts) << '\n'
                  << "output_domain=CKKS_coefficient_RLWE\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
