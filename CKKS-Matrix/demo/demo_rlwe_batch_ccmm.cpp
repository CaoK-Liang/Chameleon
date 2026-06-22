// 该 demo 按论文《Fast Batch Matrix Multiplication in Ciphertexts》的 Algorithm 4 测试 RLWE batch CCMM。
// 它使用 Table 2 的 S13b 风格参数，运行右操作数 C-MT、四个 R_k 上的 PPMM、两次结果 C-MT、重线性化和 rescale。
// 为了先复现算法流程和可验证性，输入矩阵放在 R_k 元素的常数项中，并输出耗时、精度 bit 和 key size 与论文 Table 2 对比。

#include "matrix.hpp"
#include "options.hpp"
#include "rlwe_batch_ccmm.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"
#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include "blas_ppmm.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <seal/seal.h>

using namespace ckks_matrix;

namespace {

struct PaperRow {
    std::size_t dim;
    std::size_t batch;
    double ccmm_seconds;
    double accuracy_bits;
    double key_mb;
};

const std::vector<PaperRow> &paper_rows() {
    static const std::vector<PaperRow> rows = {
        {16, 512, 0.270, 14.3, 10.5},
        {32, 256, 0.372, 14.9, 21.0},
        {64, 128, 0.912, 15.7, 41.9},
        {128, 64, 2.34, 16.1, 83.9},
        {256, 32, 6.05, 16.7, 168.0},
        {512, 16, 20.7, 17.1, 336.0},
    };
    return rows;
}

enum class BatchParamMode {
    PaperS13b,
    Legacy,
    Wide,
};

struct BatchParameterSet {
    std::string name;
    int scale_bits;
    std::vector<int> coeff_modulus_bits;
    std::string description;
};

BatchParameterSet parameter_set_for_mode(BatchParamMode mode) {
    switch (mode) {
    case BatchParamMode::PaperS13b:
        return {
            "paper-s13b",
            28,
            {36, 28, 28, 28, 40},
            "S13b: Q={36,28,28,28}, P={40}, log2(QP)=160, dnum=4, hwt=256",
        };
    case BatchParamMode::Legacy:
        return {
            "legacy",
            28,
            {40, 36, 28, 28, 28},
            "legacy layout: data Q={40,36,28,28}, P={28}; kept only for old-result comparison",
        };
    case BatchParamMode::Wide:
        return {
            "wide",
            40,
            {60, 50, 40, 40, 40},
            "wide verification layout: data Q={60,50,40,40}, P={40}, dnum=4",
        };
    }
    throw std::invalid_argument("unknown batch parameter mode");
}

std::string bits_to_string(const std::vector<int> &bits) {
    std::ostringstream oss;
    oss << "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            oss << ",";
        }
        oss << bits[i];
    }
    oss << "}";
    return oss.str();
}

std::vector<int> coeff_modulus_bit_counts(const seal::SEALContext::ContextData &data) {
    std::vector<int> bits;
    const auto &moduli = data.parms().coeff_modulus();
    bits.reserve(moduli.size());
    for (const auto &modulus : moduli) {
        bits.push_back(modulus.bit_count());
    }
    return bits;
}

void print_context_qp_layout(const seal::SEALContext &context) {
    const auto key_data = context.key_context_data();
    const auto data = context.first_context_data();
    if (!key_data || !data) {
        throw std::invalid_argument("missing SEAL context data");
    }
    const auto key_qp_bits = coeff_modulus_bit_counts(*key_data);
    const auto data_q_bits = coeff_modulus_bit_counts(*data);
    if (key_qp_bits.size() < data_q_bits.size()) {
        throw std::invalid_argument("invalid SEAL Q/P modulus chain");
    }
    const std::vector<int> special_p_bits(
        key_qp_bits.begin() + static_cast<std::ptrdiff_t>(data_q_bits.size()),
        key_qp_bits.end());
    std::cout << "seal_qp_layout,"
              << "data_q_bits=" << bits_to_string(data_q_bits) << ","
              << "special_p_bits=" << bits_to_string(special_p_bits) << ","
              << "key_qp_bits=" << bits_to_string(key_qp_bits) << ","
              << "dnum=" << data_q_bits.size() << "\n";
}

PaperRow paper_row_for_dim(std::size_t dim) {
    for (const auto &row : paper_rows()) {
        if (row.dim == dim) {
            return row;
        }
    }
    throw std::invalid_argument("dimension is not in paper Table 2");
}

HostMatrix random_matrix(std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    HostMatrix matrix(dim, std::vector<double>(dim, 0.0));
    for (auto &row : matrix) {
        for (double &value : row) {
            value = dist(rng);
        }
    }
    return matrix;
}

std::vector<HostMatrix> random_batch_matrices(
    std::size_t dim, std::size_t batch_count, std::uint64_t seed) {
    std::vector<HostMatrix> batch;
    batch.reserve(batch_count);
    for (std::size_t i = 0; i < batch_count; ++i) {
        batch.push_back(random_matrix(dim, seed + 0x9e3779b97f4a7c15ULL * (i + 1)));
    }
    return batch;
}

HostMatrix multiply_right(const HostMatrix &left, const HostMatrix &right) {
    const std::size_t dim = left.size();
    HostMatrix result(dim, std::vector<double>(dim, 0.0));
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t h = 0; h < dim; ++h) {
            const double lhs = left[i][h];
            for (std::size_t j = 0; j < dim; ++j) {
                result[i][j] += lhs * right[h][j];
            }
        }
    }
    return result;
}

std::vector<HostMatrix> multiply_batch_right(
    const std::vector<HostMatrix> &left,
    const std::vector<HostMatrix> &right) {
    if (left.size() != right.size()) {
        throw std::invalid_argument("batch reference multiply size mismatch");
    }
    std::vector<HostMatrix> result;
    result.reserve(left.size());
    for (std::size_t batch = 0; batch < left.size(); ++batch) {
        result.push_back(multiply_right(left[batch], right[batch]));
    }
    return result;
}

seal::SecretKey make_sparse_secret_key(const seal::SEALContext &context,
                                       std::size_t hamming_weight,
                                       std::uint64_t seed) {
    const auto key_data = context.key_context_data();
    if (!key_data) {
        throw std::invalid_argument("missing key context data");
    }
    const auto &parms = key_data->parms();
    const std::size_t n = parms.poly_modulus_degree();
    const auto &moduli = parms.coeff_modulus();
    if (hamming_weight > n) {
        throw std::invalid_argument("hamming weight exceeds ring degree");
    }

    std::vector<std::size_t> positions(n);
    std::iota(positions.begin(), positions.end(), std::size_t{0});
    std::mt19937_64 rng(seed);
    std::shuffle(positions.begin(), positions.end(), rng);

    seal::SecretKey secret_key;
    auto &sk = secret_key.data();
    sk.resize(n * moduli.size());
    sk.set_zero();
    for (std::size_t idx = 0; idx < hamming_weight; ++idx) {
        const std::size_t coeff = positions[idx];
        const bool positive = (idx % 2) == 0;
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const auto modulus = moduli[tower].value();
            sk[tower * n + coeff] = positive ? 1 : modulus - 1;
        }
    }
    transform_poly_to_ntt_inplace(context, context.key_parms_id(), sk.data());
    sk.parms_id() = context.key_parms_id();
    return secret_key;
}

struct Accuracy {
    double max_abs_error = 0.0;
    double relative_accuracy_bits = 0.0;
    double mse = 0.0;
    double max_expected = 0.0;
};

Accuracy compare_constant_rk_product(
    const HostMatrix &expected,
    const std::vector<std::vector<std::vector<double>>> &actual) {
    const std::size_t dim = expected.size();
    const std::size_t subring_degree = actual.front().front().size();
    Accuracy accuracy;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            accuracy.max_expected = std::max(accuracy.max_expected, std::abs(expected[i][j]));
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const double target = h == 0 ? expected[i][j] : 0.0;
                const double error = std::abs(actual[i][j][h] - target);
                accuracy.max_abs_error = std::max(accuracy.max_abs_error, error);
                squared_sum += static_cast<long double>(error) * error;
                ++count;
            }
        }
    }
    accuracy.mse = static_cast<double>(squared_sum / static_cast<long double>(count));
    const double relative = accuracy.max_expected > 0.0
                                ? accuracy.max_abs_error / accuracy.max_expected
                                : accuracy.max_abs_error;
    accuracy.relative_accuracy_bits = relative > 0.0 ? -std::log2(relative) : INFINITY;
    return accuracy;
}

Accuracy compare_batch_product(
    const std::vector<HostMatrix> &expected,
    const std::vector<HostMatrix> &actual) {
    if (expected.size() != actual.size()) {
        throw std::invalid_argument("batch product comparison size mismatch");
    }
    Accuracy accuracy;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t batch = 0; batch < expected.size(); ++batch) {
        const std::size_t rows = row_count(expected[batch]);
        const std::size_t cols = col_count(expected[batch]);
        if (rows != row_count(actual[batch]) || cols != col_count(actual[batch])) {
            throw std::invalid_argument("batch product comparison shape mismatch");
        }
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                accuracy.max_expected =
                    std::max(accuracy.max_expected, std::abs(expected[batch][row][col]));
                const double error = std::abs(actual[batch][row][col] - expected[batch][row][col]);
                accuracy.max_abs_error = std::max(accuracy.max_abs_error, error);
                squared_sum += static_cast<long double>(error) * error;
                ++count;
            }
        }
    }
    accuracy.mse = static_cast<double>(squared_sum / static_cast<long double>(count));
    const double relative = accuracy.max_expected > 0.0
                                ? accuracy.max_abs_error / accuracy.max_expected
                                : accuracy.max_abs_error;
    accuracy.relative_accuracy_bits = relative > 0.0 ? -std::log2(relative) : INFINITY;
    return accuracy;
}

void print_usage(const char *argv0) {
    std::cout << "Usage: " << argv0
              << " [--dim 16|32|64|128|256|512|all] [--repeat n] [--seed n]"
              << " [--paper-s13b|--legacy|--wide]\n";
}

int run_case(std::size_t dim, std::size_t repeat, std::uint64_t seed, BatchParamMode param_mode) {
    const PaperRow paper = paper_row_for_dim(dim);
    constexpr std::size_t ring_degree = 8192;
    const std::size_t subring_degree = ring_degree / dim;
    const std::size_t sinc_batch_count = subring_degree / 2;
    const auto params = parameter_set_for_mode(param_mode);
    const int scale_bits = params.scale_bits;
    const long double scale = std::ldexp(1.0L, scale_bits);

    Options options;
    options.poly_modulus_degree = ring_degree;
    options.scale_bits = scale_bits;
    options.coeff_modulus_bits = params.coeff_modulus_bits;

    std::cout << "===== RLWE batch CCMM Table 2 reproduction =====\n";
    std::cout << "dim=" << dim << ", paper_batch=" << paper.batch
              << ", sinc_complex_slots=" << sinc_batch_count
              << ", ring_degree=" << ring_degree << ", repeat=" << repeat << "\n";
    std::cout << "param_mode=" << params.name
              << ", coeff_modulus_bits=" << bits_to_string(params.coeff_modulus_bits)
              << ", logDelta=" << scale_bits << "\n";
    std::cout << "param_description=" << params.description << "\n";

    auto context = make_ckks_context(options);
    print_context_qp_layout(context);
#if defined(CKKS_MATRIX_USE_OPENBLAS)
    set_openblas_thread_count(1);
#endif
    seal::SecretKey secret_key = make_sparse_secret_key(context, 256, seed + 0x513B);
    seal::KeyGenerator keygen(context, secret_key);
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);

    const auto galois_elts = rlwe_batch_cmt_galois_elts(ring_degree, dim);
    std::cout << "Generating " << galois_elts.size() << " batch C-MT Galois keys...\n";
    seal::GaloisKeys galois_keys;
    keygen.create_galois_keys(galois_elts, galois_keys);
    std::cout << "Generating relinearization key...\n";
    seal::RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);

    const double galois_key_mb =
        static_cast<double>(galois_keys.save_size(seal::compr_mode_type::none)) / (1024.0 * 1024.0);
    const double relin_key_mb =
        static_cast<double>(relin_keys.save_size(seal::compr_mode_type::none)) / (1024.0 * 1024.0);

    const auto left = random_batch_matrices(dim, sinc_batch_count, seed + 1);
    const auto right = random_batch_matrices(dim, sinc_batch_count, seed + 2);
    const auto expected = multiply_batch_right(left, right);

    std::cout << "Encrypting full SinC matrix columns...\n";
    const auto left_ct =
        rlwe_encrypt_sinc_matrix_columns(context, public_key, left, dim, scale);
    const auto right_ct =
        rlwe_encrypt_sinc_matrix_columns(context, public_key, right, dim, scale);

    std::vector<seal::Ciphertext> output;
    RlweBatchCcmmStats stats;
    double total_ms = 0.0;
    for (std::size_t r = 0; r < repeat; ++r) {
        output = rlwe_batch_ccmm(context, galois_keys, relin_keys, left_ct, right_ct, dim, &stats);
        const double run_ms = stats.right_cmt_ms + stats.ppmm_ms + stats.first_result_cmt_ms +
                              stats.second_result_cmt_ms + stats.relin_ms + stats.combine_rescale_ms;
        total_ms += run_ms;
        std::cout << "run=" << (r + 1)
                  << ", latency_s=" << run_ms / 1000.0
                  << ", right_cmt_ms=" << stats.right_cmt_ms
                  << ", ppmm_ms=" << stats.ppmm_ms
                  << ", cmt1_ms=" << stats.first_result_cmt_ms
                  << ", cmt2_ms=" << stats.second_result_cmt_ms
                  << ", relin_ms=" << stats.relin_ms
                  << ", rescale_ms=" << stats.combine_rescale_ms << "\n";
    }

    std::cout << "Decrypting and checking SinC batch product...\n";
    const auto decoded = rlwe_decrypt_sinc_matrix_columns(
        context, secret_key, output, dim, sinc_batch_count);
    const Accuracy accuracy = compare_batch_product(expected, decoded);
    const double avg_s = (total_ms / static_cast<double>(repeat)) / 1000.0;
    const double total_key_mb = galois_key_mb + relin_key_mb;

    std::cout << std::setprecision(10);
    std::cout << "batch_ccmm_reproduction,"
              << "dim=" << dim << ","
              << "paper_batch=" << paper.batch << ","
              << "sinc_complex_slots=" << sinc_batch_count << ","
              << "avg_latency_s=" << avg_s << ","
              << "paper_latency_s=" << paper.ccmm_seconds << ","
              << "latency_ratio_vs_paper=" << (avg_s / paper.ccmm_seconds) << ","
              << "accuracy_bit=" << accuracy.relative_accuracy_bits << ","
              << "paper_accuracy_bit=" << paper.accuracy_bits << ","
              << "max_expected=" << accuracy.max_expected << ","
              << "max_abs_error=" << accuracy.max_abs_error << ","
              << "mse=" << accuracy.mse << ","
              << "key_size_mb=" << total_key_mb << ","
              << "paper_key_size_mb=" << paper.key_mb << ","
              << "galois_key_mb=" << galois_key_mb << ","
              << "relin_key_mb=" << relin_key_mb << "\n";
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string dim_arg = "16";
        std::size_t repeat = 1;
        std::uint64_t seed = 0xC0FFEE;
        BatchParamMode param_mode = BatchParamMode::PaperS13b;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "--dim" && i + 1 < argc) {
                dim_arg = argv[++i];
            }
            else if (arg == "--repeat" && i + 1 < argc) {
                repeat = static_cast<std::size_t>(std::stoull(argv[++i]));
            }
            else if (arg == "--seed" && i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            }
            else if (arg == "--paper-s13b") {
                param_mode = BatchParamMode::PaperS13b;
            }
            else if (arg == "--legacy") {
                param_mode = BatchParamMode::Legacy;
            }
            else if (arg == "--wide") {
                param_mode = BatchParamMode::Wide;
            }
            else {
                print_usage(argv[0]);
                return 1;
            }
        }
        if (repeat == 0) {
            throw std::invalid_argument("--repeat must be positive");
        }
        if (dim_arg == "all") {
            for (const auto &row : paper_rows()) {
                run_case(row.dim, repeat, seed + row.dim, param_mode);
            }
            return 0;
        }
        return run_case(static_cast<std::size_t>(std::stoull(dim_arg)), repeat, seed, param_mode);
    }
    catch (const std::exception &ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 1;
    }
}
