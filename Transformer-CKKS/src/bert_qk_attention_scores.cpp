#include "rlwe_batch_ccmm.hpp"

#include "blas_ppmm.hpp"
#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <utility>
#include <vector>

#ifndef TRANSFORMER_CKKS_QKV_MAIN_ALIAS
#define TRANSFORMER_CKKS_QKV_MAIN_ALIAS transformer_ckks_qkv_projection_main_unused
#endif
#define main TRANSFORMER_CKKS_QKV_MAIN_ALIAS
#include "bert_qkv_attention.cpp"
#undef main

#ifndef TRANSFORMER_CKKS_ENTRYPOINT
#define TRANSFORMER_CKKS_ENTRYPOINT main
#endif

namespace {

constexpr std::size_t kNumHeadsForQk = 16;
constexpr std::size_t kHeadDimForQk = 64;
constexpr std::size_t kBlockDimForQk = 64;
constexpr std::size_t kIntermediateSize = 4096;
constexpr std::size_t kQkBlockProducts = kNumHeadsForQk * 4;
constexpr std::size_t kQkComplexBlockProducts = kNumHeadsForQk * 2;
constexpr double kAttentionScoreScale = 0.125;  // 1 / sqrt(64)
constexpr int kSoftmaxFixedEll = 40;
constexpr int kSoftmaxScaleBits = 16;
constexpr int kSoftmaxExpEll = kSoftmaxScaleBits + 2;
constexpr int kSoftmaxReciprocalEll = 24;
constexpr int kSoftmaxExpIters = 4;
constexpr double kSoftmaxTExp = -14.0;
constexpr int kSoftmaxApproxLessEll = 32;
constexpr int kSoftmaxApproxLessScaleBits = 12;
constexpr int kSoftmaxApproxLessDropBits =
    kSoftmaxScaleBits - kSoftmaxApproxLessScaleBits;
static_assert(kSoftmaxApproxLessDropBits >= 0, "invalid approximate less-than scale");
constexpr int kSoftmaxSincBridgeEll = 24;
static_assert(kSoftmaxSincBridgeEll > kSoftmaxScaleBits + 2,
              "softmax raw-share to SinC bridge ring is too small");
constexpr int kLayerNormRlweBridgeEll = 38;
static_assert(kLayerNormRlweBridgeEll > kSoftmaxScaleBits + 8,
              "LayerNorm raw-share to RLWE bridge ring is too small");
constexpr int kGeluRlweBridgeEll = 38;
static_assert(kGeluRlweBridgeEll > kSoftmaxScaleBits + 8,
              "GeLU raw-share to RLWE bridge ring is too small");
constexpr double kLayerNormEpsilon = 1e-12;
constexpr std::size_t kDefaultSoftmaxRows = 1;
constexpr std::size_t kSoftmaxHePolyModulusDegree = 8192;
constexpr int kSoftmaxHePlainPrimeBits = 45;
constexpr int kDefaultSoftmaxPartyThreads = 1;
constexpr int kMaxSoftmaxPartyThreads = 64;
constexpr const char* kOpenBumbleBeeRoot = "/home/lck/Project-R/OpenBumbleBee";
constexpr const char* kOpenBumbleBeeRawShareSoftmax =
    "/home/lck/Project-R/OpenBumbleBee/bazel-bin/examples/python/microbench/"
    "softmax_from_raw_shares";
constexpr const char* kOpenBumbleBeeRawShareLayerNorm =
    "/home/lck/Project-R/OpenBumbleBee/bazel-bin/examples/python/microbench/"
    "layernorm_from_raw_shares";
constexpr const char* kOpenBumbleBeeRawShareGelu =
    "/home/lck/Project-R/OpenBumbleBee/bazel-bin/examples/python/microbench/"
    "gelu_from_raw_shares";
constexpr const char* kOpenBumbleBeeRawShareToCkksFixed =
    "/home/lck/Project-R/OpenBumbleBee/bazel-bin/examples/python/microbench/"
    "raw_share_to_ckks_fixed";
int g_softmax_party_threads = kDefaultSoftmaxPartyThreads;
bool g_softmax_wide_exp_ring = false;
bool g_softmax_approx_product_trunc = false;
bool g_emit_offline_online_breakdown = false;
constexpr bool kLayerNormAffineWeightsSecret = true;

struct ScoreErrorStats {
    double max_abs_error = 0.0;
    double mse = 0.0;
    std::size_t worst_head = 0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

struct SoftmaxEvaluationLayout {
    std::size_t rows = 0;
    std::size_t cols = kSequenceLength;
    bool causal_mask = false;
    std::vector<int> row_offsets;
    std::vector<int> row_lengths;
    std::size_t active_values = 0;
};

double elapsed_ms_between(const std::chrono::steady_clock::time_point& start,
                          const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string shell_quote(const std::string& value);
void write_u64_binary_file(const std::filesystem::path& path,
                           const std::vector<std::uint64_t>& data);
std::vector<std::uint64_t> read_u64_binary_file(
    const std::filesystem::path& path,
    std::size_t expected_values);
std::string read_text_file(const std::filesystem::path& path);

std::string modulus_bits_to_string(const std::vector<int>& bits) {
    std::string text = "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            text += ",";
        }
        text += std::to_string(bits[i]);
    }
    text += "}";
    return text;
}

std::string modulus_bits_to_string(const std::vector<uint32_t>& bits) {
    std::string text = "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            text += ",";
        }
        text += std::to_string(bits[i]);
    }
    text += "}";
    return text;
}

void print_ckks_params_summary(const std::vector<int>& coeff_modulus_bits,
                               int scale_bits,
                               std::size_t rows_per_ciphertext) {
    std::cout << "ckks_params: scheme=CKKS"
              << ", poly_modulus_degree=" << kPolyModulusDegree
              << ", coeff_modulus_bits_config="
              << modulus_bits_to_string(coeff_modulus_bits)
              << ", scale=2^" << scale_bits
              << ", coefficient_packing_rows_per_ciphertext="
              << rows_per_ciphertext
              << ", sequence_length=" << kSequenceLength
              << ", hidden_size=" << kHiddenSize
              << ", intermediate_size=" << kIntermediateSize << "\n";
}

void print_ckks_chain_stage(const seal::SEALContext& context,
                            const std::string& stage,
                            const seal::Ciphertext& ciphertext) {
    const auto bits = ckks_matrix::ciphertext_modulus_bits(context, ciphertext);
    std::cout << "ckks_chain_stage " << stage
              << ": size=" << ciphertext.size()
              << ", towers=" << ciphertext.coeff_modulus_size()
              << ", modulus_bits=" << modulus_bits_to_string(bits)
              << ", bitSizeSum(Q)=" << ckks_matrix::sum_bits(bits)
              << ", log2(Q)=" << std::fixed << std::setprecision(2)
              << ckks_matrix::ciphertext_modulus_log2(context, ciphertext)
              << ", log2(scale)=" << std::log2(ciphertext.scale())
              << std::defaultfloat << "\n";
}

HostMatrix q_head_from_transposed(const HostMatrix& q_transposed, std::size_t head) {
    HostMatrix q(kSequenceLength, std::vector<double>(kHeadDimForQk, 0.0));
    const std::size_t head_base = head * kHeadDimForQk;
    for (std::size_t feature = 0; feature < kHeadDimForQk; ++feature) {
        for (std::size_t token = 0; token < kSequenceLength; ++token) {
            q[token][feature] = q_transposed[head_base + feature][token];
        }
    }
    return q;
}

HostMatrix k_head_transposed_from_transposed(const HostMatrix& k_transposed, std::size_t head) {
    HostMatrix kt(kHeadDimForQk, std::vector<double>(kSequenceLength, 0.0));
    const std::size_t head_base = head * kHeadDimForQk;
    for (std::size_t feature = 0; feature < kHeadDimForQk; ++feature) {
        for (std::size_t token = 0; token < kSequenceLength; ++token) {
            kt[feature][token] = k_transposed[head_base + feature][token];
        }
    }
    return kt;
}

HostMatrix kq_transposed_score_for_head(const HostMatrix& q_transposed,
                                          const HostMatrix& k_transposed,
                                          std::size_t head) {
    HostMatrix score(kSequenceLength, std::vector<double>(kSequenceLength, 0.0));
    const std::size_t head_base = head * kHeadDimForQk;
    for (std::size_t key = 0; key < kSequenceLength; ++key) {
        for (std::size_t feature = 0; feature < kHeadDimForQk; ++feature) {
            const double k = k_transposed[head_base + feature][key];
            if (k == 0.0) {
                continue;
            }
            for (std::size_t query = 0; query < kSequenceLength; ++query) {
                score[key][query] += k * q_transposed[head_base + feature][query];
            }
        }
    }
    return score;
}

std::vector<HostMatrix> kq_scores_from_transposed(const HostMatrix& q_transposed,
                                                  const HostMatrix& k_transposed) {
    std::vector<HostMatrix> scores;
    scores.reserve(kNumHeadsForQk);
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        scores.push_back(kq_transposed_score_for_head(q_transposed, k_transposed, head));
    }
    return scores;
}

struct KqBlockTilingIndex {
    std::size_t head = 0;
    std::size_t row_block = 0;
    std::size_t col_block = 0;
};

std::vector<KqBlockTilingIndex> make_kq_block_tiling_indices() {
    std::vector<KqBlockTilingIndex> indices;
    indices.reserve(kQkBlockProducts);
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        for (std::size_t row_block = 0; row_block < 2; ++row_block) {
            for (std::size_t col_block = 0; col_block < 2; ++col_block) {
                indices.push_back({head, row_block, col_block});
            }
        }
    }
    return indices;
}

void make_kq_block_batches(const HostMatrix& q_transposed,
                           const HostMatrix& k_transposed,
                           const std::vector<KqBlockTilingIndex>& tiling_indices,
                           std::vector<HostMatrix>& left_blocks,
                           std::vector<HostMatrix>& right_blocks) {
    left_blocks.clear();
    right_blocks.clear();
    left_blocks.reserve(tiling_indices.size());
    right_blocks.reserve(tiling_indices.size());

    for (const auto& index : tiling_indices) {
        const HostMatrix k = q_head_from_transposed(k_transposed, index.head);
        const HostMatrix qt = k_head_transposed_from_transposed(q_transposed, index.head);
        HostMatrix left(kBlockDimForQk, std::vector<double>(kBlockDimForQk, 0.0));
        HostMatrix right(kBlockDimForQk, std::vector<double>(kBlockDimForQk, 0.0));
        for (std::size_t i = 0; i < kBlockDimForQk; ++i) {
            for (std::size_t h = 0; h < kBlockDimForQk; ++h) {
                left[i][h] = k[index.row_block * kBlockDimForQk + i][h];
            }
        }
        for (std::size_t h = 0; h < kBlockDimForQk; ++h) {
            for (std::size_t j = 0; j < kBlockDimForQk; ++j) {
                right[h][j] = qt[h][index.col_block * kBlockDimForQk + j];
            }
        }
        left_blocks.push_back(std::move(left));
        right_blocks.push_back(std::move(right));
    }
}

void make_kq_block_batches(const HostMatrix& q_transposed,
                           const HostMatrix& k_transposed,
                           std::vector<HostMatrix>& left_blocks,
                           std::vector<HostMatrix>& right_blocks) {
    make_kq_block_batches(q_transposed, k_transposed, make_kq_block_tiling_indices(),
                          left_blocks, right_blocks);
}

std::vector<HostMatrix> reassemble_qk_scores(const std::vector<HostMatrix>& blocks) {
    if (blocks.size() != kQkBlockProducts) {
        throw std::invalid_argument("QK block count mismatch");
    }
    std::vector<HostMatrix> scores(
        kNumHeadsForQk, HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        for (std::size_t block = 0; block < 4; ++block) {
            const std::size_t row_block = block / 2;
            const std::size_t col_block = block % 2;
            const HostMatrix& src = blocks[head * 4 + block];
            for (std::size_t i = 0; i < kBlockDimForQk; ++i) {
                for (std::size_t j = 0; j < kBlockDimForQk; ++j) {
                    scores[head][row_block * kBlockDimForQk + i][col_block * kBlockDimForQk + j] = src[i][j];
                }
            }
        }
    }
    return scores;
}

ComplexMatrix combine_real_imag_blocks(const HostMatrix& real_block,
                                       const HostMatrix& imag_block) {
    if (ckks_matrix::row_count(real_block) != kBlockDimForQk ||
        ckks_matrix::col_count(real_block) != kBlockDimForQk ||
        ckks_matrix::row_count(imag_block) != kBlockDimForQk ||
        ckks_matrix::col_count(imag_block) != kBlockDimForQk) {
        throw std::invalid_argument("complex QK block shape mismatch");
    }
    ComplexMatrix result(
        kBlockDimForQk,
        std::vector<std::complex<double>>(kBlockDimForQk, {0.0, 0.0}));
    for (std::size_t row = 0; row < kBlockDimForQk; ++row) {
        for (std::size_t col = 0; col < kBlockDimForQk; ++col) {
            result[row][col] = {real_block[row][col], imag_block[row][col]};
        }
    }
    return result;
}

ComplexMatrix real_block_to_complex(const HostMatrix& real_block) {
    if (ckks_matrix::row_count(real_block) != kBlockDimForQk ||
        ckks_matrix::col_count(real_block) != kBlockDimForQk) {
        throw std::invalid_argument("complex QK real block shape mismatch");
    }
    ComplexMatrix result(
        kBlockDimForQk,
        std::vector<std::complex<double>>(kBlockDimForQk, {0.0, 0.0}));
    for (std::size_t row = 0; row < kBlockDimForQk; ++row) {
        for (std::size_t col = 0; col < kBlockDimForQk; ++col) {
            result[row][col] = {real_block[row][col], 0.0};
        }
    }
    return result;
}

ComplexMatrix transpose_complex_matrix(const ComplexMatrix& matrix) {
    const std::size_t rows = complex_row_count(matrix);
    const std::size_t cols = complex_col_count(matrix);
    ComplexMatrix result(cols, std::vector<std::complex<double>>(rows, {0.0, 0.0}));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::vector<ComplexMatrix> transpose_complex_block_batch(
    const std::vector<ComplexMatrix>& blocks) {
    std::vector<ComplexMatrix> result;
    result.reserve(blocks.size());
    for (const auto& block : blocks) {
        result.push_back(transpose_complex_matrix(block));
    }
    return result;
}

void make_kq_complex_block_batches(const std::vector<HostMatrix>& left_blocks,
                                   const std::vector<HostMatrix>& right_blocks,
                                   std::vector<ComplexMatrix>& left_complex,
                                   std::vector<ComplexMatrix>& right_complex) {
    if (left_blocks.size() != kQkBlockProducts || right_blocks.size() != kQkBlockProducts) {
        throw std::invalid_argument("QK real block count mismatch for complex packing");
    }
    left_complex.clear();
    right_complex.clear();
    left_complex.reserve(kQkComplexBlockProducts);
    right_complex.reserve(kQkComplexBlockProducts);
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        const std::size_t base = head * 4;
        left_complex.push_back(combine_real_imag_blocks(left_blocks[base + 0], left_blocks[base + 2]));
        right_complex.push_back(real_block_to_complex(right_blocks[base + 0]));
        left_complex.push_back(combine_real_imag_blocks(left_blocks[base + 1], left_blocks[base + 3]));
        right_complex.push_back(real_block_to_complex(right_blocks[base + 1]));
    }
}

std::vector<HostMatrix> split_kq_complex_products(const std::vector<ComplexMatrix>& complex_blocks) {
    if (complex_blocks.size() != kQkComplexBlockProducts) {
        throw std::invalid_argument("QK complex block count mismatch");
    }
    std::vector<HostMatrix> real_blocks(
        kQkBlockProducts,
        HostMatrix(kBlockDimForQk, std::vector<double>(kBlockDimForQk, 0.0)));
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        const std::size_t complex_base = head * 2;
        const std::size_t real_base = head * 4;
        const ComplexMatrix& b0 = complex_blocks[complex_base + 0];
        const ComplexMatrix& b1 = complex_blocks[complex_base + 1];
        if (complex_row_count(b0) != kBlockDimForQk || complex_col_count(b0) != kBlockDimForQk ||
            complex_row_count(b1) != kBlockDimForQk || complex_col_count(b1) != kBlockDimForQk) {
            throw std::invalid_argument("decoded QK complex block shape mismatch");
        }
        for (std::size_t row = 0; row < kBlockDimForQk; ++row) {
            for (std::size_t col = 0; col < kBlockDimForQk; ++col) {
                real_blocks[real_base + 0][row][col] = b0[row][col].real();
                real_blocks[real_base + 2][row][col] = b0[row][col].imag();
                real_blocks[real_base + 1][row][col] = b1[row][col].real();
                real_blocks[real_base + 3][row][col] = b1[row][col].imag();
            }
        }
    }
    return real_blocks;
}

ScoreErrorStats compare_score_batches(const std::vector<HostMatrix>& actual,
                                      const std::vector<HostMatrix>& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("score batch size mismatch");
    }
    ScoreErrorStats stats;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t head = 0; head < actual.size(); ++head) {
        for (std::size_t row = 0; row < kSequenceLength; ++row) {
            for (std::size_t col = 0; col < kSequenceLength; ++col) {
                const double diff = actual[head][row][col] - expected[head][row][col];
                const double error = std::abs(diff);
                squared_sum += static_cast<long double>(error) * error;
                ++count;
                if (error > stats.max_abs_error) {
                    stats.max_abs_error = error;
                    stats.worst_head = head;
                    stats.worst_row = row;
                    stats.worst_col = col;
                    stats.worst_actual = actual[head][row][col];
                    stats.worst_expected = expected[head][row][col];
                }
            }
        }
    }
    stats.mse = static_cast<double>(squared_sum / static_cast<long double>(count));
    return stats;
}

void print_score_error(const char* label, const ScoreErrorStats& stats) {
    std::cout << label << ": max_abs_error=" << std::scientific << std::setprecision(6)
              << stats.max_abs_error << ", mse=" << stats.mse << std::defaultfloat
              << ", worst=(head " << stats.worst_head
              << ", row " << stats.worst_row
              << ", col " << stats.worst_col << ")"
              << ", actual=" << stats.worst_actual
              << ", expected=" << stats.worst_expected << std::endl;
}

double bytes_to_mib(std::uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

std::size_t attention_softmax_row_count() {
    return kNumHeadsForQk * kSequenceLength;
}

std::size_t clamp_softmax_rows(std::size_t rows) {
    return std::min(rows, attention_softmax_row_count());
}

std::size_t softmax_valid_key_count(std::size_t softmax_row, bool causal_mask) {
    if (!causal_mask) {
        return kSequenceLength;
    }
    return (softmax_row % kSequenceLength) + 1;
}

SoftmaxEvaluationLayout make_softmax_evaluation_layout(std::size_t rows_to_eval,
                                                       bool causal_mask) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    SoftmaxEvaluationLayout layout;
    layout.rows = rows_to_eval;
    layout.causal_mask = causal_mask;
    layout.row_offsets.assign(rows_to_eval + 1, 0);
    layout.row_lengths.assign(rows_to_eval, 0);
    std::size_t offset = 0;
    for (std::size_t row = 0; row < rows_to_eval; ++row) {
        const std::size_t valid = softmax_valid_key_count(row, causal_mask);
        layout.row_offsets[row] = static_cast<int>(offset);
        layout.row_lengths[row] = static_cast<int>(valid);
        offset += valid;
    }
    layout.row_offsets[rows_to_eval] = static_cast<int>(offset);
    layout.active_values = offset;
    return layout;
}

std::size_t parse_softmax_rows_arg(int argc, char** argv, std::size_t default_rows) {
    std::size_t rows = default_rows;
    const std::string prefix = "--softmax-rows=";
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind(prefix, 0) != 0) {
            continue;
        }
        const std::string text = arg.substr(prefix.size());
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
        if (end == text.c_str() || *end != '\0') {
            throw std::invalid_argument("invalid --softmax-rows value");
        }
        rows = static_cast<std::size_t>(parsed);
    }
    return clamp_softmax_rows(rows);
}

int parse_positive_int_arg(int argc, char** argv,
                           const std::string& prefix,
                           int default_value) {
    int value = default_value;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind(prefix, 0) != 0) {
            continue;
        }
        const std::string text = arg.substr(prefix.size());
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(text.c_str(), &end, 10);
        if (end == text.c_str() || *end != '\0' || parsed == 0 ||
            parsed > static_cast<unsigned long>(kMaxSoftmaxPartyThreads)) {
            throw std::invalid_argument("invalid " + prefix + " value");
        }
        value = static_cast<int>(parsed);
    }
    return value;
}

int softmax_party_threads() {
    return std::max(1, g_softmax_party_threads);
}

bool softmax_wide_exp_ring() {
    return g_softmax_wide_exp_ring;
}

bool softmax_approx_product_trunc() {
    return g_softmax_approx_product_trunc;
}

std::uint64_t fixed_ring_mask(int ell) {
    return ell == 64 ? ~0ULL : ((1ULL << ell) - 1);
}

std::uint64_t encode_fixed_to_ring(double value, int ell, int scale) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("cannot encode non-finite fixed-point value");
    }
    if (ell <= 0 || ell > 64 || scale < 0) {
        throw std::invalid_argument("invalid fixed-point encode parameters");
    }
    const long double scaled = static_cast<long double>(value) * std::ldexp(1.0L, scale);
    const long double rounded = std::round(scaled);
    if (ell == 64) {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(rounded));
    }
    const __int128 modulus = static_cast<__int128>(1) << ell;
    __int128 encoded = static_cast<__int128>(rounded);
    encoded %= modulus;
    if (encoded < 0) {
        encoded += modulus;
    }
    return static_cast<std::uint64_t>(encoded);
}

double decode_fixed_from_ring(std::uint64_t value, int ell, int scale, bool signed_value) {
    if (ell <= 0 || ell > 64 || scale < 0) {
        throw std::invalid_argument("invalid fixed-point decode parameters");
    }
    value &= fixed_ring_mask(ell);
    long double centered = 0.0L;
    if (signed_value && ell == 64) {
        centered = static_cast<long double>(static_cast<std::int64_t>(value));
    } else if (signed_value && ell < 64 && (value & (1ULL << (ell - 1))) != 0) {
        const __int128 signed_int =
            static_cast<__int128>(value) - (static_cast<__int128>(1) << ell);
        centered = static_cast<long double>(signed_int);
    } else {
        centered = static_cast<long double>(value);
    }
    return static_cast<double>(centered / std::ldexp(1.0L, scale));
}

double sample_softmax_mask_share(std::uint64_t& state) {
    const std::uint64_t raw = splitmix64(state);
    const double unit = static_cast<double>(raw >> 11) * (1.0 / 9007199254740992.0);
    return (2.0 * unit - 1.0) * 64.0;
}

struct MpcComplexSincShares {
    std::vector<ComplexMatrix> p0;
    std::vector<ComplexMatrix> p1;
    std::uint64_t comm_bytes = 0;
    double wall_ms = 0.0;
};

struct MpcQkScoreShares {
    std::vector<HostMatrix> p0;
    std::vector<HostMatrix> p1;
    std::uint64_t bridge_comm_bytes = 0;
    double bridge_wall_ms = 0.0;
};

struct FixedSharePayload {
    std::vector<std::uint64_t> data;
    std::size_t rows = 0;
    std::size_t cols = 0;
    int ell = 0;
    int scale = 0;
    bool signed_value = true;
};

struct MpcSoftmaxStageStats {
    std::uint64_t p0_bytes = 0;
    std::uint64_t p1_bytes = 0;
    double p0_ms = 0.0;
    double p1_ms = 0.0;

    std::uint64_t total_bytes() const {
        return p0_bytes + p1_bytes;
    }

    double wall_ms() const {
        return std::max(p0_ms, p1_ms);
    }
};

struct BfvOleFineStats {
    std::uint64_t calls = 0;
    std::uint64_t owner_calls = 0;
    std::uint64_t evaluator_calls = 0;
    std::uint64_t values = 0;
    std::uint64_t prime_rounds = 0;
    std::uint64_t chunks = 0;
    std::uint64_t ciphertexts_sent = 0;
    std::uint64_t ciphertexts_received = 0;
    std::uint64_t serialized_send_bytes = 0;
    std::uint64_t serialized_recv_bytes = 0;

    double total_ms = 0.0;
    double mask_sample_ms = 0.0;
    double owner_encode_ms = 0.0;
    double owner_encrypt_ms = 0.0;
    double owner_serialize_ms = 0.0;
    double owner_send_ms = 0.0;
    double owner_recv_ms = 0.0;
    double owner_load_ms = 0.0;
    double owner_decrypt_ms = 0.0;
    double owner_decode_ms = 0.0;
    double evaluator_recv_ms = 0.0;
    double evaluator_load_ms = 0.0;
    double evaluator_encode_ms = 0.0;
    double evaluator_mul_plain_ms = 0.0;
    double evaluator_mask_prepare_ms = 0.0;
    double evaluator_mask_encode_ms = 0.0;
    double evaluator_add_plain_ms = 0.0;
    double evaluator_serialize_ms = 0.0;
    double evaluator_send_ms = 0.0;
    double crt_finalize_ms = 0.0;

    void add(const BfvOleFineStats& other) {
        calls += other.calls;
        owner_calls += other.owner_calls;
        evaluator_calls += other.evaluator_calls;
        values += other.values;
        prime_rounds += other.prime_rounds;
        chunks += other.chunks;
        ciphertexts_sent += other.ciphertexts_sent;
        ciphertexts_received += other.ciphertexts_received;
        serialized_send_bytes += other.serialized_send_bytes;
        serialized_recv_bytes += other.serialized_recv_bytes;

        total_ms += other.total_ms;
        mask_sample_ms += other.mask_sample_ms;
        owner_encode_ms += other.owner_encode_ms;
        owner_encrypt_ms += other.owner_encrypt_ms;
        owner_serialize_ms += other.owner_serialize_ms;
        owner_send_ms += other.owner_send_ms;
        owner_recv_ms += other.owner_recv_ms;
        owner_load_ms += other.owner_load_ms;
        owner_decrypt_ms += other.owner_decrypt_ms;
        owner_decode_ms += other.owner_decode_ms;
        evaluator_recv_ms += other.evaluator_recv_ms;
        evaluator_load_ms += other.evaluator_load_ms;
        evaluator_encode_ms += other.evaluator_encode_ms;
        evaluator_mul_plain_ms += other.evaluator_mul_plain_ms;
        evaluator_mask_prepare_ms += other.evaluator_mask_prepare_ms;
        evaluator_mask_encode_ms += other.evaluator_mask_encode_ms;
        evaluator_add_plain_ms += other.evaluator_add_plain_ms;
        evaluator_serialize_ms += other.evaluator_serialize_ms;
        evaluator_send_ms += other.evaluator_send_ms;
        crt_finalize_ms += other.crt_finalize_ms;
    }
};

struct OfflineOnlineProfile {
    double offline_ms = 0.0;
    double online_ms = 0.0;
    std::uint64_t offline_comm_bytes = 0;
    std::uint64_t online_comm_bytes = 0;
    bool has_spu_runtime_profile = false;
    double spu_input_ms = 0.0;
    double spu_execution_ms = 0.0;
    double spu_output_ms = 0.0;
    double spu_total_ms = 0.0;
};

struct MpcSoftmaxResult {
    FixedSharePayload p0;
    FixedSharePayload p1;
    MpcSoftmaxStageStats input_stage;
    MpcSoftmaxStageStats max_stage;
    MpcSoftmaxStageStats exp_stage;
    MpcSoftmaxStageStats exp_clip_less_stage;
    MpcSoftmaxStageStats exp_base_stage;
    std::array<MpcSoftmaxStageStats, kSoftmaxExpIters> exp_square_stages;
    MpcSoftmaxStageStats exp_square_mul_substage;
    MpcSoftmaxStageStats exp_square_trunc_substage;
    MpcSoftmaxStageStats exp_output_mux_stage;
    MpcSoftmaxStageStats sum_stage;
    MpcSoftmaxStageStats reciprocal_stage;
    MpcSoftmaxStageStats final_mul_stage;
    MpcSoftmaxStageStats final_mul_mul_substage;
    MpcSoftmaxStageStats final_mul_trunc_substage;
    std::uint64_t softmax_comm_p0_bytes = 0;
    std::uint64_t softmax_comm_p1_bytes = 0;
    std::uint64_t softmax_comm_bytes = 0;
    int party_threads = kDefaultSoftmaxPartyThreads;
    BfvOleFineStats exp_square_bfv_ole_p0;
    BfvOleFineStats exp_square_bfv_ole_p1;
    BfvOleFineStats final_mul_bfv_ole_p0;
    BfvOleFineStats final_mul_bfv_ole_p1;
    double he_backend_setup_ms = 0.0;
    OfflineOnlineProfile phase_profile;
    double wall_ms = 0.0;
};

struct MpcLayerNormResult {
    FixedSharePayload p0;
    FixedSharePayload p1;
    std::uint64_t comm_p0_bytes = 0;
    std::uint64_t comm_p1_bytes = 0;
    std::uint64_t comm_bytes = 0;
    OfflineOnlineProfile phase_profile;
    double wall_ms = 0.0;
};

struct MpcGeluResult {
    FixedSharePayload p0;
    FixedSharePayload p1;
    std::uint64_t comm_p0_bytes = 0;
    std::uint64_t comm_p1_bytes = 0;
    std::uint64_t comm_bytes = 0;
    OfflineOnlineProfile phase_profile;
    double wall_ms = 0.0;
};

void print_softmax_stage_breakdown(const MpcSoftmaxResult& result) {
    auto print_stage = [&](const char* name, const MpcSoftmaxStageStats& stage) {
        const double pct = result.softmax_comm_bytes == 0
            ? 0.0
            : (100.0 * static_cast<double>(stage.total_bytes()) /
               static_cast<double>(result.softmax_comm_bytes));
        std::cout << "  " << name
                  << "_comm_mib=" << bytes_to_mib(stage.total_bytes())
                  << " (" << pct << "%)"
                  << ", p0_mib=" << bytes_to_mib(stage.p0_bytes)
                  << ", p1_mib=" << bytes_to_mib(stage.p1_bytes)
                  << ", wall_ms=" << stage.wall_ms() << "\n";
    };

    std::cout << "softmax_stage_breakdown:\n";
    print_stage("input_shares", result.input_stage);
    print_stage("row_max", result.max_stage);
    print_stage("neg_exp", result.exp_stage);
    print_stage("exp_clip_less", result.exp_clip_less_stage);
    print_stage("exp_base_trunc", result.exp_base_stage);
    for (std::size_t iter = 0; iter < result.exp_square_stages.size(); ++iter) {
        const std::string name = "exp_square_" + std::to_string(iter + 1);
        print_stage(name.c_str(), result.exp_square_stages[iter]);
    }
    print_stage("exp_square_mul_substage_total", result.exp_square_mul_substage);
    print_stage("exp_square_trunc_substage_total", result.exp_square_trunc_substage);
    print_stage("exp_output_mux", result.exp_output_mux_stage);
    print_stage("row_sum", result.sum_stage);
    print_stage("reciprocal", result.reciprocal_stage);
    print_stage("final_mul", result.final_mul_stage);
    print_stage("final_mul_mul_substage", result.final_mul_mul_substage);
    print_stage("final_mul_trunc_substage", result.final_mul_trunc_substage);
}

void print_bfv_ole_fine_stats(const char* name,
                              const BfvOleFineStats& p0,
                              const BfvOleFineStats& p1) {
    BfvOleFineStats total = p0;
    total.add(p1);
    if (total.calls == 0) {
        return;
    }
    auto print_phase = [&](const char* phase, double ms) {
        std::cout << "    " << phase << "_cpu_ms_sum=" << ms << "\n";
    };

    std::cout << "  " << name
              << ": calls(p0/p1)=" << p0.calls << "/" << p1.calls
              << ", owner_calls=" << total.owner_calls
              << ", evaluator_calls=" << total.evaluator_calls
              << ", values_per_party_sum=" << total.values
              << ", prime_rounds=" << total.prime_rounds
              << ", chunks=" << total.chunks
              << ", ct_sent=" << total.ciphertexts_sent
              << ", ct_recv=" << total.ciphertexts_received
              << ", send_wire_mib=" << bytes_to_mib(total.serialized_send_bytes)
              << ", recv_wire_mib=" << bytes_to_mib(total.serialized_recv_bytes)
              << ", total_ms(p0/p1)=" << p0.total_ms << "/" << p1.total_ms
              << "\n";
    print_phase("mask_sample", total.mask_sample_ms);
    print_phase("owner_encode", total.owner_encode_ms);
    print_phase("owner_encrypt", total.owner_encrypt_ms);
    print_phase("owner_serialize", total.owner_serialize_ms);
    print_phase("owner_send", total.owner_send_ms);
    print_phase("owner_recv", total.owner_recv_ms);
    print_phase("owner_load", total.owner_load_ms);
    print_phase("owner_decrypt", total.owner_decrypt_ms);
    print_phase("owner_decode", total.owner_decode_ms);
    print_phase("evaluator_recv", total.evaluator_recv_ms);
    print_phase("evaluator_load", total.evaluator_load_ms);
    print_phase("evaluator_encode", total.evaluator_encode_ms);
    print_phase("evaluator_mul_plain", total.evaluator_mul_plain_ms);
    print_phase("evaluator_mask_prepare", total.evaluator_mask_prepare_ms);
    print_phase("evaluator_mask_encode", total.evaluator_mask_encode_ms);
    print_phase("evaluator_add_plain", total.evaluator_add_plain_ms);
    print_phase("evaluator_serialize", total.evaluator_serialize_ms);
    print_phase("evaluator_send", total.evaluator_send_ms);
    print_phase("crt_finalize", total.crt_finalize_ms);
}

void print_bfv_ole_fine_profile(const MpcSoftmaxResult& result) {
    std::cout << "softmax_bfv_ole_fine_profile:\n";
    print_bfv_ole_fine_stats("exp_square_bfv_ole",
                             result.exp_square_bfv_ole_p0,
                             result.exp_square_bfv_ole_p1);
    print_bfv_ole_fine_stats("final_mul_bfv_ole",
                             result.final_mul_bfv_ole_p0,
                             result.final_mul_bfv_ole_p1);
}

void set_party_stage_stats(MpcSoftmaxStageStats& stage,
                           int party,
                           std::uint64_t comm_bytes,
                           double wall_ms) {
    if (party == sci::ALICE) {
        stage.p0_bytes = comm_bytes;
        stage.p0_ms = wall_ms;
    } else {
        stage.p1_bytes = comm_bytes;
        stage.p1_ms = wall_ms;
    }
}

void add_party_stage_stats(MpcSoftmaxStageStats& stage,
                           int party,
                           std::uint64_t comm_bytes,
                           double wall_ms) {
    if (party == sci::ALICE) {
        stage.p0_bytes += comm_bytes;
        stage.p0_ms += wall_ms;
    } else {
        stage.p1_bytes += comm_bytes;
        stage.p1_ms += wall_ms;
    }
}

MpcComplexSincShares secure_complex_sinc_columns_to_mpc_shares(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    const SincPackingPrecompute* precompute,
    std::uint64_t seed,
    const char* label) {
    if (columns.empty() || columns.size() != matrix_dim) {
        throw std::invalid_argument("complex SinC ciphertext column shape mismatch for MPC bridge");
    }
    const auto parms_id = columns.front().parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid parms_id for complex SinC MPC bridge");
    }
    for (const auto& ct : columns) {
        if (ct.parms_id() != parms_id) {
            throw std::invalid_argument("complex SinC ciphertext bridge expects matching levels");
        }
        if (!ct.is_ntt_form()) {
            throw std::invalid_argument("complex SinC ciphertext bridge expects NTT ciphertexts");
        }
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    if (batch_count > slot_count) {
        throw std::invalid_argument("complex SinC MPC bridge batch count exceeds slot count");
    }
    SincPackingPrecompute local_precompute;
    const SincPackingPrecompute* sinc_precompute = precompute;
    if (sinc_precompute == nullptr) {
        local_precompute = make_sinc_packing_precompute(context, matrix_dim);
        sinc_precompute = &local_precompute;
    }
    if (sinc_precompute->matrix_dim != matrix_dim ||
        sinc_precompute->ring_degree != ring_degree ||
        sinc_precompute->subring_degree != subring_degree ||
        sinc_precompute->slot_count != slot_count) {
        throw std::invalid_argument("complex SinC MPC bridge precompute mismatch");
    }

    const auto bridge_start = std::chrono::steady_clock::now();
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    const double active_scale = columns.front().scale();
    const SincRealDftPlan& sinc_plan = sinc_precompute->dft_plan;
    seal::Decryptor decryptor(context, secret_key);

    MpcComplexSincShares shares;
    shares.p0.assign(
        batch_count,
        ComplexMatrix(matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0})));
    shares.p1.assign(
        batch_count,
        ComplexMatrix(matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0})));
    for (std::size_t batch = 0; batch < batch_count; ++batch) {
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t col = 0; col < matrix_dim; ++col) {
                shares.p1[batch][row][col] = {
                    sample_softmax_mask_share(seed),
                    sample_softmax_mask_share(seed)};
            }
        }
    }

    std::uint64_t masked_cipher_comm_bytes = 0;
    std::vector<std::complex<double>> p1_slots(batch_count, {0.0, 0.0});
    std::vector<double> p1_coeffs;
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                p1_slots[batch] = shares.p1[batch][row][col];
            }
            sinc_complex_slots_encode_with_plan(sinc_plan, p1_slots, p1_coeffs);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t h = 0; h < subring_degree; ++h) {
                    const std::size_t coeff_index =
                        sinc_precompute->coeff_index_map[row * subring_degree + h];
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p1_coeffs[h], active_scale, modulus);
                }
            }
        }
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());

        seal::Ciphertext masked = columns[col];
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                masked.data(0)[base + i] =
                    ckks_matrix::sub_mod(masked.data(0)[base + i], p1_plain_ntt[base + i], modulus);
            }
        }
        masked_cipher_comm_bytes += static_cast<std::uint64_t>(
            masked.save_size(seal::compr_mode_type::none));

        seal::Plaintext plain;
        decryptor.decrypt(masked, plain);
        std::vector<std::uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        ckks_matrix::transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
        const std::uint64_t decode_modulus = moduli.front();
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(subring_degree, 0.0);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const std::size_t coeff_index =
                    sinc_precompute->coeff_index_map[row * subring_degree + h];
                local_coeffs[h] =
                    static_cast<double>(ckks_matrix::centered_from_mod(coeffs[coeff_index], decode_modulus)) /
                    active_scale;
            }
            const auto slots = sinc_complex_slots_decode_with_plan(sinc_plan, local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                shares.p0[batch][row][col] = slots[batch];
            }
        }
    }

    shares.comm_bytes = masked_cipher_comm_bytes;
    transfer_localhost_payload_bytes(masked_cipher_comm_bytes, label,
                                     "P1->P0 masked SinC ciphertext batch");
    shares.wall_ms = elapsed_ms_between(bridge_start, std::chrono::steady_clock::now());
    if (g_emit_offline_online_breakdown) {
        std::cout << label << " secure CKKSSinC->MPC comm: masked_sinc_ciphertexts="
                  << masked_cipher_comm_bytes << " bytes.\n";
        std::cout << label << " secure CKKSSinC->MPC: P1 subtracted a random SinC plaintext share; "
                  << "P0 decrypted only masked SinC slots.\n";
    }
    return shares;
}

MpcQkScoreShares qk_score_shares_from_complex_sinc_shares(const MpcComplexSincShares& complex_shares) {
    MpcQkScoreShares shares;
    shares.p0 = reassemble_qk_scores(split_kq_complex_products(complex_shares.p0));
    shares.p1 = reassemble_qk_scores(split_kq_complex_products(complex_shares.p1));
    shares.bridge_comm_bytes = complex_shares.comm_bytes;
    shares.bridge_wall_ms = complex_shares.wall_ms;
    return shares;
}

std::vector<HostMatrix> combine_score_shares(const MpcQkScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("QK score share batch size mismatch");
    }
    std::vector<HostMatrix> combined = shares.p0;
    for (std::size_t head = 0; head < combined.size(); ++head) {
        for (std::size_t row = 0; row < kSequenceLength; ++row) {
            for (std::size_t col = 0; col < kSequenceLength; ++col) {
                combined[head][row][col] += shares.p1[head][row][col];
            }
        }
    }
    return combined;
}

std::vector<HostMatrix> softmax_reference_from_mpc_scores(
    const MpcQkScoreShares& shares,
    std::size_t rows_to_eval,
    bool causal_mask) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    std::vector<HostMatrix> reference(
        kNumHeadsForQk, HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    std::vector<double> row_values(kSequenceLength, 0.0);
    std::vector<double> exponentials(kSequenceLength, 0.0);
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        const std::size_t valid_keys = softmax_valid_key_count(softmax_row, causal_mask);
        double max_value = -std::numeric_limits<double>::infinity();
        for (std::size_t key = 0; key < valid_keys; ++key) {
            row_values[key] =
                (shares.p0[head][key][query] + shares.p1[head][key][query]) *
                kAttentionScoreScale;
            max_value = std::max(max_value, row_values[key]);
        }
        double sum = 0.0;
        for (std::size_t key = 0; key < valid_keys; ++key) {
            exponentials[key] = std::exp(row_values[key] - max_value);
            sum += exponentials[key];
        }
        for (std::size_t key = 0; key < valid_keys; ++key) {
            reference[head][key][query] = exponentials[key] / sum;
        }
    }
    return reference;
}

ScoreErrorStats compare_score_batches_selected_rows(
    const std::vector<HostMatrix>& actual,
    const std::vector<HostMatrix>& expected,
    std::size_t rows_to_eval) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("selected score batch size mismatch");
    }
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    ScoreErrorStats stats;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < kSequenceLength; ++key) {
            const double diff = actual[head][key][query] - expected[head][key][query];
            const double error = std::abs(diff);
            squared_sum += static_cast<long double>(error) * error;
            ++count;
            if (error > stats.max_abs_error) {
                stats.max_abs_error = error;
                stats.worst_head = head;
                stats.worst_row = key;
                stats.worst_col = query;
                stats.worst_actual = actual[head][key][query];
                stats.worst_expected = expected[head][key][query];
            }
        }
    }
    stats.mse = count == 0 ? 0.0 : static_cast<double>(squared_sum / static_cast<long double>(count));
    return stats;
}

FixedSharePayload flatten_score_shares_to_fixed(
    const MpcQkScoreShares& shares,
    bool party_zero_share,
    std::size_t rows_to_eval) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    FixedSharePayload payload;
    payload.rows = rows_to_eval;
    payload.cols = kSequenceLength;
    payload.ell = kSoftmaxFixedEll;
    payload.scale = kSoftmaxScaleBits;
    payload.signed_value = true;
    payload.data.assign(payload.rows * payload.cols, 0);
    const auto& src = party_zero_share ? shares.p0 : shares.p1;
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < kSequenceLength; ++key) {
            const double value = src[head][key][query] * kAttentionScoreScale;
            payload.data[softmax_row * payload.cols + key] =
                encode_fixed_to_ring(value, payload.ell, payload.scale);
        }
    }
    return payload;
}

FixedSharePayload flatten_score_shares_to_spu_fm64(
    const MpcQkScoreShares& shares,
    bool party_zero_share,
    std::size_t rows_to_eval) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    FixedSharePayload payload;
    payload.rows = rows_to_eval;
    payload.cols = kSequenceLength;
    payload.ell = 64;
    payload.scale = kSoftmaxScaleBits;
    payload.signed_value = true;
    payload.data.assign(payload.rows * payload.cols, 0);
    const auto& src = party_zero_share ? shares.p0 : shares.p1;
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < kSequenceLength; ++key) {
            const double value = src[head][key][query] * kAttentionScoreScale;
            payload.data[softmax_row * payload.cols + key] =
                encode_fixed_to_ring(value, payload.ell, payload.scale);
        }
    }
    return payload;
}

FixedSharePayload flatten_score_shares_to_fixed(
    const MpcQkScoreShares& shares,
    bool party_zero_share,
    const SoftmaxEvaluationLayout& layout) {
    FixedSharePayload payload;
    payload.rows = layout.rows;
    payload.cols = layout.active_values;
    payload.ell = kSoftmaxFixedEll;
    payload.scale = kSoftmaxScaleBits;
    payload.signed_value = true;
    payload.data.assign(layout.active_values, 0);
    const auto& src = party_zero_share ? shares.p0 : shares.p1;
    for (std::size_t softmax_row = 0; softmax_row < layout.rows; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        const int offset = layout.row_offsets[softmax_row];
        const int valid_keys = layout.row_lengths[softmax_row];
        for (int key = 0; key < valid_keys; ++key) {
            const double value = src[head][static_cast<std::size_t>(key)][query] *
                                 kAttentionScoreScale;
            payload.data[static_cast<std::size_t>(offset + key)] =
                encode_fixed_to_ring(value, payload.ell, payload.scale);
        }
    }
    return payload;
}

std::vector<HostMatrix> open_softmax_payloads_to_transposed_scores(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows || p0.cols != p1.cols ||
        p0.ell != p1.ell || p0.scale != p1.scale) {
        throw std::invalid_argument("softmax output payload share mismatch");
    }
    std::vector<HostMatrix> opened(
        kNumHeadsForQk, HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    const std::uint64_t mask = fixed_ring_mask(p0.ell);
    for (std::size_t softmax_row = 0; softmax_row < p0.rows; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < p0.cols; ++key) {
            const std::uint64_t value =
                (p0.data[softmax_row * p0.cols + key] +
                 p1.data[softmax_row * p1.cols + key]) &
                mask;
            opened[head][key][query] =
                decode_fixed_from_ring(value, p0.ell, p0.scale, p0.signed_value);
        }
    }
    return opened;
}

FixedSharePayload flatten_transposed_matrix_shares_to_spu_fm64(
    const MpcMatrixShares& shares,
    bool party_zero_share) {
    if (ckks_matrix::row_count(shares.p0) != kHiddenSize ||
        ckks_matrix::col_count(shares.p0) != kSequenceLength ||
        ckks_matrix::row_count(shares.p1) != kHiddenSize ||
        ckks_matrix::col_count(shares.p1) != kSequenceLength) {
        throw std::invalid_argument("LayerNorm MPC input must be H^T-shaped 1024x128");
    }

    FixedSharePayload payload;
    payload.rows = kSequenceLength;
    payload.cols = kHiddenSize;
    payload.ell = 64;
    payload.scale = kSoftmaxScaleBits;
    payload.signed_value = true;
    payload.data.assign(payload.rows * payload.cols, 0);
    const auto& src = party_zero_share ? shares.p0 : shares.p1;
    for (std::size_t token = 0; token < kSequenceLength; ++token) {
        for (std::size_t feature = 0; feature < kHiddenSize; ++feature) {
            payload.data[token * kHiddenSize + feature] =
                encode_fixed_to_ring(src[feature][token], payload.ell, payload.scale);
        }
    }
    return payload;
}

FixedSharePayload flatten_matrix_shares_to_spu_fm64(
    const MpcMatrixShares& shares,
    bool party_zero_share,
    std::size_t rows,
    std::size_t cols,
    const char* label) {
    if (ckks_matrix::row_count(shares.p0) != rows ||
        ckks_matrix::col_count(shares.p0) != cols ||
        ckks_matrix::row_count(shares.p1) != rows ||
        ckks_matrix::col_count(shares.p1) != cols) {
        throw std::invalid_argument(
            std::string(label) + " MPC input share shape mismatch");
    }

    FixedSharePayload payload;
    payload.rows = rows;
    payload.cols = cols;
    payload.ell = 64;
    payload.scale = kSoftmaxScaleBits;
    payload.signed_value = true;
    payload.data.assign(rows * cols, 0);
    const auto& src = party_zero_share ? shares.p0 : shares.p1;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            payload.data[row * cols + col] =
                encode_fixed_to_ring(src[row][col], payload.ell, payload.scale);
        }
    }
    return payload;
}

std::pair<FixedSharePayload, FixedSharePayload> secret_share_vector_to_spu_fm64(
    const std::vector<double>& values,
    std::uint64_t seed) {
    FixedSharePayload p0;
    p0.rows = 1;
    p0.cols = values.size();
    p0.ell = 64;
    p0.scale = kSoftmaxScaleBits;
    p0.signed_value = true;
    p0.data.assign(values.size(), 0);
    FixedSharePayload p1 = p0;
    const std::uint64_t mask = fixed_ring_mask(p0.ell);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint64_t encoded =
            encode_fixed_to_ring(values[i], p0.ell, p0.scale);
        p0.data[i] = splitmix64(seed) & mask;
        p1.data[i] = (encoded - p0.data[i]) & mask;
    }
    return {p0, p1};
}

HostMatrix open_spu_matrix_payload_to_transposed(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.rows != kSequenceLength || p0.cols != kHiddenSize) {
        throw std::invalid_argument("LayerNorm output payload share mismatch");
    }

    HostMatrix opened(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    const std::uint64_t mask = fixed_ring_mask(p0.ell);
    for (std::size_t token = 0; token < p0.rows; ++token) {
        for (std::size_t feature = 0; feature < p0.cols; ++feature) {
            const std::uint64_t value =
                (p0.data[token * p0.cols + feature] +
                 p1.data[token * p1.cols + feature]) &
                mask;
            opened[feature][token] =
                decode_fixed_from_ring(value, p0.ell, p0.scale, p0.signed_value);
        }
    }
    return opened;
}

HostMatrix open_spu_matrix_payload(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    const char* label) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.rows != rows || p0.cols != cols) {
        throw std::invalid_argument(
            std::string(label) + " output payload share mismatch");
    }

    HostMatrix opened(rows, std::vector<double>(cols, 0.0));
    const std::uint64_t mask = fixed_ring_mask(p0.ell);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::uint64_t value =
                (p0.data[row * cols + col] +
                 p1.data[row * cols + col]) &
                mask;
            opened[row][col] =
                decode_fixed_from_ring(value, p0.ell, p0.scale, p0.signed_value);
        }
    }
    return opened;
}

MpcMatrixShares make_ckks_ready_matrix_shares_for_test(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::uint64_t seed) {
    const HostMatrix opened = open_spu_matrix_payload_to_transposed(p0, p1);
    MpcMatrixShares shares;
    shares.p0.assign(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    shares.p1.assign(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    std::uint64_t state = seed;
    for (std::size_t feature = 0; feature < kHiddenSize; ++feature) {
        for (std::size_t token = 0; token < kSequenceLength; ++token) {
            const std::uint64_t raw = splitmix64(state);
            const double unit = static_cast<double>(raw >> 11) *
                                (1.0 / 9007199254740992.0);
            const double mask = (2.0 * unit - 1.0) * 0.25;
            shares.p1[feature][token] = mask;
            shares.p0[feature][token] = opened[feature][token] - mask;
        }
    }
    shares.comm_bytes = 0;
    shares.wall_ms = 0.0;
    return shares;
}

MpcMatrixShares make_ckks_ready_matrix_shares_for_test(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    std::uint64_t seed,
    const char* label) {
    const HostMatrix opened = open_spu_matrix_payload(p0, p1, rows, cols, label);
    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::uint64_t state = seed;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::uint64_t raw = splitmix64(state);
            const double unit = static_cast<double>(raw >> 11) *
                                (1.0 / 9007199254740992.0);
            const double mask = (2.0 * unit - 1.0) * 0.25;
            shares.p1[row][col] = mask;
            shares.p0[row][col] = opened[row][col] - mask;
        }
    }
    shares.comm_bytes = 0;
    shares.wall_ms = 0.0;
    return shares;
}

struct SignedFixedShareVectors {
    std::vector<std::int64_t> p0;
    std::vector<std::int64_t> p1;
    std::uint64_t comm_bytes = 0;
    double wall_ms = 0.0;
};

struct CkksReadyFixedMatrixShares {
    MpcMatrixShares real_shares;
    SignedFixedShareVectors fixed_shares;
    std::size_t rows = 0;
    std::size_t cols = 0;
    int fixed_scale_bits = 0;
};

SignedFixedShareVectors signed_raw_fm64_to_small_ring_shares_secure(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    int bridge_ell,
    const char* label) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.signed_value != p1.signed_value) {
        throw std::invalid_argument(std::string(label) + " raw-share payload mismatch");
    }
    if (!p0.signed_value || p0.ell != 64 || bridge_ell <= p0.scale + 1 ||
        bridge_ell >= 63) {
        throw std::invalid_argument(std::string(label) +
                                    " expects signed FM64 shares and a safe bridge ring");
    }

    SignedFixedShareVectors result;
    const std::size_t count = p0.data.size();
    result.p0.assign(count, 0);
    result.p1.assign(count, 0);
    if (count == 0) {
        return result;
    }

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
    const std::uint64_t bridge_mask = fixed_ring_mask(bridge_ell);
    const std::int64_t bridge_modulus =
        static_cast<std::int64_t>(1ULL << bridge_ell);
    std::uint64_t comm0 = 0;
    std::uint64_t comm1 = 0;
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;
    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);

    auto party_worker = [&](int party,
                            const std::vector<std::uint64_t>& raw_share,
                            std::vector<std::int64_t>& signed_share,
                            std::uint64_t& comm_out,
                            std::exception_ptr& eptr) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            sci::OTPack& otpack = *party_runtime.otpack;
            const std::uint64_t comm_start = iopack.get_comm();

            std::vector<std::uint64_t> reduced(count, 0);
            std::vector<std::uint8_t> sign_xor_share(count, 0);
            std::vector<std::uint8_t> wrap_xor_share(count, 0);
            for (std::size_t i = 0; i < count; ++i) {
                reduced[i] = raw_share[i] & bridge_mask;
            }

            XTProtocol xt(party, &iopack, &otpack);
            xt.aux->MSB(reduced.data(), sign_xor_share.data(),
                        static_cast<int32_t>(count), bridge_ell);
            xt.aux->MSB_to_Wrap(reduced.data(), sign_xor_share.data(),
                                wrap_xor_share.data(),
                                static_cast<int32_t>(count), bridge_ell);

            BumbleBeeStyleBitB2A b2a(party, otpack);
            const std::vector<std::int64_t> sign_share =
                b2a.exact_single_bit(sign_xor_share);
            const std::vector<std::int64_t> wrap_share =
                b2a.exact_single_bit(wrap_xor_share);
            for (std::size_t i = 0; i < count; ++i) {
                signed_share[i] = static_cast<std::int64_t>(reduced[i]) -
                                  (sign_share[i] + wrap_share[i]) * bridge_modulus;
            }

            comm_out = iopack.get_comm() - comm_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    const auto start = std::chrono::steady_clock::now();
    std::thread p0_thread(party_worker, sci::ALICE, std::cref(p0.data),
                          std::ref(result.p0), std::ref(comm0), std::ref(eptr0));
    std::thread p1_thread(party_worker, sci::BOB, std::cref(p1.data),
                          std::ref(result.p1), std::ref(comm1), std::ref(eptr1));
    p0_thread.join();
    p1_thread.join();
    if (eptr0) {
        std::rethrow_exception(eptr0);
    }
    if (eptr1) {
        std::rethrow_exception(eptr1);
    }
    result.comm_bytes = comm0 + comm1;
    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    std::cout << label << " raw FM64->small signed shares: ell=" << bridge_ell
              << ", used SCI MSB + MSB_to_Wrap + BumbleBee-style OT B2A, comm="
              << result.comm_bytes << " bytes.\n";
    return result;
#else
    throw std::runtime_error(
        std::string(label) +
        " secure raw-share bridge requires EzPC/SCI support");
#endif
}

std::uint64_t parse_openbumblebee_link_total_bytes(const std::string& text) {
    const std::string send_marker = "Link details: total send MiB ";
    const std::size_t send_pos = text.rfind(send_marker);
    if (send_pos == std::string::npos) {
        return 0;
    }
    const char* send_begin = text.c_str() + send_pos + send_marker.size();
    char* send_end = nullptr;
    const double send_mib = std::strtod(send_begin, &send_end);
    if (send_end == send_begin) {
        return 0;
    }
    const std::string recv_marker = "recv MiB ";
    const std::size_t recv_pos =
        text.find(recv_marker, static_cast<std::size_t>(send_end - text.c_str()));
    if (recv_pos == std::string::npos) {
        return 0;
    }
    const char* recv_begin = text.c_str() + recv_pos + recv_marker.size();
    char* recv_end = nullptr;
    const double recv_mib = std::strtod(recv_begin, &recv_end);
    if (recv_end == recv_begin) {
        return 0;
    }
    return static_cast<std::uint64_t>(
        (send_mib + recv_mib) * 1024.0 * 1024.0);
}

SignedFixedShareVectors signed_raw_fm64_to_small_ring_shares_cheetah_batched(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    int bridge_ell,
    const char* label) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.signed_value != p1.signed_value) {
        throw std::invalid_argument(std::string(label) + " raw-share payload mismatch");
    }
    if (!p0.signed_value || p0.ell != 64 || bridge_ell <= p0.scale + 1 ||
        bridge_ell > 32) {
        throw std::invalid_argument(std::string(label) +
                                    " expects signed FM64 shares and bridge_ell <= 32");
    }
    if (!std::filesystem::exists(kOpenBumbleBeeRawShareToCkksFixed)) {
        throw std::runtime_error(
            "OpenBumbleBee/Cheetah raw-share bridge is not built: " +
            std::string(kOpenBumbleBeeRawShareToCkksFixed));
    }

    SignedFixedShareVectors result;
    const std::size_t count = p0.data.size();
    result.p0.assign(count, 0);
    result.p1.assign(count, 0);
    if (count == 0) {
        return result;
    }

    const auto unique =
        std::to_string(static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::filesystem::path work_dir =
        std::filesystem::temp_directory_path() /
        ("transformer_ckks_cheetah_raw_bridge_" + unique);
    std::filesystem::create_directories(work_dir);
    const std::filesystem::path in0 = work_dir / "input_p0.u64";
    const std::filesystem::path in1 = work_dir / "input_p1.u64";
    const std::filesystem::path out0 = work_dir / "output_p0.u64";
    const std::filesystem::path out1 = work_dir / "output_p1.u64";
    const std::filesystem::path log = work_dir / "cheetah_raw_bridge.log";

    try {
        write_u64_binary_file(in0, p0.data);
        write_u64_binary_file(in1, p1.data);
        const std::string shape =
            std::to_string(p0.rows) + "," + std::to_string(p0.cols);
        const std::string runner_command =
            shell_quote(kOpenBumbleBeeRawShareToCkksFixed) +
            " --shape=" + shell_quote(shape) +
            " --input-share0=" + shell_quote(in0.string()) +
            " --input-share1=" + shell_quote(in1.string()) +
            " --output-share0=" + shell_quote(out0.string()) +
            " --output-share1=" + shell_quote(out1.string()) +
            " --bridge-ell=" + shell_quote(std::to_string(bridge_ell));
        const std::string command =
            "/bin/bash -lc " +
            shell_quote(
                "set -o pipefail; cd " + shell_quote(kOpenBumbleBeeRoot) +
                " && " + runner_command + " 2>&1 | tee " +
                shell_quote(log.string()));

        const auto start = std::chrono::steady_clock::now();
        const int status = std::system(command.c_str());
        result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
        if (status != 0) {
            throw std::runtime_error(
                "OpenBumbleBee/Cheetah raw-share bridge failed with status " +
                std::to_string(status));
        }
        result.comm_bytes = parse_openbumblebee_link_total_bytes(read_text_file(log));
        const std::vector<std::uint64_t> raw0 = read_u64_binary_file(out0, count);
        const std::vector<std::uint64_t> raw1 = read_u64_binary_file(out1, count);
        for (std::size_t i = 0; i < count; ++i) {
            result.p0[i] = static_cast<std::int64_t>(raw0[i]);
            result.p1[i] = static_cast<std::int64_t>(raw1[i]);
        }
        std::filesystem::remove_all(work_dir);
    } catch (...) {
        std::filesystem::remove_all(work_dir);
        throw;
    }

    std::cout << label << " raw FM64->small signed shares: ell=" << bridge_ell
              << ", used OpenBumbleBee/Cheetah batched compare + Ferret COT "
              << "exact B2A, comm=" << result.comm_bytes << " bytes.\n";
    return result;
}

MpcMatrixShares make_transposed_ckks_ready_matrix_shares_secure(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    const char* label) {
    if (p0.rows != kSequenceLength || p0.cols != kHiddenSize) {
        throw std::invalid_argument(
            std::string(label) + " raw-share bridge expects 128x1024 LayerNorm output");
    }
    const auto fixed = signed_raw_fm64_to_small_ring_shares_secure(
        p0, p1, kLayerNormRlweBridgeEll, label);

    MpcMatrixShares shares;
    shares.p0.assign(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    shares.p1.assign(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    const long double fixed_scale = std::ldexp(1.0L, p0.scale);
    for (std::size_t token = 0; token < p0.rows; ++token) {
        for (std::size_t feature = 0; feature < p0.cols; ++feature) {
            const std::size_t index = token * p0.cols + feature;
            shares.p0[feature][token] =
                static_cast<double>(static_cast<long double>(fixed.p0[index]) /
                                    fixed_scale);
            shares.p1[feature][token] =
                static_cast<double>(static_cast<long double>(fixed.p1[index]) /
                                    fixed_scale);
        }
    }
    shares.comm_bytes = fixed.comm_bytes;
    shares.wall_ms = fixed.wall_ms;
    return shares;
}

MpcMatrixShares make_ckks_ready_matrix_shares_cheetah_batched(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    int bridge_ell,
    const char* label) {
    if (p0.rows != rows || p0.cols != cols) {
        throw std::invalid_argument(
            std::string(label) + " raw-share bridge shape mismatch");
    }
    const auto fixed = signed_raw_fm64_to_small_ring_shares_cheetah_batched(
        p0, p1, bridge_ell, label);

    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    const long double fixed_scale = std::ldexp(1.0L, p0.scale);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::size_t index = row * cols + col;
            shares.p0[row][col] =
                static_cast<double>(static_cast<long double>(fixed.p0[index]) /
                                    fixed_scale);
            shares.p1[row][col] =
                static_cast<double>(static_cast<long double>(fixed.p1[index]) /
                                    fixed_scale);
        }
    }
    shares.comm_bytes = fixed.comm_bytes;
    shares.wall_ms = fixed.wall_ms;
    return shares;
}

CkksReadyFixedMatrixShares make_ckks_ready_fixed_matrix_shares_cheetah_batched(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    int bridge_ell,
    const char* label) {
    if (p0.rows != rows || p0.cols != cols) {
        throw std::invalid_argument(
            std::string(label) + " raw-share bridge shape mismatch");
    }

    CkksReadyFixedMatrixShares result;
    result.rows = rows;
    result.cols = cols;
    result.fixed_scale_bits = p0.scale;
    result.fixed_shares =
        signed_raw_fm64_to_small_ring_shares_cheetah_batched(
            p0, p1, bridge_ell, label);

    result.real_shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    result.real_shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    const long double fixed_scale = std::ldexp(1.0L, p0.scale);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::size_t index = row * cols + col;
            result.real_shares.p0[row][col] =
                static_cast<double>(
                    static_cast<long double>(result.fixed_shares.p0[index]) /
                    fixed_scale);
            result.real_shares.p1[row][col] =
                static_cast<double>(
                    static_cast<long double>(result.fixed_shares.p1[index]) /
                    fixed_scale);
        }
    }
    result.real_shares.comm_bytes = result.fixed_shares.comm_bytes;
    result.real_shares.wall_ms = result.fixed_shares.wall_ms;
    return result;
}

MpcMatrixShares make_ckks_ready_matrix_shares_secure(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    int bridge_ell,
    const char* label) {
    if (p0.rows != rows || p0.cols != cols) {
        throw std::invalid_argument(
            std::string(label) + " raw-share bridge shape mismatch");
    }
    const auto fixed = signed_raw_fm64_to_small_ring_shares_secure(
        p0, p1, bridge_ell, label);

    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    const long double fixed_scale = std::ldexp(1.0L, p0.scale);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::size_t index = row * cols + col;
            shares.p0[row][col] =
                static_cast<double>(static_cast<long double>(fixed.p0[index]) /
                                    fixed_scale);
            shares.p1[row][col] =
                static_cast<double>(static_cast<long double>(fixed.p1[index]) /
                                    fixed_scale);
        }
    }
    shares.comm_bytes = fixed.comm_bytes;
    shares.wall_ms = fixed.wall_ms;
    return shares;
}

HostMatrix make_layernorm_reference_transposed(
    const HostMatrix& residual_transposed,
    const std::vector<double>& gamma,
    const std::vector<double>& beta,
    double epsilon) {
    if (ckks_matrix::row_count(residual_transposed) != kHiddenSize ||
        ckks_matrix::col_count(residual_transposed) != kSequenceLength ||
        gamma.size() != kHiddenSize || beta.size() != kHiddenSize) {
        throw std::invalid_argument("LayerNorm reference shape mismatch");
    }

    HostMatrix output(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    for (std::size_t token = 0; token < kSequenceLength; ++token) {
        long double mean = 0.0L;
        for (std::size_t feature = 0; feature < kHiddenSize; ++feature) {
            mean += residual_transposed[feature][token];
        }
        mean /= static_cast<long double>(kHiddenSize);

        long double variance = 0.0L;
        for (std::size_t feature = 0; feature < kHiddenSize; ++feature) {
            const long double centered =
                static_cast<long double>(residual_transposed[feature][token]) - mean;
            variance += centered * centered;
        }
        variance /= static_cast<long double>(kHiddenSize);
        const long double inv_std =
            1.0L / std::sqrt(variance + static_cast<long double>(epsilon));

        for (std::size_t feature = 0; feature < kHiddenSize; ++feature) {
            const long double centered =
                static_cast<long double>(residual_transposed[feature][token]) - mean;
            output[feature][token] = static_cast<double>(
                centered * inv_std * static_cast<long double>(gamma[feature]) +
                static_cast<long double>(beta[feature]));
        }
    }
    return output;
}

std::vector<double> make_layernorm_scale_vector() {
    const HostMatrix jitter = make_deterministic_matrix(
        1, kHiddenSize, 0x1A7E1201ULL, 0.02);
    std::vector<double> gamma(kHiddenSize, 1.0);
    for (std::size_t i = 0; i < kHiddenSize; ++i) {
        gamma[i] += jitter[0][i];
    }
    return gamma;
}

std::vector<double> make_layernorm_bias_vector() {
    return make_deterministic_matrix(1, kHiddenSize, 0x1A7E1202ULL, 0.02).front();
}

double gelu_tanh_reference_value(double x) {
    return 0.5 * x *
           (1.0 + std::tanh(std::sqrt(2.0 / M_PI) *
                            (x + 0.044715 * x * x * x)));
}

HostMatrix make_gelu_reference_matrix(const HostMatrix& input) {
    HostMatrix output = input;
    for (auto& row : output) {
        for (double& value : row) {
            value = gelu_tanh_reference_value(value);
        }
    }
    return output;
}

std::uint64_t ciphertext_columns_wire_bytes(const std::vector<seal::Ciphertext>& columns) {
    std::uint64_t total = 0;
    for (const auto& column : columns) {
        total += static_cast<std::uint64_t>(
            column.save_size(seal::compr_mode_type::none));
    }
    return total;
}

HostMatrix combine_matrix_shares(const MpcMatrixShares& shares) {
    if (ckks_matrix::row_count(shares.p0) != ckks_matrix::row_count(shares.p1) ||
        ckks_matrix::col_count(shares.p0) != ckks_matrix::col_count(shares.p1)) {
        throw std::invalid_argument("matrix share shape mismatch");
    }
    HostMatrix combined = shares.p0;
    for (std::size_t row = 0; row < combined.size(); ++row) {
        for (std::size_t col = 0; col < combined[row].size(); ++col) {
            combined[row][col] += shares.p1[row][col];
        }
    }
    return combined;
}

HostMatrix decrypt_coeff_rlwe_matrix(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext) {
    if (ciphertexts.empty()) {
        throw std::invalid_argument("coefficient RLWE decode needs ciphertexts");
    }
    HostMatrix decoded(rows, std::vector<double>(cols, 0.0));
    seal::Decryptor decryptor(context, secret_key);
    for (std::size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        const seal::Ciphertext& ct = ciphertexts[strip];
        const auto parms_id = ct.parms_id();
        const auto data = context.get_context_data(parms_id);
        if (!data) {
            throw std::invalid_argument("invalid parms_id in coefficient RLWE decode");
        }
        const std::size_t ring_degree = data->parms().poly_modulus_degree();
        const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
        if (moduli.empty()) {
            throw std::invalid_argument("coefficient RLWE decode saw empty modulus chain");
        }
        seal::Plaintext plain;
        decryptor.decrypt(ct, plain);
        std::vector<std::uint64_t> coeffs(plain.data(),
                                          plain.data() + plain.coeff_count());
        ckks_matrix::transform_poly_from_ntt_inplace(context, parms_id, coeffs.data());
        const std::uint64_t modulus = moduli.front();
        const double scale = ct.scale();
        for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
            const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ciphertext + row_in_strip;
                if (coeff_index >= ring_degree) {
                    throw std::invalid_argument("coefficient RLWE decode index exceeds ring");
                }
                decoded[row][col] =
                    static_cast<double>(
                        ckks_matrix::centered_from_mod(coeffs[coeff_index], modulus)) /
                    scale;
            }
        }
    }
    return decoded;
}

void print_pipeline_metric(const char* label,
                           double wall_ms,
                           std::uint64_t comm_bytes,
                           double mse,
                           double max_abs_error) {
    std::cout << std::fixed << std::setprecision(6)
              << "pipeline_stage " << label
              << ": time_s=" << (wall_ms / 1000.0)
              << ", comm_MB=" << (static_cast<double>(comm_bytes) / (1000.0 * 1000.0))
              << std::scientific << std::setprecision(6)
              << ", mse=" << mse
              << ", max_abs_error=" << max_abs_error
              << std::defaultfloat << "\n";
    if (!g_emit_offline_online_breakdown) {
        return;
    }
    std::cout << std::fixed << std::setprecision(6)
              << "pipeline_stage_phase " << label
              << ": offline_time_s=0.000000"
              << ", offline_comm_MB=0.000000"
              << ", online_time_s=" << (wall_ms / 1000.0)
              << ", online_comm_MB="
              << (static_cast<double>(comm_bytes) / (1000.0 * 1000.0))
              << ", total_time_s=" << (wall_ms / 1000.0)
              << ", total_comm_MB="
              << (static_cast<double>(comm_bytes) / (1000.0 * 1000.0))
              << ", preprocessed_comm_MB=0.000000"
              << std::defaultfloat << "\n";
}

void print_pipeline_metric(const char* label,
                           double wall_ms,
                           std::uint64_t comm_bytes,
                           double mse,
                           double max_abs_error,
                           const OfflineOnlineProfile& phase) {
    const std::uint64_t reported_comm_bytes = phase.online_comm_bytes;
    std::cout << std::fixed << std::setprecision(6)
              << "pipeline_stage " << label
              << ": time_s=" << (wall_ms / 1000.0)
              << ", comm_MB=" << (static_cast<double>(reported_comm_bytes) / (1000.0 * 1000.0))
              << std::scientific << std::setprecision(6)
              << ", mse=" << mse
              << ", max_abs_error=" << max_abs_error
              << std::defaultfloat << "\n";
    if (!g_emit_offline_online_breakdown) {
        return;
    }
    std::cout << std::fixed << std::setprecision(6)
              << "pipeline_stage_phase " << label
              << ": offline_time_s=" << (phase.offline_ms / 1000.0)
              << ", offline_comm_MB="
              << (static_cast<double>(phase.offline_comm_bytes) / (1000.0 * 1000.0))
              << ", online_time_s=" << (phase.online_ms / 1000.0)
              << ", online_comm_MB="
              << (static_cast<double>(phase.online_comm_bytes) / (1000.0 * 1000.0))
              << ", total_time_s=" << (wall_ms / 1000.0)
              << ", total_comm_MB="
              << (static_cast<double>(comm_bytes) / (1000.0 * 1000.0))
              << ", preprocessed_comm_MB="
              << (static_cast<double>(phase.offline_comm_bytes) / (1000.0 * 1000.0))
              << std::defaultfloat << "\n";
    if (phase.has_spu_runtime_profile) {
        std::cout << std::fixed << std::setprecision(6)
                  << "spu_runtime_phase " << label
                  << ": input_s=" << (phase.spu_input_ms / 1000.0)
                  << ", execution_s=" << (phase.spu_execution_ms / 1000.0)
                  << ", output_s=" << (phase.spu_output_ms / 1000.0)
                  << ", total_s=" << (phase.spu_total_ms / 1000.0)
                  << std::defaultfloat << "\n";
    }
}

OfflineOnlineProfile phase_from_mpc_matrix_shares(const MpcMatrixShares& shares) {
    OfflineOnlineProfile phase;
    phase.offline_ms = shares.offline_ms;
    phase.online_ms = shares.online_ms;
    phase.offline_comm_bytes = shares.offline_comm_bytes;
    phase.online_comm_bytes = shares.online_comm_bytes;
    return phase;
}

ErrorStats compare_attention_output_selected_queries(
    const HostMatrix& actual,
    const HostMatrix& expected,
    std::size_t rows_to_eval) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    if (ckks_matrix::row_count(actual) != kHiddenSize ||
        ckks_matrix::col_count(actual) != kSequenceLength ||
        ckks_matrix::row_count(expected) != kHiddenSize ||
        ckks_matrix::col_count(expected) != kSequenceLength) {
        throw std::invalid_argument("attention output comparison shape mismatch");
    }

    ErrorStats stats;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        const std::size_t head_base = head * kHeadDimForQk;
        for (std::size_t feature = 0; feature < kHeadDimForQk; ++feature) {
            const std::size_t row = head_base + feature;
            const double diff = actual[row][query] - expected[row][query];
            const double error = std::abs(diff);
            squared_sum += static_cast<long double>(error) *
                           static_cast<long double>(error);
            ++count;
            if (error > stats.max_abs_error) {
                stats.max_abs_error = error;
                stats.worst_row = row;
                stats.worst_col = query;
                stats.worst_actual = actual[row][query];
                stats.worst_expected = expected[row][query];
            }
        }
    }
    stats.mse = count == 0
        ? 0.0
        : static_cast<double>(squared_sum / static_cast<long double>(count));
    return stats;
}

HostMatrix attention_value_reference_from_softmax(
    const HostMatrix& v_transposed,
    const std::vector<HostMatrix>& softmax_scores,
    std::size_t rows_to_eval) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    if (ckks_matrix::row_count(v_transposed) != kHiddenSize ||
        ckks_matrix::col_count(v_transposed) != kSequenceLength ||
        softmax_scores.size() != kNumHeadsForQk) {
        throw std::invalid_argument("attention value reference shape mismatch");
    }

    HostMatrix output(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        const std::size_t head_base = head * kHeadDimForQk;
        for (std::size_t feature = 0; feature < kHeadDimForQk; ++feature) {
            double sum = 0.0;
            for (std::size_t key = 0; key < kSequenceLength; ++key) {
                sum += v_transposed[head_base + feature][key] *
                       softmax_scores[head][key][query];
            }
            output[head_base + feature][query] = sum;
        }
    }
    return output;
}

MpcQkScoreShares make_sinc_ready_softmax_shares_for_test(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::uint64_t seed) {
    const std::vector<HostMatrix> opened =
        open_softmax_payloads_to_transposed_scores(p0, p1);
    MpcQkScoreShares shares;
    shares.p0.assign(
        kNumHeadsForQk,
        HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    shares.p1.assign(
        kNumHeadsForQk,
        HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    for (std::size_t softmax_row = 0; softmax_row < p0.rows; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < p0.cols; ++key) {
            const std::uint64_t raw = splitmix64(seed);
            const double unit = static_cast<double>(raw >> 11) *
                                (1.0 / 9007199254740992.0);
            const double mask = (2.0 * unit - 1.0) * 0.25;
            shares.p1[head][key][query] = mask;
            shares.p0[head][key][query] = opened[head][key][query] - mask;
        }
    }
    return shares;
}

MpcQkScoreShares make_sinc_ready_softmax_shares_secure(
    const FixedSharePayload& p0,
    const FixedSharePayload& p1) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.signed_value != p1.signed_value) {
        throw std::invalid_argument("softmax raw-share payload mismatch");
    }
    if (p0.rows > kNumHeadsForQk * kSequenceLength || p0.cols != kSequenceLength) {
        throw std::invalid_argument("softmax raw-share to SinC bridge expects full attention rows");
    }
    if (p0.scale != kSoftmaxScaleBits || p0.signed_value) {
        throw std::invalid_argument("softmax raw-share to SinC bridge expects unsigned f=18 output");
    }
    if (p0.data.empty()) {
        return {};
    }

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
    const std::size_t count = p0.data.size();
    const std::uint64_t bridge_mask = fixed_ring_mask(kSoftmaxSincBridgeEll);
    const std::int64_t bridge_modulus =
        static_cast<std::int64_t>(1ULL << kSoftmaxSincBridgeEll);
    std::vector<std::int64_t> p0_signed(count, 0);
    std::vector<std::int64_t> p1_signed(count, 0);
    std::uint64_t comm0 = 0;
    std::uint64_t comm1 = 0;
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;
    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);

    auto party_worker = [&](int party,
                            const std::vector<std::uint64_t>& raw_share,
                            std::vector<std::int64_t>& signed_share,
                            std::uint64_t& comm_out,
                            std::exception_ptr& eptr) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            sci::OTPack& otpack = *party_runtime.otpack;
            const std::uint64_t comm_start = iopack.get_comm();

            std::vector<std::uint64_t> reduced(count, 0);
            std::vector<std::uint8_t> msb_share(count, 0);
            std::vector<std::uint8_t> wrap_xor_share(count, 0);
            for (std::size_t i = 0; i < count; ++i) {
                reduced[i] = raw_share[i] & bridge_mask;
            }

            XTProtocol xt(party, &iopack, &otpack);
            xt.aux->MSB_to_Wrap(reduced.data(), msb_share.data(),
                                wrap_xor_share.data(),
                                static_cast<int32_t>(count),
                                kSoftmaxSincBridgeEll);

            BumbleBeeStyleBitB2A b2a(party, otpack);
            const std::vector<std::int64_t> wrap_share =
                b2a.exact_single_bit(wrap_xor_share);
            for (std::size_t i = 0; i < count; ++i) {
                signed_share[i] = static_cast<std::int64_t>(reduced[i]) -
                                  wrap_share[i] * bridge_modulus;
            }

            comm_out = iopack.get_comm() - comm_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    const auto start = std::chrono::steady_clock::now();
    std::thread p0_thread(party_worker, sci::ALICE, std::cref(p0.data),
                          std::ref(p0_signed), std::ref(comm0), std::ref(eptr0));
    std::thread p1_thread(party_worker, sci::BOB, std::cref(p1.data),
                          std::ref(p1_signed), std::ref(comm1), std::ref(eptr1));
    p0_thread.join();
    p1_thread.join();
    if (eptr0) {
        std::rethrow_exception(eptr0);
    }
    if (eptr1) {
        std::rethrow_exception(eptr1);
    }

    MpcQkScoreShares shares;
    shares.p0.assign(
        kNumHeadsForQk,
        HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    shares.p1.assign(
        kNumHeadsForQk,
        HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    const long double fixed_scale = std::ldexp(1.0L, p0.scale);
    for (std::size_t softmax_row = 0; softmax_row < p0.rows; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < p0.cols; ++key) {
            const std::size_t index = softmax_row * p0.cols + key;
            shares.p0[head][key][query] =
                static_cast<double>(static_cast<long double>(p0_signed[index]) /
                                    fixed_scale);
            shares.p1[head][key][query] =
                static_cast<double>(static_cast<long double>(p1_signed[index]) /
                                    fixed_scale);
        }
    }

    shares.bridge_comm_bytes = comm0 + comm1;
    shares.bridge_wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    std::cout << "Softmax raw-share->SinC bridge: reduced FM64 shares to a "
              << kSoftmaxSincBridgeEll
              << "-bit ring, used SCI MSB_to_Wrap plus BumbleBee-style OT B2A "
              << "to remove wrap without opening, comm="
              << shares.bridge_comm_bytes << " bytes.\n";
    return shares;
#else
    throw std::runtime_error(
        "secure softmax raw-share to SinC bridge requires EzPC/SCI support");
#endif
}

void make_attention_value_complex_block_batches(
    const HostMatrix& v_transposed,
    const std::vector<HostMatrix>& softmax_scores,
    std::vector<ComplexMatrix>& left_complex,
    std::vector<ComplexMatrix>& right_complex) {
    if (ckks_matrix::row_count(v_transposed) != kHiddenSize ||
        ckks_matrix::col_count(v_transposed) != kSequenceLength ||
        softmax_scores.size() != kNumHeadsForQk) {
        throw std::invalid_argument("attention-value block input shape mismatch");
    }
    left_complex.clear();
    right_complex.clear();
    left_complex.reserve(kNumHeadsForQk * 2);
    right_complex.reserve(kNumHeadsForQk * 2);

    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        const std::size_t head_base = head * kHeadDimForQk;
        for (std::size_t key_block = 0; key_block < 2; ++key_block) {
            HostMatrix v_block(kBlockDimForQk,
                               std::vector<double>(kBlockDimForQk, 0.0));
            HostMatrix softmax_q0(kBlockDimForQk,
                                  std::vector<double>(kBlockDimForQk, 0.0));
            HostMatrix softmax_q1(kBlockDimForQk,
                                  std::vector<double>(kBlockDimForQk, 0.0));
            for (std::size_t feature = 0; feature < kBlockDimForQk; ++feature) {
                for (std::size_t key = 0; key < kBlockDimForQk; ++key) {
                    const std::size_t global_key = key_block * kBlockDimForQk + key;
                    v_block[feature][key] =
                        v_transposed[head_base + feature][global_key];
                    softmax_q0[key][feature] =
                        softmax_scores[head][global_key][feature];
                    softmax_q1[key][feature] =
                        softmax_scores[head][global_key][kBlockDimForQk + feature];
                }
            }
            left_complex.push_back(real_block_to_complex(v_block));
            right_complex.push_back(combine_real_imag_blocks(softmax_q0, softmax_q1));
        }
    }
}

HostMatrix reassemble_attention_value_from_complex_products(
    const std::vector<ComplexMatrix>& complex_blocks) {
    if (complex_blocks.size() != kNumHeadsForQk * 2) {
        throw std::invalid_argument("attention-value complex block count mismatch");
    }
    HostMatrix output(kHiddenSize, std::vector<double>(kSequenceLength, 0.0));
    for (std::size_t head = 0; head < kNumHeadsForQk; ++head) {
        const std::size_t head_base = head * kHeadDimForQk;
        for (std::size_t key_block = 0; key_block < 2; ++key_block) {
            const ComplexMatrix& block = complex_blocks[head * 2 + key_block];
            if (complex_row_count(block) != kBlockDimForQk ||
                complex_col_count(block) != kBlockDimForQk) {
                throw std::invalid_argument("attention-value decoded block shape mismatch");
            }
            for (std::size_t feature = 0; feature < kBlockDimForQk; ++feature) {
                for (std::size_t query = 0; query < kBlockDimForQk; ++query) {
                    output[head_base + feature][query] +=
                        block[feature][query].real();
                    output[head_base + feature][kBlockDimForQk + query] +=
                        block[feature][query].imag();
                }
            }
        }
    }
    return output;
}

MpcMatrixShares attention_value_shares_from_complex_sinc_shares(
    const MpcComplexSincShares& complex_shares) {
    MpcMatrixShares shares;
    shares.p0 = reassemble_attention_value_from_complex_products(complex_shares.p0);
    shares.p1 = reassemble_attention_value_from_complex_products(complex_shares.p1);
    shares.comm_bytes = complex_shares.comm_bytes;
    shares.wall_ms = complex_shares.wall_ms;
    return shares;
}

MpcMatrixShares add_matrix_shares(
    const MpcMatrixShares& lhs,
    const MpcMatrixShares& rhs) {
    if (ckks_matrix::row_count(lhs.p0) != ckks_matrix::row_count(rhs.p0) ||
        ckks_matrix::col_count(lhs.p0) != ckks_matrix::col_count(rhs.p0) ||
        ckks_matrix::row_count(lhs.p1) != ckks_matrix::row_count(rhs.p1) ||
        ckks_matrix::col_count(lhs.p1) != ckks_matrix::col_count(rhs.p1) ||
        ckks_matrix::row_count(lhs.p0) != ckks_matrix::row_count(lhs.p1) ||
        ckks_matrix::col_count(lhs.p0) != ckks_matrix::col_count(lhs.p1)) {
        throw std::invalid_argument("MPC matrix add shape mismatch");
    }
    MpcMatrixShares result;
    result.p0 = lhs.p0;
    result.p1 = lhs.p1;
    for (std::size_t row = 0; row < result.p0.size(); ++row) {
        for (std::size_t col = 0; col < result.p0[row].size(); ++col) {
            result.p0[row][col] += rhs.p0[row][col];
            result.p1[row][col] += rhs.p1[row][col];
        }
    }
    result.comm_bytes = lhs.comm_bytes + rhs.comm_bytes;
    result.wall_ms = 0.0;
    return result;
}

struct MpcToCoeffRlweResult {
    std::vector<seal::Ciphertext> ciphertexts;
    std::uint64_t comm_bytes = 0;
    OfflineOnlineProfile phase_profile;
    double wall_ms = 0.0;
};

std::uint64_t sample_modulus_value(std::mt19937_64& rng,
                                   std::uint64_t modulus) {
    const __uint128_t wide =
        (static_cast<__uint128_t>(rng()) << 64) ^ static_cast<__uint128_t>(rng());
    return static_cast<std::uint64_t>(wide % static_cast<__uint128_t>(modulus));
}

std::uint64_t ntt_plain_correction_wire_bytes(std::size_t moduli_count,
                                              std::size_t ring_degree) {
    return static_cast<std::uint64_t>(moduli_count * ring_degree *
                                      sizeof(std::uint64_t));
}

std::uint64_t deterministic_bridge_seed(const char* label,
                                        std::size_t rows,
                                        std::size_t cols,
                                        std::size_t rows_per_ciphertext) {
    std::uint64_t seed = 0xC0EFFEE1234ABCDULL;
    const std::string text = label == nullptr ? std::string{} : std::string(label);
    for (const unsigned char ch : text) {
        seed ^= static_cast<std::uint64_t>(ch) + 0x9e3779b97f4a7c15ULL +
                (seed << 6) + (seed >> 2);
    }
    seed ^= rows + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= cols + 0xbf58476d1ce4e5b9ULL + (seed << 6) + (seed >> 2);
    seed ^= rows_per_ciphertext + 0x94d049bb133111ebULL + (seed << 6) + (seed >> 2);
    return seed;
}

seal::Ciphertext make_direct_p0_ciphertext_for_mpc_to_rlwe(
    const seal::SEALContext& context,
    seal::Encryptor& encryptor,
    seal::parms_id_type parms_id,
    const std::vector<std::uint64_t>& p0_plain_ntt,
    const std::vector<std::uint64_t>& p1_plain_ntt,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree,
    double scale,
    MpcToCoeffRlweResult& result) {
    if (p0_plain_ntt.size() != p1_plain_ntt.size() ||
        p0_plain_ntt.size() != moduli.size() * ring_degree) {
        throw std::invalid_argument("direct MPC->RLWE input size mismatch");
    }

    const auto online_start = std::chrono::steady_clock::now();
    seal::Ciphertext encrypted;
    encryptor.encrypt_zero(parms_id, encrypted);
    encrypted.scale() = scale;
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            encrypted.data(0)[base + i] =
                ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                     p0_plain_ntt[base + i], modulus);
        }
    }
    result.phase_profile.online_comm_bytes += static_cast<std::uint64_t>(
        encrypted.save_size(seal::compr_mode_type::none));

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            encrypted.data(0)[base + i] =
                ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                     p1_plain_ntt[base + i], modulus);
        }
    }
    result.phase_profile.online_ms +=
        elapsed_ms_between(online_start, std::chrono::steady_clock::now());
    return encrypted;
}

MpcToCoeffRlweResult encrypt_coeff_matrix_from_mpc_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const MpcMatrixShares& shares,
    std::size_t rows_per_ciphertext,
    long double scale,
    const char* label) {
    if (ckks_matrix::row_count(shares.p0) != ckks_matrix::row_count(shares.p1) ||
        ckks_matrix::col_count(shares.p0) != ckks_matrix::col_count(shares.p1)) {
        throw std::invalid_argument("MPC->RLWE matrix share shape mismatch");
    }
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("MPC->RLWE matrix cannot be empty");
    }

    const auto start = std::chrono::steady_clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for MPC->RLWE conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for MPC->RLWE coefficient packing");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("MPC->RLWE conversion saw empty modulus chain");
    }

    seal::Encryptor encryptor(context, public_key);
    const std::size_t strip_count = (rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    MpcToCoeffRlweResult result;
    result.ciphertexts.reserve(strip_count);

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t r = 0; r < rows_per_ciphertext; ++r) {
                const std::size_t row = strip * rows_per_ciphertext + r;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ciphertext + r;
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(shares.p0[row][col], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(shares.p1[row][col], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());

        seal::Ciphertext encrypted = make_direct_p0_ciphertext_for_mpc_to_rlwe(
            context, encryptor, parms_id, p0_plain_ntt, p1_plain_ntt, moduli,
            ring_degree, static_cast<double>(scale), result);
        result.ciphertexts.push_back(std::move(encrypted));
    }

    transfer_localhost_payload_bytes(result.phase_profile.online_comm_bytes, label,
                                     "P0->P1 coefficient-RLWE ciphertext shares");

    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    result.phase_profile.online_ms = std::max(
        0.0, result.wall_ms - result.phase_profile.offline_ms);
    result.comm_bytes = result.phase_profile.offline_comm_bytes +
                        result.phase_profile.online_comm_bytes;
    if (g_emit_offline_online_breakdown) {
        std::cout << label << " MPC->coefficient-RLWE direct comm: offline_enc_mask="
                  << result.phase_profile.offline_comm_bytes
                  << " bytes, online_p0_ciphertexts="
                  << result.phase_profile.online_comm_bytes
                  << " bytes, total=" << result.comm_bytes << " bytes.\n";
        std::cout << label << " secure MPC->coefficient-RLWE: both parties locally encode/R2F; "
                  << "P0 sends Enc([[tmp]]_0^q), then P1 adds [[tmp]]_1^q.\n";
    }
    return result;
}

int exact_power_of_two_scale_bits(long double scale, const char* label) {
    if (!(scale > 0.0L)) {
        throw std::invalid_argument(std::string(label) + " scale must be positive");
    }
    const int bits =
        static_cast<int>(std::llround(std::log2(static_cast<double>(scale))));
    const long double expected = std::ldexp(1.0L, bits);
    const long double rel_error = std::abs((scale - expected) / expected);
    if (rel_error > 1e-9L) {
        throw std::invalid_argument(
            std::string(label) + " direct fixed-share encoder expects a power-of-two scale");
    }
    return bits;
}

std::uint64_t encode_signed_fixed_share_to_mod(std::int64_t fixed_share,
                                               int scale_shift_bits,
                                               std::uint64_t modulus) {
    if (scale_shift_bits < 0 || scale_shift_bits > 90) {
        throw std::invalid_argument("unsupported fixed-share CKKS scale shift");
    }
    const bool negative = fixed_share < 0;
    __int128 magnitude = static_cast<__int128>(fixed_share);
    if (negative) {
        magnitude = -magnitude;
    }
    magnitude <<= scale_shift_bits;
    const __int128 mod = static_cast<__int128>(modulus);
    __int128 residue = magnitude % mod;
    if (negative && residue != 0) {
        residue = mod - residue;
    }
    return static_cast<std::uint64_t>(residue);
}

MpcToCoeffRlweResult encrypt_coeff_matrix_from_signed_fixed_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const SignedFixedShareVectors& shares,
    std::size_t rows,
    std::size_t cols,
    int fixed_scale_bits,
    std::size_t rows_per_ciphertext,
    long double ckks_scale,
    const char* label) {
    const std::size_t expected_values = rows * cols;
    if (shares.p0.size() != expected_values || shares.p1.size() != expected_values) {
        throw std::invalid_argument("fixed-share MPC->RLWE shape mismatch");
    }
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("fixed-share MPC->RLWE matrix cannot be empty");
    }
    const int ckks_scale_bits = exact_power_of_two_scale_bits(ckks_scale, label);
    const int scale_shift_bits = ckks_scale_bits - fixed_scale_bits;
    if (scale_shift_bits < 0) {
        throw std::invalid_argument(
            "fixed-share MPC->RLWE requires CKKS scale >= fixed-point scale");
    }

    const auto start = std::chrono::steady_clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for fixed-share MPC->RLWE conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * cols > ring_degree) {
        throw std::invalid_argument(
            "invalid rows_per_ciphertext for fixed-share coefficient packing");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("fixed-share MPC->RLWE saw empty modulus chain");
    }

    seal::Encryptor encryptor(context, public_key);
    const std::size_t strip_count =
        (rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    MpcToCoeffRlweResult result;
    result.ciphertexts.reserve(strip_count);

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t r = 0; r < rows_per_ciphertext; ++r) {
                const std::size_t row = strip * rows_per_ciphertext + r;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ciphertext + r;
                    const std::size_t value_index = row * cols + col;
                    p0_plain_ntt[base + coeff_index] =
                        encode_signed_fixed_share_to_mod(
                            shares.p0[value_index], scale_shift_bits, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        encode_signed_fixed_share_to_mod(
                            shares.p1[value_index], scale_shift_bits, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p1_plain_ntt.data());

        seal::Ciphertext encrypted;
        encryptor.encrypt_zero(parms_id, encrypted);
        encrypted.scale() = static_cast<double>(ckks_scale);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                         p0_plain_ntt[base + i], modulus);
            }
        }
        result.comm_bytes += static_cast<std::uint64_t>(
            encrypted.save_size(seal::compr_mode_type::none));
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i],
                                         p1_plain_ntt[base + i], modulus);
            }
        }
        result.ciphertexts.push_back(std::move(encrypted));
    }

    transfer_localhost_payload_bytes(result.comm_bytes, label,
                                     "P0->P1 fixed-share coefficient-RLWE ciphertexts");

    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    std::cout << label << " fixed-share->coefficient-RLWE comm: p0_ciphertexts="
              << result.comm_bytes << " bytes.\n";
    std::cout << label << " secure fixed-share->coefficient-RLWE: integer FM"
              << fixed_scale_bits << " shares were encoded directly modulo the CKKS "
              << "coefficient primes, avoiding large double share materialization.\n";
    return result;
}

struct FieldShareVectors {
    std::vector<std::uint64_t> p0;
    std::vector<std::uint64_t> p1;
    std::uint64_t comm_bytes = 0;
    double wall_ms = 0.0;
};

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
FieldShareVectors ring_to_field_shares_with_ezpc_sci(
    const std::vector<std::uint64_t>& p0_ring,
    const std::vector<std::uint64_t>& p1_ring,
    std::uint64_t modulus,
    int bitwidth,
    int s_in,
    int s_out,
    bool signed_input,
    const char* label) {
    if (p0_ring.size() != p1_ring.size()) {
        throw std::invalid_argument("SCI ring-to-field share size mismatch");
    }
    if (bitwidth <= 0 || bitwidth >= 64 || s_in < 0 || s_out < 0) {
        throw std::invalid_argument("SCI ring-to-field got invalid fixed-point parameters");
    }
    const int scale_shift = s_out - s_in;
    if (scale_shift < 0 || bitwidth + scale_shift >= 64) {
        throw std::invalid_argument(
            "SCI ring-to-field bridge currently expects CKKS scale >= input scale and below 64-bit widened ring");
    }

    FieldShareVectors result;
    const std::size_t count = p0_ring.size();
    result.p0.assign(count, 0);
    result.p1.assign(count, 0);
    if (count == 0) {
        return result;
    }

    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;
    std::uint64_t comm0 = 0;
    std::uint64_t comm1 = 0;

    auto party_worker = [&](int party,
                            const std::vector<std::uint64_t>& ring_share,
                            std::vector<std::uint64_t>& field_share,
                            std::uint64_t& comm_out,
                            std::exception_ptr& eptr) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            FPMath& fpmath = *party_runtime.fpmath;
            const std::uint64_t comm_start = iopack.get_comm();

            std::vector<std::uint64_t> mutable_share = ring_share;
            FixArray input = fpmath.fix->input(
                party, static_cast<int>(count), mutable_share.data(),
                signed_input, bitwidth, s_in);
            FixArray output = input;
            if (scale_shift > 0) {
                const std::uint64_t widened_mask = fixed_ring_mask(bitwidth + scale_shift);
                for (int i = 0; i < output.size; ++i) {
                    output.data[i] = (output.data[i] << scale_shift) & widened_mask;
                }
                output.ell = bitwidth + scale_shift;
                output.s = s_out;
            } else {
                output.s = s_out;
            }

            int field_bridge_ell = output.ell + 30;
            if (field_bridge_ell > 64) {
                field_bridge_ell = 64;
            }
            if (output.ell < field_bridge_ell) {
                output = fpmath.fix->extend(output, field_bridge_ell);
            }
            output.s = s_out;

            for (int i = 0; i < output.size; ++i) {
                output.data[i] %= modulus;
            }
            if (party == sci::ALICE) {
                const __uint128_t two_to_k = static_cast<__uint128_t>(1) << field_bridge_ell;
                const std::uint64_t neg_two_to_k = static_cast<std::uint64_t>(
                    (two_to_k * static_cast<__uint128_t>(modulus - 1)) %
                    static_cast<__uint128_t>(modulus));
                for (int i = 0; i < output.size; ++i) {
                    output.data[i] = ckks_matrix::add_mod(output.data[i], neg_two_to_k, modulus);
                }
            }
            std::copy(output.data, output.data + output.size, field_share.begin());
            comm_out = iopack.get_comm() - comm_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    const auto start = std::chrono::steady_clock::now();
    std::thread p0_thread(party_worker, sci::ALICE, std::cref(p0_ring),
                          std::ref(result.p0), std::ref(comm0), std::ref(eptr0));
    std::thread p1_thread(party_worker, sci::BOB, std::cref(p1_ring),
                          std::ref(result.p1), std::ref(comm1), std::ref(eptr1));
    p0_thread.join();
    p1_thread.join();
    if (eptr0) {
        std::rethrow_exception(eptr0);
    }
    if (eptr1) {
        std::rethrow_exception(eptr1);
    }
    result.comm_bytes = comm0 + comm1;
    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    std::cout << label << " EzPC/SCI Ferret COT ring-to-field: converted "
              << count << " ring shares to modulus " << modulus
              << ", bitwidth=" << bitwidth
              << ", scale 2^" << s_in << " -> 2^" << s_out
              << ", signed=" << (signed_input ? "true" : "false")
              << ", comm=" << result.comm_bytes << " bytes.\n";
    return result;
}
#else
FieldShareVectors ring_to_field_shares_with_ezpc_sci(
    const std::vector<std::uint64_t>&,
    const std::vector<std::uint64_t>&,
    std::uint64_t,
    int,
    int,
    int,
    bool,
    const char*) {
    throw std::runtime_error("SCI ring-to-field bridge requires EzPC/SCI support");
}
#endif

FieldShareVectors ring_to_field_shares_probabilistic_local(
    const std::vector<std::uint64_t>& p0_ring,
    const std::vector<std::uint64_t>& p1_ring,
    std::uint64_t modulus,
    int ring_bitwidth,
    const char* label) {
    if (p0_ring.size() != p1_ring.size()) {
        throw std::invalid_argument("local ring-to-field share size mismatch");
    }
    if (ring_bitwidth <= 0 || ring_bitwidth >= 64) {
        throw std::invalid_argument("local ring-to-field expects a 1..63 bit ring");
    }
    const auto start = std::chrono::steady_clock::now();
    const std::size_t count = p0_ring.size();
    const std::uint64_t ring_mask = fixed_ring_mask(ring_bitwidth);
    const __uint128_t two_to_k = static_cast<__uint128_t>(1) << ring_bitwidth;
    const std::uint64_t neg_two_to_k = static_cast<std::uint64_t>(
        (two_to_k * static_cast<__uint128_t>(modulus - 1)) %
        static_cast<__uint128_t>(modulus));

    FieldShareVectors result;
    result.p0.resize(count);
    result.p1.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        result.p0[i] = (p0_ring[i] & ring_mask) % modulus;
        result.p0[i] = ckks_matrix::add_mod(result.p0[i], neg_two_to_k, modulus);
        result.p1[i] = (p1_ring[i] & ring_mask) % modulus;
    }
    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    std::cout << label << " local probabilistic ring-to-field: converted "
              << count << " ring shares to modulus " << modulus
              << ", ring_bitwidth=" << ring_bitwidth
              << ", comm=0 bytes.\n";
    return result;
}

MpcToCoeffRlweResult encrypt_coeff_matrix_from_raw_fm64_shares_ring_to_field(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows,
    std::size_t cols,
    int bridge_ell,
    std::size_t rows_per_ciphertext,
    long double ckks_scale,
    const char* label,
    bool source_token_major_transpose = false) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.signed_value != p1.signed_value) {
        throw std::invalid_argument(std::string(label) + " raw-share payload mismatch");
    }
    const bool shape_matches = source_token_major_transpose
        ? (p0.rows == cols && p0.cols == rows)
        : (p0.rows == rows && p0.cols == cols);
    if (!shape_matches || p0.data.size() != rows * cols) {
        throw std::invalid_argument(std::string(label) + " raw-share shape mismatch");
    }
    if (!p0.signed_value || p0.ell != 64 || bridge_ell <= p0.scale + 1 ||
        bridge_ell >= 63) {
        throw std::invalid_argument(
            std::string(label) + " expects signed FM64 shares and a safe bridge ring");
    }

    const int ckks_scale_bits = exact_power_of_two_scale_bits(ckks_scale, label);
    if (ckks_scale_bits < p0.scale || bridge_ell + (ckks_scale_bits - p0.scale) >= 64) {
        throw std::invalid_argument(
            std::string(label) + " raw-share R2F bridge has unsupported scale widening");
    }

    const auto start = std::chrono::steady_clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for raw-share R2F MPC->RLWE conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for raw-share R2F coefficient packing");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("raw-share R2F MPC->RLWE saw empty modulus chain");
    }

    const std::size_t strip_count = (rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    const std::size_t packed_coeff_count = strip_count * ring_degree;
    const int scale_shift_bits = ckks_scale_bits - p0.scale;
    const int widened_ring_ell = bridge_ell + scale_shift_bits;
    const std::uint64_t bridge_mask = fixed_ring_mask(bridge_ell);
    const std::uint64_t widened_mask = fixed_ring_mask(widened_ring_ell);
    std::vector<std::uint64_t> packed_p0(packed_coeff_count, 0);
    std::vector<std::uint64_t> packed_p1(packed_coeff_count, 0);
    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        const std::size_t strip_base = strip * ring_degree;
        for (std::size_t r = 0; r < rows_per_ciphertext; ++r) {
            const std::size_t row = strip * rows_per_ciphertext + r;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ciphertext + r;
                const std::size_t value_index = source_token_major_transpose
                    ? (col * rows + row)
                    : (row * cols + col);
                packed_p0[strip_base + coeff_index] =
                    ((p0.data[value_index] & bridge_mask) << scale_shift_bits) & widened_mask;
                packed_p1[strip_base + coeff_index] =
                    ((p1.data[value_index] & bridge_mask) << scale_shift_bits) & widened_mask;
            }
        }
    }

    std::vector<FieldShareVectors> field_shares;
    field_shares.reserve(moduli.size());
    std::uint64_t r2f_comm_bytes = 0;
    double r2f_wall_ms = 0.0;
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        FieldShareVectors tower_shares = ring_to_field_shares_probabilistic_local(
            packed_p0, packed_p1, moduli[tower], widened_ring_ell, label);
        r2f_comm_bytes += tower_shares.comm_bytes;
        r2f_wall_ms += tower_shares.wall_ms;
        field_shares.push_back(std::move(tower_shares));
    }

    seal::Encryptor encryptor(context, public_key);
    MpcToCoeffRlweResult result;
    result.ciphertexts.reserve(strip_count);
    result.phase_profile.online_comm_bytes = r2f_comm_bytes;
    result.phase_profile.online_ms = r2f_wall_ms;

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::size_t base = tower * ring_degree;
            const std::size_t strip_base = strip * ring_degree;
            std::copy(field_shares[tower].p0.begin() + strip_base,
                      field_shares[tower].p0.begin() + strip_base + ring_degree,
                      p0_plain_ntt.begin() + base);
            std::copy(field_shares[tower].p1.begin() + strip_base,
                      field_shares[tower].p1.begin() + strip_base + ring_degree,
                      p1_plain_ntt.begin() + base);
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p1_plain_ntt.data());

        seal::Ciphertext encrypted = make_direct_p0_ciphertext_for_mpc_to_rlwe(
            context, encryptor, parms_id, p0_plain_ntt, p1_plain_ntt, moduli,
            ring_degree, static_cast<double>(ckks_scale), result);
        result.ciphertexts.push_back(std::move(encrypted));
    }

    transfer_localhost_payload_bytes(result.phase_profile.online_comm_bytes, label,
                                     "P0->P1 raw-share coefficient-RLWE ciphertexts");

    result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
    result.phase_profile.online_ms = std::max(
        0.0, result.wall_ms - result.phase_profile.offline_ms);
    result.comm_bytes = result.phase_profile.offline_comm_bytes +
                        result.phase_profile.online_comm_bytes;
    if (g_emit_offline_online_breakdown) {
        std::cout << label << " raw-share->coefficient-RLWE via batched R2F + "
                  << "direct P0 encryption: r2f_comm=" << r2f_comm_bytes
                  << " bytes, offline_enc_mask="
                  << result.phase_profile.offline_comm_bytes
                  << " bytes, online_p0_ciphertexts="
                  << result.phase_profile.online_comm_bytes
                  << " bytes, r2f_wall_ms=" << r2f_wall_ms
                  << ", total_comm=" << result.comm_bytes << " bytes.\n";
    }
    return result;
}

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
FixArray truncate_keep_scale(FixOp& fix, const FixArray& x, int shift) {
    if (shift < 0 || shift >= x.ell) {
        throw std::invalid_argument("invalid fixed-point same-scale truncation shift");
    }
    FixArray out(x.party, x.size, x.signed_, x.ell, x.s);
    fix.trunc->truncate(x.size, x.data, out.data, shift, x.ell, x.signed_);
    return out;
}

FixArray approximate_unsigned_truncate_reduce(const FixArray& x, int shift, int out_ell) {
    if (x.signed_) {
        throw std::invalid_argument("approximate product truncation expects unsigned input");
    }
    if (shift < 0 || shift >= x.ell || out_ell <= 0 || out_ell > x.ell) {
        throw std::invalid_argument("invalid approximate product truncation parameters");
    }
    FixArray out(x.party, x.size, false, out_ell, x.s - shift);
    const std::uint64_t mask = out.ell_mask();
    for (int i = 0; i < x.size; ++i) {
        out.data[i] = (x.data[i] >> shift) & mask;
    }
    return out;
}

BoolArray approximate_public_less_than(FixOp& fix, const FixArray& x, double threshold) {
    if (!x.signed_) {
        throw std::invalid_argument("approximate less-than expects signed fixed-point input");
    }
    if (kSoftmaxApproxLessDropBits < 0 || kSoftmaxApproxLessDropBits >= x.ell) {
        throw std::invalid_argument("invalid approximate less-than drop bits");
    }
    const int approx_scale = x.s - kSoftmaxApproxLessDropBits;
    const int dropped_ell = x.ell - kSoftmaxApproxLessDropBits;
    const int approx_ell =
        dropped_ell < kSoftmaxApproxLessEll ? dropped_ell : kSoftmaxApproxLessEll;
    if (approx_scale < 0 || approx_ell <= 1) {
        throw std::invalid_argument("invalid approximate less-than precision");
    }

    const std::uint64_t mask = fixed_ring_mask(approx_ell);
    FixArray approx_x(fix.party, x.size, true, approx_ell, approx_scale);
    for (int i = 0; i < x.size; ++i) {
        approx_x.data[i] = (x.data[i] >> kSoftmaxApproxLessDropBits) & mask;
    }
    const std::uint64_t approx_threshold =
        encode_fixed_to_ring(threshold, approx_ell, approx_scale);
    return fix.LT(approx_x, approx_threshold);
}

FixArray broadcast_rows(FixOp& fix, const FixArray& values, int repeat_count) {
    if (repeat_count <= 0) {
        throw std::invalid_argument("invalid broadcast repeat count");
    }
    FixArray out(fix.party, values.size * repeat_count, values.signed_, values.ell, values.s);
    for (int row = 0; row < values.size; ++row) {
        for (int col = 0; col < repeat_count; ++col) {
            out.data[row * repeat_count + col] = values.data[row];
        }
    }
    return out;
}

FixArray broadcast_rows(FixOp& fix,
                        const FixArray& values,
                        const SoftmaxEvaluationLayout& layout) {
    if (values.size != static_cast<int>(layout.rows)) {
        throw std::invalid_argument("broadcast row count mismatch");
    }
    FixArray out(fix.party, static_cast<int>(layout.active_values),
                 values.signed_, values.ell, values.s);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        const int offset = layout.row_offsets[row];
        const int count = layout.row_lengths[row];
        for (int col = 0; col < count; ++col) {
            out.data[offset + col] = values.data[row];
        }
    }
    return out;
}

std::vector<FixArray> rows_from_flat(FixOp& fix, const FixArray& flat, int rows, int cols) {
    std::vector<FixArray> row_arrays;
    row_arrays.reserve(static_cast<std::size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        FixArray current(fix.party, cols, flat.signed_, flat.ell, flat.s);
        std::memcpy(current.data, flat.data + row * cols, static_cast<std::size_t>(cols) * sizeof(std::uint64_t));
        row_arrays.push_back(std::move(current));
    }
    return row_arrays;
}

FixArray rowwise_max_compact(FixOp& fix,
                             const FixArray& flat,
                             const SoftmaxEvaluationLayout& layout) {
    if (flat.size != static_cast<int>(layout.active_values)) {
        throw std::invalid_argument("compact max input size mismatch");
    }
    std::vector<std::vector<std::uint64_t>> current(layout.rows);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        const int offset = layout.row_offsets[row];
        const int count = layout.row_lengths[row];
        if (count <= 0) {
            throw std::invalid_argument("softmax row has no active entries");
        }
        current[row].assign(flat.data + offset, flat.data + offset + count);
    }

    while (true) {
        std::size_t pair_count = 0;
        for (const auto& row : current) {
            pair_count += row.size() / 2;
        }
        if (pair_count == 0) {
            break;
        }

        FixArray lhs(fix.party, static_cast<int>(pair_count), flat.signed_, flat.ell, flat.s);
        FixArray rhs(fix.party, static_cast<int>(pair_count), flat.signed_, flat.ell, flat.s);
        std::size_t out_index = 0;
        for (const auto& row : current) {
            for (std::size_t i = 0; i + 1 < row.size(); i += 2) {
                lhs.data[out_index] = row[i];
                rhs.data[out_index] = row[i + 1];
                ++out_index;
            }
        }
        BoolArray take_lhs = fix.GT(lhs, rhs);
        FixArray pair_max = fix.if_else(take_lhs, lhs, rhs);

        std::vector<std::vector<std::uint64_t>> next(layout.rows);
        out_index = 0;
        for (std::size_t row_idx = 0; row_idx < current.size(); ++row_idx) {
            const auto& row = current[row_idx];
            next[row_idx].reserve((row.size() + 1) / 2);
            for (std::size_t i = 0; i + 1 < row.size(); i += 2) {
                next[row_idx].push_back(pair_max.data[out_index++]);
            }
            if ((row.size() & 1U) != 0U) {
                next[row_idx].push_back(row.back());
            }
        }
        current.swap(next);
    }

    FixArray out(fix.party, static_cast<int>(layout.rows), flat.signed_, flat.ell, flat.s);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        out.data[row] = current[row].front();
    }
    return out;
}

FixArray rowwise_sum_compact(FixOp& fix,
                             const FixArray& flat,
                             const SoftmaxEvaluationLayout& layout) {
    if (flat.size != static_cast<int>(layout.active_values)) {
        throw std::invalid_argument("compact sum input size mismatch");
    }
    FixArray out(fix.party, static_cast<int>(layout.rows), flat.signed_, flat.ell, flat.s);
    const std::uint64_t mask = fixed_ring_mask(flat.ell);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        const int offset = layout.row_offsets[row];
        const int count = layout.row_lengths[row];
        std::uint64_t sum = 0;
        for (int col = 0; col < count; ++col) {
            sum = (sum + flat.data[offset + col]) & mask;
        }
        out.data[row] = sum;
    }
    return out;
}

void scatter_compact_to_full_output(const FixArray& compact,
                                    const SoftmaxEvaluationLayout& layout,
                                    std::vector<std::uint64_t>& output_share) {
    if (compact.size != static_cast<int>(layout.active_values)) {
        throw std::invalid_argument("compact output size mismatch");
    }
    output_share.assign(layout.rows * layout.cols, 0);
    for (std::size_t row = 0; row < layout.rows; ++row) {
        const int offset = layout.row_offsets[row];
        const int count = layout.row_lengths[row];
        for (int col = 0; col < count; ++col) {
            output_share[row * layout.cols + static_cast<std::size_t>(col)] =
                compact.data[offset + col];
        }
    }
}

std::vector<FixArray> columns_from_flat(FixOp& fix, const FixArray& flat, int rows, int cols) {
    std::vector<FixArray> col_arrays;
    col_arrays.reserve(static_cast<std::size_t>(cols));
    for (int col = 0; col < cols; ++col) {
        FixArray current(fix.party, rows, flat.signed_, flat.ell, flat.s);
        for (int row = 0; row < rows; ++row) {
            current.data[row] = flat.data[row * cols + col];
        }
        col_arrays.push_back(std::move(current));
    }
    return col_arrays;
}

std::uint64_t ring_mask_for_ell(int ell) {
    if (ell <= 0 || ell >= 64) {
        throw std::invalid_argument("unsupported HE softmax ring width");
    }
    return (1ULL << ell) - 1ULL;
}

std::uint64_t add_mod_power2(std::uint64_t x, std::uint64_t y, int ell) {
    return (x + y) & ring_mask_for_ell(ell);
}

std::uint64_t neg_mod_power2(std::uint64_t x, int ell) {
    const std::uint64_t mask = ring_mask_for_ell(ell);
    return (static_cast<std::uint64_t>(0) - x) & mask;
}

std::uint64_t mul_mod_power2(std::uint64_t x, std::uint64_t y, int ell) {
    const std::uint64_t mask = ring_mask_for_ell(ell);
    const unsigned __int128 product =
        static_cast<unsigned __int128>(x & mask) * static_cast<unsigned __int128>(y & mask);
    return static_cast<std::uint64_t>(product) & mask;
}

std::uint64_t mul_mod_u64(std::uint64_t x, std::uint64_t y, std::uint64_t modulus) {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(x) * static_cast<unsigned __int128>(y)) %
        static_cast<unsigned __int128>(modulus));
}

std::uint64_t cpp_int_mod_u64(const boost::multiprecision::cpp_int& value,
                              std::uint64_t modulus) {
    return (value % modulus).convert_to<std::uint64_t>();
}

boost::multiprecision::cpp_int sample_cpp_int_bits(std::uint64_t& seed, int bits) {
    if (bits <= 0) {
        return 0;
    }
    boost::multiprecision::cpp_int value = 0;
    int produced = 0;
    while (produced < bits) {
        const int take = std::min(64, bits - produced);
        const std::uint64_t word_mask = take == 64 ? ~0ULL : ((1ULL << take) - 1);
        const std::uint64_t word = splitmix64(seed) & word_mask;
        value |= boost::multiprecision::cpp_int(word) << produced;
        produced += take;
    }
    return value;
}

std::uint64_t cpp_int_low_bits(const boost::multiprecision::cpp_int& value, int bits) {
    if (bits <= 0) {
        return 0;
    }
    const boost::multiprecision::cpp_int mask =
        (boost::multiprecision::cpp_int(1) << bits) - 1;
    return (value & mask).convert_to<std::uint64_t>();
}

std::uint64_t mod_inverse_u64(std::uint64_t value, std::uint64_t modulus) {
    __int128 t = 0;
    __int128 new_t = 1;
    __int128 r = static_cast<__int128>(modulus);
    __int128 new_r = static_cast<__int128>(value % modulus);
    while (new_r != 0) {
        const __int128 quotient = r / new_r;
        const __int128 next_t = t - quotient * new_t;
        t = new_t;
        new_t = next_t;
        const __int128 next_r = r - quotient * new_r;
        r = new_r;
        new_r = next_r;
    }
    if (r != 1) {
        throw std::runtime_error("CRT inverse does not exist");
    }
    if (t < 0) {
        t += static_cast<__int128>(modulus);
    }
    return static_cast<std::uint64_t>(t);
}

std::uint64_t crt_residues_mod_power2(const std::vector<std::uint64_t>& residues,
                                      const std::vector<std::uint64_t>& moduli,
                                      int ell) {
    if (residues.size() != moduli.size()) {
        throw std::invalid_argument("CRT residue/modulus size mismatch");
    }
    boost::multiprecision::cpp_int x = 0;
    boost::multiprecision::cpp_int modulus_product = 1;
    for (std::size_t i = 0; i < residues.size(); ++i) {
        const std::uint64_t prime = moduli[i];
        const std::uint64_t x_mod = cpp_int_mod_u64(x, prime);
        const std::uint64_t m_mod = cpp_int_mod_u64(modulus_product, prime);
        const std::uint64_t delta =
            residues[i] >= x_mod ? residues[i] - x_mod : residues[i] + prime - x_mod;
        const std::uint64_t coeff = mul_mod_u64(delta, mod_inverse_u64(m_mod, prime), prime);
        x += modulus_product * coeff;
        modulus_product *= prime;
    }
    const boost::multiprecision::cpp_int mask =
        (boost::multiprecision::cpp_int(1) << ell) - 1;
    return (x & mask).convert_to<std::uint64_t>();
}

struct CrtPower2Plan {
    int ell = 0;
    std::vector<std::uint64_t> primes;
    std::uint64_t two_prime_inverse = 0;
};

CrtPower2Plan make_crt_power2_plan(const std::vector<std::uint64_t>& primes, int ell) {
    CrtPower2Plan plan;
    plan.ell = ell;
    plan.primes = primes;
    if (primes.size() == 2) {
        plan.two_prime_inverse = mod_inverse_u64(primes[0] % primes[1], primes[1]);
    }
    return plan;
}

std::uint64_t crt_residues_mod_power2_fast(
    const std::vector<std::vector<std::uint64_t>>& residue_table,
    std::size_t value_index,
    const CrtPower2Plan& plan) {
    if (plan.primes.size() == 1) {
        return residue_table[0][value_index] & ring_mask_for_ell(plan.ell);
    }
    if (plan.primes.size() == 2) {
        const std::uint64_t m0 = plan.primes[0];
        const std::uint64_t m1 = plan.primes[1];
        const std::uint64_t r0 = residue_table[0][value_index] % m0;
        const std::uint64_t r1 = residue_table[1][value_index] % m1;
        const std::uint64_t delta = r1 >= (r0 % m1)
            ? r1 - (r0 % m1)
            : r1 + m1 - (r0 % m1);
        const std::uint64_t coeff = mul_mod_u64(delta, plan.two_prime_inverse, m1);
        const unsigned __int128 canonical =
            static_cast<unsigned __int128>(r0) +
            static_cast<unsigned __int128>(m0) * static_cast<unsigned __int128>(coeff);
        return static_cast<std::uint64_t>(canonical) & ring_mask_for_ell(plan.ell);
    }
    std::vector<std::uint64_t> residues(plan.primes.size(), 0);
    for (std::size_t i = 0; i < plan.primes.size(); ++i) {
        residues[i] = residue_table[i][value_index];
    }
    return crt_residues_mod_power2(residues, plan.primes, plan.ell);
}

std::uint64_t value_mod_prime(std::uint64_t value, std::uint64_t prime) {
    return value % prime;
}

void send_serialized(sci::NetIO* io, const std::string& bytes) {
    const std::uint64_t size = static_cast<std::uint64_t>(bytes.size());
    io->send_data(&size, sizeof(size));
    if (size != 0) {
        io->send_data(bytes.data(), size);
    }
}

std::string recv_serialized(sci::NetIO* io) {
    std::uint64_t size = 0;
    io->recv_data(&size, sizeof(size));
    std::string bytes(size, '\0');
    if (size != 0) {
        io->recv_data(bytes.data(), size);
    }
    return bytes;
}

std::uint64_t serialized_wire_bytes(const std::string& bytes) {
    return static_cast<std::uint64_t>(sizeof(std::uint64_t) + bytes.size());
}

double elapsed_ms_since(const std::chrono::steady_clock::time_point& start) {
    return elapsed_ms_between(start, std::chrono::steady_clock::now());
}

double sum_ms_vector(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total;
}

template <typename SealObject>
std::string seal_save_to_string(const SealObject& object) {
    std::stringstream stream;
    object.save(stream, seal::compr_mode_type::none);
    return stream.str();
}

template <typename SealObject>
void seal_load_from_string(SealObject& object,
                           const seal::SEALContext& context,
                           const std::string& bytes) {
    std::stringstream stream;
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    object.load(context, stream);
}

seal::SEALContext make_softmax_bfv_context(const seal::Modulus& plain_modulus) {
    seal::EncryptionParameters parms(seal::scheme_type::bfv);
    parms.set_poly_modulus_degree(kSoftmaxHePolyModulusDegree);
    parms.set_coeff_modulus(
        seal::CoeffModulus::Create(kSoftmaxHePolyModulusDegree, {60, 60, 60, 60}));
    parms.set_plain_modulus(plain_modulus);
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

std::vector<seal::Modulus> softmax_bfv_plain_moduli_for_product(int output_ell) {
    const int required_bits = 2 * output_ell + 2;
    const int prime_count =
        (required_bits + kSoftmaxHePlainPrimeBits - 1) / kSoftmaxHePlainPrimeBits;
    return seal::PlainModulus::Batching(
        kSoftmaxHePolyModulusDegree,
        std::vector<int>(static_cast<std::size_t>(prime_count), kSoftmaxHePlainPrimeBits));
}

void encode_chunk_mod_prime(seal::BatchEncoder& encoder,
                            std::vector<std::uint64_t>& slots,
                            const std::vector<std::uint64_t>& values,
                            std::size_t offset,
                            std::size_t count,
                            std::uint64_t plain_prime,
                            seal::Plaintext& plaintext) {
    if (count < slots.size()) {
        std::fill(slots.begin(), slots.end(), 0);
    }
    for (std::size_t i = 0; i < count; ++i) {
        slots[i] = value_mod_prime(values[offset + i], plain_prime);
    }
    encoder.encode(slots, plaintext);
}

void encode_prefix_slots(seal::BatchEncoder& encoder,
                         std::vector<std::uint64_t>& slots,
                         std::size_t count,
                         seal::Plaintext& plaintext) {
    if (count < slots.size()) {
        std::fill(slots.begin() + static_cast<std::ptrdiff_t>(count), slots.end(), 0);
    }
    encoder.encode(slots, plaintext);
}

template <typename Fn>
void parallel_for_bfv_chunks(std::size_t chunks, int requested_threads, Fn&& fn) {
    if (chunks == 0) {
        return;
    }
    const std::size_t workers = std::min<std::size_t>(
        chunks, static_cast<std::size_t>(std::max(1, requested_threads)));
    if (workers == 1) {
        for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            fn(0, chunk);
        }
        return;
    }

    std::exception_ptr first_exception;
    std::mutex exception_mutex;
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (std::size_t worker = 0; worker < workers; ++worker) {
        const std::size_t begin = chunks * worker / workers;
        const std::size_t end = chunks * (worker + 1) / workers;
        threads.emplace_back([&, worker, begin, end]() {
            try {
                for (std::size_t chunk = begin; chunk < end; ++chunk) {
                    fn(worker, chunk);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(exception_mutex);
                if (!first_exception) {
                    first_exception = std::current_exception();
                }
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

struct SoftmaxBfvPrimeWorkerScratch {
    SoftmaxBfvPrimeWorkerScratch(const seal::SEALContext& context,
                                 const seal::PublicKey& public_key,
                                 const seal::SecretKey& secret_key,
                                 std::size_t slot_count) {
        encoder = std::make_unique<seal::BatchEncoder>(context);
        evaluator = std::make_unique<ckks_matrix::EvaluatorHandle>(context);
        encryptor = std::make_unique<seal::Encryptor>(context, public_key);
        decryptor = std::make_unique<seal::Decryptor>(context, secret_key);
        encode_slots.assign(slot_count, 0);
        decode_slots.assign(slot_count, 0);
        mask_slots.assign(slot_count, 0);
    }

    std::unique_ptr<seal::BatchEncoder> encoder;
    std::unique_ptr<ckks_matrix::EvaluatorHandle> evaluator;
    std::unique_ptr<seal::Encryptor> encryptor;
    std::unique_ptr<seal::Decryptor> decryptor;
    std::vector<std::uint64_t> encode_slots;
    std::vector<std::uint64_t> decode_slots;
    std::vector<std::uint64_t> mask_slots;
    seal::Plaintext plain;
    seal::Plaintext multiplier_plain;
    seal::Plaintext mask_plain;
    seal::Plaintext plain_result;
    seal::Ciphertext encrypted;
    seal::Ciphertext encrypted_input;
    seal::Ciphertext encrypted_result;
};

struct SoftmaxBfvPrimeCacheEntry {
    explicit SoftmaxBfvPrimeCacheEntry(const seal::Modulus& modulus)
        : plain_modulus(modulus),
          plain_prime(modulus.value()),
          context(make_softmax_bfv_context(plain_modulus)) {
        encoder = std::make_unique<seal::BatchEncoder>(context);
        evaluator = std::make_unique<ckks_matrix::EvaluatorHandle>(context);
        seal::KeyGenerator keygen(context);
        secret_key = keygen.secret_key();
        keygen.create_public_key(public_key);
        encryptor = std::make_unique<seal::Encryptor>(context, public_key);
        decryptor = std::make_unique<seal::Decryptor>(context, secret_key);
        slot_count = encoder->slot_count();
        encode_slots.assign(slot_count, 0);
        decode_slots.assign(slot_count, 0);
        mask_slots.assign(slot_count, 0);
    }

    void ensure_worker_scratch(std::size_t workers) {
        while (worker_scratch.size() < workers) {
            worker_scratch.push_back(std::make_unique<SoftmaxBfvPrimeWorkerScratch>(
                context, public_key, secret_key, slot_count));
        }
    }

    SoftmaxBfvPrimeWorkerScratch& scratch(std::size_t worker) {
        return *worker_scratch.at(worker);
    }

    seal::Modulus plain_modulus;
    std::uint64_t plain_prime = 0;
    seal::SEALContext context;
    seal::SecretKey secret_key;
    seal::PublicKey public_key;
    std::unique_ptr<seal::BatchEncoder> encoder;
    std::unique_ptr<ckks_matrix::EvaluatorHandle> evaluator;
    std::unique_ptr<seal::Encryptor> encryptor;
    std::unique_ptr<seal::Decryptor> decryptor;
    std::size_t slot_count = 0;
    std::vector<std::uint64_t> encode_slots;
    std::vector<std::uint64_t> decode_slots;
    std::vector<std::uint64_t> mask_slots;
    seal::Plaintext plain;
    seal::Plaintext multiplier_plain;
    seal::Plaintext mask_plain;
    seal::Plaintext plain_result;
    seal::Ciphertext encrypted;
    seal::Ciphertext encrypted_input;
    seal::Ciphertext encrypted_result;
    std::vector<std::unique_ptr<SoftmaxBfvPrimeWorkerScratch>> worker_scratch;
};

struct SoftmaxBfvOlePlan {
    explicit SoftmaxBfvOlePlan(int output_ell_value)
        : output_ell(output_ell_value),
          plain_moduli(softmax_bfv_plain_moduli_for_product(output_ell_value)) {
        plain_primes.reserve(plain_moduli.size());
        for (const seal::Modulus& modulus : plain_moduli) {
            plain_primes.push_back(modulus.value());
        }
        crt_plan = make_crt_power2_plan(plain_primes, output_ell);
    }

    int output_ell = 0;
    std::vector<seal::Modulus> plain_moduli;
    std::vector<std::uint64_t> plain_primes;
    CrtPower2Plan crt_plan;
};

class SoftmaxBfvOleBackendCache {
public:
    const SoftmaxBfvOlePlan& plan(int output_ell) {
        auto it = plans_.find(output_ell);
        if (it == plans_.end()) {
            it = plans_.emplace(
                output_ell, std::make_unique<SoftmaxBfvOlePlan>(output_ell)).first;
        }
        return *it->second;
    }

    SoftmaxBfvPrimeCacheEntry& prime_context(const seal::Modulus& plain_modulus) {
        const std::uint64_t prime = plain_modulus.value();
        auto it = prime_entries_.find(prime);
        if (it == prime_entries_.end()) {
            it = prime_entries_.emplace(
                prime, std::make_unique<SoftmaxBfvPrimeCacheEntry>(plain_modulus)).first;
        }
        return *it->second;
    }

private:
    std::map<int, std::unique_ptr<SoftmaxBfvOlePlan>> plans_;
    std::map<std::uint64_t, std::unique_ptr<SoftmaxBfvPrimeCacheEntry>> prime_entries_;
};

SoftmaxBfvOleBackendCache& softmax_bfv_ole_backend_cache(int party) {
    if (party != sci::ALICE && party != sci::BOB) {
        throw std::invalid_argument("invalid party for BFV OLE cache");
    }
    static std::mutex cache_mutex;
    static std::unique_ptr<SoftmaxBfvOleBackendCache> alice_cache;
    static std::unique_ptr<SoftmaxBfvOleBackendCache> bob_cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    std::unique_ptr<SoftmaxBfvOleBackendCache>& cache =
        party == sci::ALICE ? alice_cache : bob_cache;
    if (!cache) {
        cache = std::make_unique<SoftmaxBfvOleBackendCache>();
    }
    return *cache;
}

void prewarm_softmax_bfv_ole_backend_for_party(int party) {
    SoftmaxBfvOleBackendCache& cache = softmax_bfv_ole_backend_cache(party);
    const std::array<int, 2> output_ells = {
        2 * kSoftmaxExpEll,
        kSoftmaxExpEll + kSoftmaxReciprocalEll};
    for (const int output_ell : output_ells) {
        const SoftmaxBfvOlePlan& plan = cache.plan(output_ell);
        for (const seal::Modulus& plain_modulus : plan.plain_moduli) {
            cache.prime_context(plain_modulus).ensure_worker_scratch(
                static_cast<std::size_t>(softmax_party_threads()));
        }
    }
}

void prewarm_softmax_bfv_ole_backends() {
    prewarm_softmax_bfv_ole_backend_for_party(sci::ALICE);
    prewarm_softmax_bfv_ole_backend_for_party(sci::BOB);
}

std::vector<std::uint64_t> bfv_crt_ole_product_share(
    sci::IOPack& iopack,
    int party,
    int owner_party,
    const std::vector<std::uint64_t>& owner_values,
    const std::vector<std::uint64_t>& evaluator_values,
    int output_ell,
    BfvOleFineStats* profile = nullptr) {
    const std::size_t size =
        owner_party == party ? owner_values.size() : evaluator_values.size();
    std::vector<std::uint64_t> output_share(size, 0);
    if (size == 0) {
        return output_share;
    }

    const auto call_start = std::chrono::steady_clock::now();
    BfvOleFineStats local_profile;
    SoftmaxBfvOleBackendCache& cache = softmax_bfv_ole_backend_cache(party);
    const SoftmaxBfvOlePlan& plan = cache.plan(output_ell);
    const auto& plain_moduli = plan.plain_moduli;
    const auto& plain_primes = plan.plain_primes;
    std::vector<std::vector<std::uint64_t>> output_residues(
        plain_primes.size(), std::vector<std::uint64_t>(size, 0));

    sci::NetIO* io = iopack.io;
    const bool is_owner = party == owner_party;
    local_profile.calls = 1;
    local_profile.owner_calls = is_owner ? 1 : 0;
    local_profile.evaluator_calls = is_owner ? 0 : 1;
    local_profile.values = static_cast<std::uint64_t>(size);
    std::uint64_t mask_seed =
        0xBEEFB00B12340000ULL ^
        (static_cast<std::uint64_t>(owner_party) << 32) ^
        (static_cast<std::uint64_t>(output_ell) << 16) ^
        static_cast<std::uint64_t>(size);
    std::vector<boost::multiprecision::cpp_int> evaluator_crt_masks;
    std::vector<std::uint64_t> evaluator_ring_masks(size, 0);
    if (!is_owner) {
        const auto mask_sample_start = std::chrono::steady_clock::now();
        evaluator_crt_masks.resize(size);
        const int mask_bits = 2 * output_ell + 1;
        for (std::size_t i = 0; i < size; ++i) {
            evaluator_crt_masks[i] = sample_cpp_int_bits(mask_seed, mask_bits);
            evaluator_ring_masks[i] = cpp_int_low_bits(evaluator_crt_masks[i], output_ell);
        }
        local_profile.mask_sample_ms += elapsed_ms_since(mask_sample_start);
    }

    for (std::size_t prime_index = 0; prime_index < plain_moduli.size(); ++prime_index) {
        const seal::Modulus& plain_modulus = plain_moduli[prime_index];
        SoftmaxBfvPrimeCacheEntry& bfv = cache.prime_context(plain_modulus);
        const std::uint64_t plain_prime = bfv.plain_prime;
        const std::size_t slot_count = bfv.slot_count;
        const std::size_t chunks = (size + slot_count - 1) / slot_count;
        const std::size_t workers = std::min<std::size_t>(
            chunks, static_cast<std::size_t>(softmax_party_threads()));
        bfv.ensure_worker_scratch(workers);
        local_profile.prime_rounds += 1;
        local_profile.chunks += static_cast<std::uint64_t>(chunks);

        if (is_owner) {
            std::vector<std::string> encrypted_chunks(chunks);
            std::vector<double> encode_ms(chunks, 0.0);
            std::vector<double> encrypt_ms(chunks, 0.0);
            std::vector<double> serialize_ms(chunks, 0.0);
            parallel_for_bfv_chunks(chunks, static_cast<int>(workers),
                                    [&](std::size_t worker, std::size_t chunk) {
                const std::size_t offset = chunk * slot_count;
                const std::size_t count = std::min(slot_count, size - offset);
                SoftmaxBfvPrimeWorkerScratch& scratch = bfv.scratch(worker);
                auto phase_start = std::chrono::steady_clock::now();
                encode_chunk_mod_prime(*scratch.encoder, scratch.encode_slots, owner_values,
                                       offset, count, plain_prime, scratch.plain);
                encode_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                scratch.encryptor->encrypt(scratch.plain, scratch.encrypted);
                encrypt_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                encrypted_chunks[chunk] = seal_save_to_string(scratch.encrypted);
                serialize_ms[chunk] = elapsed_ms_since(phase_start);
            });
            local_profile.owner_encode_ms += sum_ms_vector(encode_ms);
            local_profile.owner_encrypt_ms += sum_ms_vector(encrypt_ms);
            local_profile.owner_serialize_ms += sum_ms_vector(serialize_ms);
            for (const std::string& encrypted_chunk : encrypted_chunks) {
                const auto send_start = std::chrono::steady_clock::now();
                send_serialized(io, encrypted_chunk);
                local_profile.owner_send_ms += elapsed_ms_since(send_start);
                local_profile.serialized_send_bytes += serialized_wire_bytes(encrypted_chunk);
                local_profile.ciphertexts_sent += 1;
            }

            std::vector<std::string> result_chunks(chunks);
            for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
                const auto recv_start = std::chrono::steady_clock::now();
                result_chunks[chunk] = recv_serialized(io);
                local_profile.owner_recv_ms += elapsed_ms_since(recv_start);
                local_profile.serialized_recv_bytes += serialized_wire_bytes(result_chunks[chunk]);
                local_profile.ciphertexts_received += 1;
            }
            std::vector<double> load_ms(chunks, 0.0);
            std::vector<double> decrypt_ms(chunks, 0.0);
            std::vector<double> decode_ms(chunks, 0.0);
            parallel_for_bfv_chunks(chunks, static_cast<int>(workers),
                                    [&](std::size_t worker, std::size_t chunk) {
                const std::size_t offset = chunk * slot_count;
                const std::size_t count = std::min(slot_count, size - offset);
                SoftmaxBfvPrimeWorkerScratch& scratch = bfv.scratch(worker);
                auto phase_start = std::chrono::steady_clock::now();
                seal_load_from_string(
                    scratch.encrypted_result, bfv.context, result_chunks[chunk]);
                load_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                scratch.decryptor->decrypt(scratch.encrypted_result, scratch.plain_result);
                decrypt_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                scratch.encoder->decode(scratch.plain_result, scratch.decode_slots);
                decode_ms[chunk] = elapsed_ms_since(phase_start);
                for (std::size_t i = 0; i < count; ++i) {
                    output_residues[prime_index][offset + i] =
                        scratch.decode_slots[i] % plain_prime;
                }
            });
            local_profile.owner_load_ms += sum_ms_vector(load_ms);
            local_profile.owner_decrypt_ms += sum_ms_vector(decrypt_ms);
            local_profile.owner_decode_ms += sum_ms_vector(decode_ms);
        } else {
            std::vector<std::string> encrypted_chunks(chunks);
            for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
                const auto recv_start = std::chrono::steady_clock::now();
                encrypted_chunks[chunk] = recv_serialized(io);
                local_profile.evaluator_recv_ms += elapsed_ms_since(recv_start);
                local_profile.serialized_recv_bytes += serialized_wire_bytes(encrypted_chunks[chunk]);
                local_profile.ciphertexts_received += 1;
            }

            std::vector<std::string> result_chunks(chunks);
            std::vector<double> load_ms(chunks, 0.0);
            std::vector<double> encode_ms(chunks, 0.0);
            std::vector<double> mul_plain_ms(chunks, 0.0);
            std::vector<double> mask_prepare_ms(chunks, 0.0);
            std::vector<double> mask_encode_ms(chunks, 0.0);
            std::vector<double> add_plain_ms(chunks, 0.0);
            std::vector<double> serialize_ms(chunks, 0.0);
            parallel_for_bfv_chunks(chunks, static_cast<int>(workers),
                                    [&](std::size_t worker, std::size_t chunk) {
                const std::size_t offset = chunk * slot_count;
                const std::size_t count = std::min(slot_count, size - offset);
                SoftmaxBfvPrimeWorkerScratch& scratch = bfv.scratch(worker);
                auto phase_start = std::chrono::steady_clock::now();
                seal_load_from_string(
                    scratch.encrypted_input, bfv.context, encrypted_chunks[chunk]);
                load_ms[chunk] = elapsed_ms_since(phase_start);

                phase_start = std::chrono::steady_clock::now();
                encode_chunk_mod_prime(*scratch.encoder, scratch.encode_slots, evaluator_values,
                                       offset, count, plain_prime, scratch.multiplier_plain);
                encode_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                scratch.evaluator->get().multiply_plain(
                    scratch.encrypted_input, scratch.multiplier_plain,
                    scratch.encrypted_result);
                mul_plain_ms[chunk] = elapsed_ms_since(phase_start);

                phase_start = std::chrono::steady_clock::now();
                if (count < slot_count) {
                    std::fill(scratch.mask_slots.begin(), scratch.mask_slots.end(), 0);
                }
                for (std::size_t i = 0; i < count; ++i) {
                    scratch.mask_slots[i] =
                        cpp_int_mod_u64(evaluator_crt_masks[offset + i], plain_prime);
                }
                mask_prepare_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                encode_prefix_slots(
                    *scratch.encoder, scratch.mask_slots, count, scratch.mask_plain);
                mask_encode_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                scratch.evaluator->get().add_plain_inplace(
                    scratch.encrypted_result, scratch.mask_plain);
                add_plain_ms[chunk] = elapsed_ms_since(phase_start);
                phase_start = std::chrono::steady_clock::now();
                result_chunks[chunk] = seal_save_to_string(scratch.encrypted_result);
                serialize_ms[chunk] = elapsed_ms_since(phase_start);
            });
            local_profile.evaluator_load_ms += sum_ms_vector(load_ms);
            local_profile.evaluator_encode_ms += sum_ms_vector(encode_ms);
            local_profile.evaluator_mul_plain_ms += sum_ms_vector(mul_plain_ms);
            local_profile.evaluator_mask_prepare_ms += sum_ms_vector(mask_prepare_ms);
            local_profile.evaluator_mask_encode_ms += sum_ms_vector(mask_encode_ms);
            local_profile.evaluator_add_plain_ms += sum_ms_vector(add_plain_ms);
            local_profile.evaluator_serialize_ms += sum_ms_vector(serialize_ms);
            for (const std::string& result_chunk : result_chunks) {
                const auto send_start = std::chrono::steady_clock::now();
                send_serialized(io, result_chunk);
                local_profile.evaluator_send_ms += elapsed_ms_since(send_start);
                local_profile.serialized_send_bytes += serialized_wire_bytes(result_chunk);
                local_profile.ciphertexts_sent += 1;
            }
        }
        io->flush();
    }

    const auto finalize_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < size; ++i) {
        if (is_owner) {
            output_share[i] = crt_residues_mod_power2_fast(
                output_residues, i, plan.crt_plan);
        } else {
            output_share[i] = neg_mod_power2(evaluator_ring_masks[i], output_ell);
        }
    }
    local_profile.crt_finalize_ms += elapsed_ms_since(finalize_start);
    local_profile.total_ms += elapsed_ms_since(call_start);
    if (profile != nullptr) {
        profile->add(local_profile);
    }
    return output_share;
}

FixArray he_batched_square(FixOp& fix,
                           sci::IOPack& iopack,
                           const FixArray& x,
                           int output_ell,
                           BfvOleFineStats* profile = nullptr) {
    FixArray x_ext = x.ell == output_ell ? x : fix.extend(x, output_ell);
    const std::size_t size = static_cast<std::size_t>(x_ext.size);
    std::vector<std::uint64_t> local_x(x_ext.data, x_ext.data + x_ext.size);
    std::vector<std::uint64_t> cross_share = bfv_crt_ole_product_share(
        iopack, fix.party, sci::BOB, local_x, local_x, output_ell, profile);
    FixArray result(fix.party, x_ext.size, x_ext.signed_, output_ell, x.s + x.s);
    for (std::size_t i = 0; i < size; ++i) {
        const std::uint64_t local_square =
            mul_mod_power2(local_x[i], local_x[i], output_ell);
        const std::uint64_t doubled_cross =
            add_mod_power2(cross_share[i], cross_share[i], output_ell);
        result.data[i] = add_mod_power2(local_square, doubled_cross, output_ell);
    }
    return result;
}

FixArray he_batched_mul(FixOp& fix,
                        sci::IOPack& iopack,
                        const FixArray& x,
                        const FixArray& y,
                        int output_ell,
                        BfvOleFineStats* profile = nullptr) {
    FixArray x_ext = x.ell == output_ell ? x : fix.extend(x, output_ell);
    FixArray y_ext = y.ell == output_ell ? y : fix.extend(y, output_ell);
    const std::size_t size = static_cast<std::size_t>(x_ext.size);
    std::vector<std::uint64_t> local_x(x_ext.data, x_ext.data + x_ext.size);
    std::vector<std::uint64_t> local_y(y_ext.data, y_ext.data + y_ext.size);
    std::vector<std::uint64_t> xy1_share = bfv_crt_ole_product_share(
        iopack, fix.party, sci::BOB, local_y, local_x, output_ell, profile);
    std::vector<std::uint64_t> x1y_share = bfv_crt_ole_product_share(
        iopack, fix.party, sci::ALICE, local_y, local_x, output_ell, profile);
    FixArray result(fix.party, x_ext.size, x.signed_ || y.signed_, output_ell, x.s + y.s);
    for (std::size_t i = 0; i < size; ++i) {
        std::uint64_t value = mul_mod_power2(local_x[i], local_y[i], output_ell);
        value = add_mod_power2(value, xy1_share[i], output_ell);
        value = add_mod_power2(value, x1y_share[i], output_ell);
        result.data[i] = value;
    }
    return result;
}

FixArray bumblebee_negative_exp_taylor_clip(
    FixOp& fix,
    sci::IOPack& iopack,
    int party,
    MpcSoftmaxResult& result,
    const FixArray& x,
    bool use_he_batched_mul,
    bool use_approx_less) {
    const bool keep_exp_wide_ring = use_he_batched_mul && softmax_wide_exp_ring();
    std::uint64_t stage_comm_start = iopack.get_comm();
    auto stage_time_start = std::chrono::steady_clock::now();
    const BoolArray low = use_approx_less
        ? approximate_public_less_than(fix, x, kSoftmaxTExp)
        : fix.LT(x, encode_fixed_to_ring(kSoftmaxTExp, x.ell, x.s));
    set_party_stage_stats(result.exp_clip_less_stage, party,
                          iopack.get_comm() - stage_comm_start,
                          elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

    stage_comm_start = iopack.get_comm();
    stage_time_start = std::chrono::steady_clock::now();
    FixArray p = truncate_keep_scale(fix, x, kSoftmaxExpIters);
    p = fix.add(p, 1ULL << kSoftmaxScaleBits);
    p.signed_ = false;
    if (!keep_exp_wide_ring) {
        p = fix.reduce(p, kSoftmaxExpEll);
    }
    set_party_stage_stats(result.exp_base_stage, party,
                          iopack.get_comm() - stage_comm_start,
                          elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

    for (int iter = 0; iter < kSoftmaxExpIters; ++iter) {
        stage_comm_start = iopack.get_comm();
        stage_time_start = std::chrono::steady_clock::now();
        FixArray p_copy = p;
        std::uint64_t substage_comm_start = iopack.get_comm();
        auto substage_time_start = std::chrono::steady_clock::now();
        if (use_he_batched_mul) {
            BfvOleFineStats* square_profile = party == sci::ALICE
                ? &result.exp_square_bfv_ole_p0
                : &result.exp_square_bfv_ole_p1;
            p = he_batched_square(fix, iopack, p, 2 * kSoftmaxExpEll, square_profile);
        } else {
            p = fix.mul(p, p_copy, 2 * kSoftmaxExpEll);
        }
        add_party_stage_stats(
            result.exp_square_mul_substage, party,
            iopack.get_comm() - substage_comm_start,
            elapsed_ms_between(substage_time_start, std::chrono::steady_clock::now()));
        substage_comm_start = iopack.get_comm();
        substage_time_start = std::chrono::steady_clock::now();
        if (use_he_batched_mul && softmax_approx_product_trunc()) {
            const int out_ell = keep_exp_wide_ring ? p.ell : kSoftmaxExpEll;
            p = approximate_unsigned_truncate_reduce(p, kSoftmaxScaleBits, out_ell);
        } else if (keep_exp_wide_ring) {
            p = fix.right_shift(p, kSoftmaxScaleBits);
        } else {
            p = fix.truncate_reduce(p, kSoftmaxScaleBits);
            p = fix.reduce(p, kSoftmaxExpEll);
        }
        p.signed_ = false;
        add_party_stage_stats(
            result.exp_square_trunc_substage, party,
            iopack.get_comm() - substage_comm_start,
            elapsed_ms_between(substage_time_start, std::chrono::steady_clock::now()));
        set_party_stage_stats(result.exp_square_stages[static_cast<std::size_t>(iter)], party,
                              iopack.get_comm() - stage_comm_start,
                              elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));
    }

    stage_comm_start = iopack.get_comm();
    stage_time_start = std::chrono::steady_clock::now();
    if (p.ell > kSoftmaxExpEll) {
        p = fix.reduce(p, kSoftmaxExpEll);
    }
    FixArray exp_result = fix.if_else(low, std::uint64_t(0), p);
    exp_result.signed_ = false;
    set_party_stage_stats(result.exp_output_mux_stage, party,
                          iopack.get_comm() - stage_comm_start,
                          elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));
    return exp_result;
}

MpcSoftmaxResult run_bumblebee_style_softmax_mpc(
    const MpcQkScoreShares& shares,
    std::size_t rows_to_eval,
    bool use_he_batched_mul,
    bool use_approx_less,
    bool use_causal_mask) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    if (rows_to_eval == 0) {
        return {};
    }
    const SoftmaxEvaluationLayout layout =
        make_softmax_evaluation_layout(rows_to_eval, use_causal_mask);
    MpcSoftmaxResult result;
    result.party_threads = softmax_party_threads();
    result.p0 = flatten_score_shares_to_fixed(shares, true, rows_to_eval);
    result.p1 = flatten_score_shares_to_fixed(shares, false, rows_to_eval);
    result.p0.signed_value = false;
    result.p1.signed_value = false;
    result.p0.data.assign(rows_to_eval * kSequenceLength, 0);
    result.p1.data.assign(rows_to_eval * kSequenceLength, 0);

    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;
    const FixedSharePayload input_p0 = flatten_score_shares_to_fixed(shares, true, layout);
    const FixedSharePayload input_p1 = flatten_score_shares_to_fixed(shares, false, layout);
    if (use_he_batched_mul) {
        const auto setup_start = std::chrono::steady_clock::now();
        prewarm_softmax_bfv_ole_backends();
        result.he_backend_setup_ms =
            elapsed_ms_between(setup_start, std::chrono::steady_clock::now());
    }

    auto party_worker = [&](int party,
                            const std::vector<std::uint64_t>& alice_input,
                            const std::vector<std::uint64_t>& bob_input,
                            std::vector<std::uint64_t>& output_share,
                            std::uint64_t& comm_out,
                            std::exception_ptr& eptr) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            sci::OTPack& otpack = *party_runtime.otpack;
            FixOp fix(party, &iopack, &otpack);
            const std::uint64_t comm_start = iopack.get_comm();
            const auto total_start = std::chrono::steady_clock::now();

            const int rows = static_cast<int>(rows_to_eval);
            const int total = static_cast<int>(layout.active_values);
            std::vector<std::uint64_t> mutable_alice = alice_input;
            std::vector<std::uint64_t> mutable_bob = bob_input;

            std::uint64_t stage_comm_start = iopack.get_comm();
            auto stage_time_start = std::chrono::steady_clock::now();
            FixArray x0 = fix.input(sci::ALICE, total, mutable_alice.data(), true,
                                    kSoftmaxFixedEll, kSoftmaxScaleBits);
            FixArray x1 = fix.input(sci::BOB, total, mutable_bob.data(), true,
                                    kSoftmaxFixedEll, kSoftmaxScaleBits);
            FixArray x_flat = fix.add(x0, x1);
            set_party_stage_stats(result.input_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

            stage_comm_start = iopack.get_comm();
            stage_time_start = std::chrono::steady_clock::now();
            FixArray row_max = rowwise_max_compact(fix, x_flat, layout);
            FixArray row_max_flat = broadcast_rows(fix, row_max, layout);
            FixArray shifted = fix.sub(x_flat, row_max_flat);
            set_party_stage_stats(result.max_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

            stage_comm_start = iopack.get_comm();
            stage_time_start = std::chrono::steady_clock::now();
            FixArray exp_flat = bumblebee_negative_exp_taylor_clip(
                fix, iopack, party, result, shifted, use_he_batched_mul,
                use_approx_less);
            set_party_stage_stats(result.exp_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

            stage_comm_start = iopack.get_comm();
            stage_time_start = std::chrono::steady_clock::now();
            FixArray exp_for_sum = fix.extend(exp_flat, kSoftmaxReciprocalEll);
            FixArray row_sum = rowwise_sum_compact(fix, exp_for_sum, layout);
            row_sum.signed_ = false;
            set_party_stage_stats(result.sum_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

            stage_comm_start = iopack.get_comm();
            stage_time_start = std::chrono::steady_clock::now();
            FixArray one = fix.input(sci::ALICE, rows, 1ULL << kSoftmaxScaleBits, false,
                                     kSoftmaxReciprocalEll, kSoftmaxScaleBits);
            FixArray reciprocal(fix.party, rows, false, kSoftmaxReciprocalEll, kSoftmaxScaleBits);
            MathFunctions math(party, &iopack, &otpack);
            math.div(rows, one.data, row_sum.data, reciprocal.data,
                     kSoftmaxReciprocalEll, kSoftmaxReciprocalEll, kSoftmaxReciprocalEll,
                     kSoftmaxScaleBits, kSoftmaxScaleBits, kSoftmaxScaleBits,
                     false, true);
            set_party_stage_stats(result.reciprocal_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));

            stage_comm_start = iopack.get_comm();
            stage_time_start = std::chrono::steady_clock::now();
            FixArray reciprocal_flat = broadcast_rows(fix, reciprocal, layout);
            BfvOleFineStats* final_mul_profile = party == sci::ALICE
                ? &result.final_mul_bfv_ole_p0
                : &result.final_mul_bfv_ole_p1;
            std::uint64_t substage_comm_start = iopack.get_comm();
            auto substage_time_start = std::chrono::steady_clock::now();
            FixArray y_flat = use_he_batched_mul
                ? he_batched_mul(fix, iopack, exp_flat, reciprocal_flat,
                                 kSoftmaxExpEll + kSoftmaxReciprocalEll,
                                 final_mul_profile)
                : fix.mul(exp_flat, reciprocal_flat,
                          kSoftmaxExpEll + kSoftmaxReciprocalEll);
            add_party_stage_stats(
                result.final_mul_mul_substage, party,
                iopack.get_comm() - substage_comm_start,
                elapsed_ms_between(substage_time_start, std::chrono::steady_clock::now()));
            substage_comm_start = iopack.get_comm();
            substage_time_start = std::chrono::steady_clock::now();
            if (use_he_batched_mul && softmax_approx_product_trunc()) {
                y_flat = approximate_unsigned_truncate_reduce(
                    y_flat, kSoftmaxScaleBits, kSoftmaxFixedEll);
            } else {
                y_flat = fix.truncate_reduce(y_flat, kSoftmaxScaleBits);
                y_flat = fix.extend(y_flat, kSoftmaxFixedEll);
            }
            y_flat.signed_ = false;
            add_party_stage_stats(
                result.final_mul_trunc_substage, party,
                iopack.get_comm() - substage_comm_start,
                elapsed_ms_between(substage_time_start, std::chrono::steady_clock::now()));
            set_party_stage_stats(result.final_mul_stage, party,
                                  iopack.get_comm() - stage_comm_start,
                                  elapsed_ms_between(stage_time_start, std::chrono::steady_clock::now()));
            scatter_compact_to_full_output(y_flat, layout, output_share);
            comm_out = iopack.get_comm() - comm_start;
            (void)total_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    const auto softmax_start = std::chrono::steady_clock::now();
    std::thread p0_thread(party_worker, sci::ALICE,
                          std::cref(input_p0.data), std::cref(input_p1.data),
                          std::ref(result.p0.data), std::ref(result.softmax_comm_p0_bytes),
                          std::ref(eptr0));
    std::thread p1_thread(party_worker, sci::BOB,
                          std::cref(input_p0.data), std::cref(input_p1.data),
                          std::ref(result.p1.data), std::ref(result.softmax_comm_p1_bytes),
                          std::ref(eptr1));
    p0_thread.join();
    p1_thread.join();
    if (eptr0) {
        std::rethrow_exception(eptr0);
    }
    if (eptr1) {
        std::rethrow_exception(eptr1);
    }
    result.wall_ms = elapsed_ms_between(softmax_start, std::chrono::steady_clock::now());
    result.softmax_comm_bytes = result.softmax_comm_p0_bytes + result.softmax_comm_p1_bytes;
    return result;
}

void split_fixed_values(const std::vector<double>& values,
                        int ell,
                        int scale,
                        std::vector<std::uint64_t>& share0,
                        std::vector<std::uint64_t>& share1,
                        std::uint64_t seed) {
    const std::uint64_t mask = ring_mask_for_ell(ell);
    share0.resize(values.size());
    share1.resize(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint64_t encoded = encode_fixed_to_ring(values[i], ell, scale);
        share0[i] = splitmix64(seed) & mask;
        share1[i] = (encoded - share0[i]) & mask;
    }
}

int run_sci_op_diagnostics() {
    constexpr int diag_ell = kSoftmaxFixedEll;
    constexpr int diag_scale = kSoftmaxScaleBits;
    const std::vector<double> values = {
        0.25, -0.50, 1.50, -2.00, 0.00, 0.75, -14.50, -13.50};
    std::vector<std::uint64_t> x0_share;
    std::vector<std::uint64_t> x1_share;
    split_fixed_values(values, diag_ell, diag_scale, x0_share, x1_share,
                       0xC0FFEE1234ULL);

    const std::vector<double> den_values = {2.0, 4.0, 0.5, 1.25};
    std::vector<std::uint64_t> den0_share;
    std::vector<std::uint64_t> den1_share;
    split_fixed_values(den_values, kSoftmaxReciprocalEll, diag_scale,
                       den0_share, den1_share, 0xBADC0DE5678ULL);

    prewarm_reusable_sci_runtime_pool(1);
    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;

    std::vector<std::uint64_t> opened_x;
    std::vector<std::uint64_t> opened_max;
    std::vector<std::uint64_t> opened_shifted;
    std::vector<std::uint8_t> opened_low;
    std::vector<std::uint8_t> opened_approx_low;
    std::vector<std::uint64_t> opened_mux;
    std::vector<std::uint64_t> opened_trunc;
    std::vector<std::uint64_t> opened_recip;
    std::vector<std::uint64_t> opened_known_mul;
    std::vector<std::uint64_t> opened_mul_trunc;
    std::vector<std::uint64_t> opened_cot_sender;
    std::vector<std::uint64_t> opened_cot_recv;
    std::vector<std::uint64_t> opened_var_cot_sender;
    std::vector<std::uint64_t> opened_var_cot_recv;
    std::vector<std::uint64_t> opened_rev_cot_sender;
    std::vector<std::uint64_t> opened_rev_cot_recv;
    std::vector<std::uint64_t> opened_got_recv;
    std::uint64_t comm0 = 0;
    std::uint64_t comm1 = 0;

    auto party_worker = [&](int party, std::exception_ptr& eptr, std::uint64_t& comm_out) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            sci::OTPack& otpack = *party_runtime.otpack;
            FixOp fix(party, &iopack, &otpack);
            const std::uint64_t comm_start = iopack.get_comm();

            constexpr int cot_l = 16;
            const int cot_num = 8;
            std::vector<std::uint64_t> cot_corr = {3, 5, 7, 11, 13, 17, 19, 23};
            std::vector<std::uint64_t> cot_sender(cot_num, 0);
            std::vector<std::uint64_t> cot_recv(cot_num, 0);
            bool cot_choices[cot_num] = {
                false, true, false, true, true, false, true, false};
            std::vector<int> cot_msg_len = {cot_l};
            if (party == sci::ALICE) {
                otpack.iknp_straight->send_batched_cot(
                    cot_sender.data(), cot_corr.data(), cot_msg_len, cot_num, 1);
                opened_cot_sender = cot_sender;
            } else {
                otpack.iknp_straight->recv_batched_cot(
                    cot_recv.data(), cot_choices, cot_msg_len, cot_num, 1);
                opened_cot_recv = cot_recv;
            }

            const std::vector<int> var_msg_len = {52, 51, 50, 49};
            const int var_cot_num = 8;
            std::vector<std::uint64_t> var_corr = {
                3, 5, 7, 11, 13, 17, 19, 23};
            std::vector<std::uint64_t> var_sender(var_cot_num, 0);
            std::vector<std::uint64_t> var_recv(var_cot_num, 0);
            bool var_choices[var_cot_num] = {
                false, true, false, true, true, false, true, false};
            if (party == sci::ALICE) {
                otpack.iknp_straight->send_batched_cot(
                    var_sender.data(), var_corr.data(), var_msg_len, var_cot_num, 1);
                opened_var_cot_sender = var_sender;
            } else {
                otpack.iknp_straight->recv_batched_cot(
                    var_recv.data(), var_choices, var_msg_len, var_cot_num, 1);
                opened_var_cot_recv = var_recv;
            }

            std::vector<std::uint64_t> rev_sender(cot_num, 0);
            std::vector<std::uint64_t> rev_recv(cot_num, 0);
            if (party == sci::BOB) {
                otpack.iknp_reversed->send_batched_cot(
                    rev_sender.data(), cot_corr.data(), cot_msg_len, cot_num, 1);
                opened_rev_cot_sender = rev_sender;
            } else {
                otpack.iknp_reversed->recv_batched_cot(
                    rev_recv.data(), cot_choices, cot_msg_len, cot_num, 1);
                opened_rev_cot_recv = rev_recv;
            }

            constexpr int got_l = 20;
            const int got_num = 8;
            std::vector<std::uint64_t> got_data(2 * got_num, 0);
            std::vector<std::uint64_t> got_recv(got_num, 0);
            std::uint8_t got_choices[got_num] = {0, 1, 0, 1, 1, 0, 1, 0};
            for (int i = 0; i < got_num; ++i) {
                got_data[2 * i] = (1000 + 17 * i) & ((1ULL << got_l) - 1);
                got_data[2 * i + 1] = (2000 + 31 * i) & ((1ULL << got_l) - 1);
            }
            if (party == sci::ALICE) {
                otpack.iknp_straight->send_batched_got(
                    got_data.data(), got_num, got_l, 1);
            } else {
                otpack.iknp_straight->recv_batched_got(
                    got_recv.data(), got_choices, got_num, got_l, 1);
                opened_got_recv = got_recv;
            }

            std::vector<std::uint64_t> mutable_x0 = x0_share;
            std::vector<std::uint64_t> mutable_x1 = x1_share;
            FixArray x0 = fix.input(sci::ALICE, static_cast<int>(values.size()),
                                    mutable_x0.data(), true, diag_ell, diag_scale);
            FixArray x1 = fix.input(sci::BOB, static_cast<int>(values.size()),
                                    mutable_x1.data(), true, diag_ell, diag_scale);
            FixArray x = fix.add(x0, x1);
            FixArray public_x = fix.output(sci::PUBLIC, x);

            std::vector<FixArray> rows = rows_from_flat(
                fix, x, 1, static_cast<int>(values.size()));
            FixArray row_max = fix.max(rows);
            FixArray public_max = fix.output(sci::PUBLIC, row_max);
            FixArray shifted = fix.sub(x, broadcast_rows(fix, row_max, values.size()));
            FixArray public_shifted = fix.output(sci::PUBLIC, shifted);

            const std::uint64_t t_exp =
                encode_fixed_to_ring(kSoftmaxTExp, diag_ell, diag_scale);
            BoolArray low = fix.LT(shifted, t_exp);
            BoolArray public_low = fix.bool_op->output(sci::PUBLIC, low);
            BoolArray approx_low = approximate_public_less_than(fix, shifted, kSoftmaxTExp);
            BoolArray public_approx_low = fix.bool_op->output(sci::PUBLIC, approx_low);
            FixArray mux = fix.if_else(low, std::uint64_t(0), shifted);
            FixArray public_mux = fix.output(sci::PUBLIC, mux);
            FixArray trunc = truncate_keep_scale(fix, shifted, kSoftmaxExpIters);
            FixArray public_trunc = fix.output(sci::PUBLIC, trunc);

            std::vector<std::uint64_t> mutable_den0 = den0_share;
            std::vector<std::uint64_t> mutable_den1 = den1_share;
            FixArray den0 = fix.input(sci::ALICE, static_cast<int>(den_values.size()),
                                      mutable_den0.data(), false,
                                      kSoftmaxReciprocalEll, diag_scale);
            FixArray den1 = fix.input(sci::BOB, static_cast<int>(den_values.size()),
                                      mutable_den1.data(), false,
                                      kSoftmaxReciprocalEll, diag_scale);
            FixArray den = fix.add(den0, den1);
            FixArray one = fix.input(sci::ALICE, static_cast<int>(den_values.size()),
                                     1ULL << diag_scale, false,
                                     kSoftmaxReciprocalEll, diag_scale);
            FixArray recip(fix.party, static_cast<int>(den_values.size()), false,
                           kSoftmaxReciprocalEll, diag_scale);
            MathFunctions math(party, &iopack, &otpack);
            math.div(static_cast<int>(den_values.size()), one.data, den.data,
                     recip.data, kSoftmaxReciprocalEll, kSoftmaxReciprocalEll,
                     kSoftmaxReciprocalEll, diag_scale, diag_scale, diag_scale,
                     false, true);
            FixArray public_recip = fix.output(sci::PUBLIC, recip);

            constexpr int diag_product_ell = kSoftmaxExpEll + kSoftmaxReciprocalEll;
            FixArray known_mul = fix.mul(den, den, diag_product_ell);
            known_mul = fix.truncate_reduce(known_mul, diag_scale);
            FixArray public_known_mul = fix.output(sci::PUBLIC, known_mul);

            FixArray den_mul = fix.mul(den, recip, diag_product_ell);
            den_mul = fix.truncate_reduce(den_mul, diag_scale);
            FixArray public_mul_trunc = fix.output(sci::PUBLIC, den_mul);

            if (party == sci::ALICE) {
                opened_x.assign(public_x.data, public_x.data + public_x.size);
                opened_max.assign(public_max.data, public_max.data + public_max.size);
                opened_shifted.assign(public_shifted.data,
                                      public_shifted.data + public_shifted.size);
                opened_low.assign(public_low.data, public_low.data + public_low.size);
                opened_approx_low.assign(public_approx_low.data,
                                         public_approx_low.data + public_approx_low.size);
                opened_mux.assign(public_mux.data, public_mux.data + public_mux.size);
                opened_trunc.assign(public_trunc.data,
                                    public_trunc.data + public_trunc.size);
                opened_recip.assign(public_recip.data,
                                    public_recip.data + public_recip.size);
                opened_known_mul.assign(public_known_mul.data,
                                        public_known_mul.data + public_known_mul.size);
                opened_mul_trunc.assign(public_mul_trunc.data,
                                        public_mul_trunc.data + public_mul_trunc.size);
            }
            comm_out = iopack.get_comm() - comm_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    std::thread p0_thread(party_worker, sci::ALICE, std::ref(eptr0), std::ref(comm0));
    std::thread p1_thread(party_worker, sci::BOB, std::ref(eptr1), std::ref(comm1));
    p0_thread.join();
    p1_thread.join();
    if (eptr0) {
        std::rethrow_exception(eptr0);
    }
    if (eptr1) {
        std::rethrow_exception(eptr1);
    }

    std::cout << "===== SCI operation diagnostics =====\n";
    std::cout << "comm_total_mib=" << bytes_to_mib(comm0 + comm1) << "\n";
    std::cout << "batched_cot:";
    for (std::size_t i = 0; i < opened_cot_sender.size(); ++i) {
        const bool choice =
            (i == 1 || i == 3 || i == 4 || i == 6);
        const std::uint64_t corr =
            std::vector<std::uint64_t>{3, 5, 7, 11, 13, 17, 19, 23}[i];
        const std::uint64_t expected =
            (opened_cot_sender[i] + (choice ? corr : 0)) & ((1ULL << 16) - 1);
        const std::uint64_t actual = i < opened_cot_recv.size() ? opened_cot_recv[i] : 0;
        std::cout << " " << actual << "/" << expected;
    }
    std::cout << "\n";
    std::cout << "varlen_batched_cot:";
    const std::vector<int> var_msg_len = {52, 51, 50, 49};
    const std::vector<std::uint64_t> var_corr = {3, 5, 7, 11, 13, 17, 19, 23};
    for (std::size_t i = 0; i < opened_var_cot_sender.size(); ++i) {
        const bool choice =
            (i == 1 || i == 3 || i == 4 || i == 6);
        const int msg_len = var_msg_len[i / 2];
        const std::uint64_t mask = (1ULL << msg_len) - 1;
        const std::uint64_t expected =
            (opened_var_cot_sender[i] + (choice ? var_corr[i] : 0)) & mask;
        const std::uint64_t actual =
            i < opened_var_cot_recv.size() ? opened_var_cot_recv[i] : 0;
        std::cout << " " << actual << "/" << expected;
    }
    std::cout << "\n";
    std::cout << "reversed_batched_cot:";
    for (std::size_t i = 0; i < opened_rev_cot_sender.size(); ++i) {
        const bool choice =
            (i == 1 || i == 3 || i == 4 || i == 6);
        const std::uint64_t corr =
            std::vector<std::uint64_t>{3, 5, 7, 11, 13, 17, 19, 23}[i];
        const std::uint64_t expected =
            (opened_rev_cot_sender[i] + (choice ? corr : 0)) & ((1ULL << 16) - 1);
        const std::uint64_t actual =
            i < opened_rev_cot_recv.size() ? opened_rev_cot_recv[i] : 0;
        std::cout << " " << actual << "/" << expected;
    }
    std::cout << "\n";
    std::cout << "batched_got:";
    for (std::size_t i = 0; i < opened_got_recv.size(); ++i) {
        const bool choice = (i == 1 || i == 3 || i == 4 || i == 6);
        const std::uint64_t expected =
            choice ? (2000 + 31 * i) : (1000 + 17 * i);
        std::cout << " " << opened_got_recv[i] << "/" << expected;
    }
    std::cout << "\n";
    auto print_fixed = [](const char* name,
                          const std::vector<std::uint64_t>& data,
                          int ell,
                          int scale,
                          bool signed_value) {
        std::cout << name << ":";
        for (const std::uint64_t value : data) {
            std::cout << " " << std::setprecision(8)
                      << decode_fixed_from_ring(value, ell, scale, signed_value);
        }
        std::cout << "\n";
    };
    print_fixed("x", opened_x, diag_ell, diag_scale, true);
    print_fixed("row_max", opened_max, diag_ell, diag_scale, true);
    print_fixed("shifted", opened_shifted, diag_ell, diag_scale, true);
    std::cout << "low:";
    for (const std::uint8_t bit : opened_low) {
        std::cout << " " << static_cast<int>(bit);
    }
    std::cout << "\n";
    std::cout << "approx_low:";
    for (const std::uint8_t bit : opened_approx_low) {
        std::cout << " " << static_cast<int>(bit);
    }
    std::cout << "\n";
    print_fixed("mux_low_zero_else_shifted", opened_mux, diag_ell, diag_scale, true);
    print_fixed("truncate_keep_scale_shift6", opened_trunc, diag_ell, diag_scale, true);
    print_fixed("reciprocal", opened_recip, kSoftmaxReciprocalEll, diag_scale, false);
    print_fixed("known_den_square", opened_known_mul,
                kSoftmaxExpEll + kSoftmaxReciprocalEll - diag_scale,
                diag_scale, false);
    print_fixed("den_times_recip", opened_mul_trunc,
                kSoftmaxExpEll + kSoftmaxReciprocalEll - diag_scale,
                diag_scale, false);
    return 0;
}
#else
MpcSoftmaxResult run_bumblebee_style_softmax_mpc(
    const MpcQkScoreShares&,
    std::size_t,
    bool,
    bool,
    bool) {
    throw std::runtime_error("EzPC/SCI support is not enabled in this build");
}
#endif

std::string shell_quote(const std::string& value) {
    std::string quoted = "'";
    for (const char ch : value) {
        if (ch == '\'') {
            quoted += "'\\''";
        } else {
            quoted += ch;
        }
    }
    quoted += "'";
    return quoted;
}

void write_u64_binary_file(const std::filesystem::path& path,
                           const std::vector<std::uint64_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open " + path.string() + " for writing");
    }
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(std::uint64_t)));
    if (!out) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

std::vector<std::uint64_t> read_u64_binary_file(const std::filesystem::path& path,
                                                std::size_t expected_values) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open " + path.string() + " for reading");
    }
    const std::streamsize bytes = in.tellg();
    if (bytes < 0 ||
        static_cast<std::uint64_t>(bytes) != expected_values * sizeof(std::uint64_t)) {
        throw std::runtime_error("unexpected size for " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint64_t> data(expected_values);
    in.read(reinterpret_cast<char*>(data.data()), bytes);
    if (!in) {
        throw std::runtime_error("failed to read " + path.string());
    }
    return data;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

double parse_double_after_marker(const std::string& text,
                                 const std::string& marker,
                                 std::size_t search_from,
                                 bool* ok = nullptr) {
    if (ok != nullptr) {
        *ok = false;
    }
    const std::size_t pos = text.find(marker, search_from);
    if (pos == std::string::npos) {
        return 0.0;
    }
    const char* begin = text.c_str() + pos + marker.size();
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin) {
        return 0.0;
    }
    if (ok != nullptr) {
        *ok = true;
    }
    return value;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>>
parse_openbumblebee_link_entries(const std::string& text) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> entries;
    const std::string send_marker = "Link details: total send MiB ";
    const std::string recv_marker = "recv MiB ";
    std::size_t search_pos = 0;
    while (true) {
        const std::size_t send_pos = text.find(send_marker, search_pos);
        if (send_pos == std::string::npos) {
            break;
        }
        const char* send_begin = text.c_str() + send_pos + send_marker.size();
        char* send_end = nullptr;
        const double send_mib = std::strtod(send_begin, &send_end);
        if (send_end == send_begin) {
            search_pos = send_pos + send_marker.size();
            continue;
        }
        const std::size_t recv_pos =
            text.find(recv_marker, static_cast<std::size_t>(send_end - text.c_str()));
        if (recv_pos == std::string::npos) {
            break;
        }
        const char* recv_begin = text.c_str() + recv_pos + recv_marker.size();
        char* recv_end = nullptr;
        const double recv_mib = std::strtod(recv_begin, &recv_end);
        if (recv_end == recv_begin) {
            search_pos = recv_pos + recv_marker.size();
            continue;
        }
        entries.emplace_back(
            static_cast<std::uint64_t>(send_mib * 1024.0 * 1024.0),
            static_cast<std::uint64_t>(recv_mib * 1024.0 * 1024.0));
        search_pos = static_cast<std::size_t>(recv_end - text.c_str());
    }
    return entries;
}

OfflineOnlineProfile parse_spu_runtime_phase_profile(
    const std::string& text,
    double runner_wall_ms,
    std::uint64_t total_comm_bytes) {
    OfflineOnlineProfile profile;
    const auto link_entries = parse_openbumblebee_link_entries(text);
    if (link_entries.empty()) {
        profile.online_comm_bytes = total_comm_bytes;
    } else {
        for (std::size_t idx = 0; idx < link_entries.size(); ++idx) {
            const std::uint64_t entry_bytes =
                link_entries[idx].first + link_entries[idx].second;
            if (idx + 1 == link_entries.size()) {
                profile.online_comm_bytes += entry_bytes;
            } else {
                profile.offline_comm_bytes += entry_bytes;
            }
        }
    }
    const std::string prefix = "[Profiling] SPU execution ";
    const std::size_t pos = text.rfind(prefix);
    if (pos == std::string::npos) {
        profile.online_ms = runner_wall_ms;
        return profile;
    }

    bool ok_input = false;
    bool ok_exec = false;
    bool ok_output = false;
    bool ok_total = false;
    profile.spu_input_ms = 1000.0 * parse_double_after_marker(
        text, "input processing took ", pos, &ok_input);
    profile.spu_execution_ms = 1000.0 * parse_double_after_marker(
        text, "execution took ", pos, &ok_exec);
    profile.spu_output_ms = 1000.0 * parse_double_after_marker(
        text, "output processing took ", pos, &ok_output);
    profile.spu_total_ms = 1000.0 * parse_double_after_marker(
        text, "total time ", pos, &ok_total);
    if (ok_total) {
        profile.has_spu_runtime_profile = true;
        profile.online_ms = profile.spu_total_ms;
        profile.offline_ms = std::max(0.0, runner_wall_ms - profile.online_ms);
    } else if (ok_exec) {
        profile.has_spu_runtime_profile = true;
        profile.online_ms = profile.spu_execution_ms;
        profile.offline_ms = std::max(0.0, runner_wall_ms - profile.online_ms);
    } else {
        profile.online_ms = runner_wall_ms;
    }
    return profile;
}

void parse_openbumblebee_link_details(const std::string& text,
                                      MpcSoftmaxResult& result) {
    const auto entries = parse_openbumblebee_link_entries(text);
    if (entries.empty()) {
        return;
    }
    for (const auto& [send_bytes, recv_bytes] : entries) {
        result.softmax_comm_p0_bytes += send_bytes;
        result.softmax_comm_p1_bytes += recv_bytes;
    }
    result.softmax_comm_bytes =
        result.softmax_comm_p0_bytes + result.softmax_comm_p1_bytes;
}

void parse_openbumblebee_link_details(const std::string& text,
                                      MpcLayerNormResult& result) {
    const auto entries = parse_openbumblebee_link_entries(text);
    if (entries.empty()) {
        return;
    }
    for (const auto& [send_bytes, recv_bytes] : entries) {
        result.comm_p0_bytes += send_bytes;
        result.comm_p1_bytes += recv_bytes;
    }
    result.comm_bytes = result.comm_p0_bytes + result.comm_p1_bytes;
}

void parse_openbumblebee_link_details(const std::string& text,
                                      MpcGeluResult& result) {
    const auto entries = parse_openbumblebee_link_entries(text);
    if (entries.empty()) {
        return;
    }
    for (const auto& [send_bytes, recv_bytes] : entries) {
        result.comm_p0_bytes += send_bytes;
        result.comm_p1_bytes += recv_bytes;
    }
    result.comm_bytes = result.comm_p0_bytes + result.comm_p1_bytes;
}

MpcSoftmaxResult run_openbumblebee_spu_softmax_mpc(
    const MpcQkScoreShares& shares,
    std::size_t rows_to_eval,
    bool use_causal_mask) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    if (rows_to_eval == 0) {
        return {};
    }
    if (use_causal_mask) {
        throw std::runtime_error(
            "OpenBumbleBee/SPU raw-share softmax backend currently expects full BERT rows; "
            "use --softmax-no-causal-mask");
    }
    if (!std::filesystem::exists(kOpenBumbleBeeRawShareSoftmax)) {
        throw std::runtime_error(
            "OpenBumbleBee raw-share softmax runner is not built: " +
            std::string(kOpenBumbleBeeRawShareSoftmax));
    }

    MpcSoftmaxResult result;
    result.party_threads = 13;
    result.p0.rows = rows_to_eval;
    result.p0.cols = kSequenceLength;
    result.p0.ell = 64;
    result.p0.scale = kSoftmaxScaleBits;
    result.p0.signed_value = false;
    result.p1 = result.p0;

    const FixedSharePayload input_p0 =
        flatten_score_shares_to_spu_fm64(shares, true, rows_to_eval);
    const FixedSharePayload input_p1 =
        flatten_score_shares_to_spu_fm64(shares, false, rows_to_eval);
    const std::size_t values = rows_to_eval * kSequenceLength;

    const auto unique =
        std::to_string(static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::filesystem::path work_dir =
        std::filesystem::temp_directory_path() /
        ("transformer_ckks_spu_softmax_" + unique);
    std::filesystem::create_directories(work_dir);
    const std::filesystem::path in0 = work_dir / "input_p0.u64";
    const std::filesystem::path in1 = work_dir / "input_p1.u64";
    const std::filesystem::path out0 = work_dir / "output_p0.u64";
    const std::filesystem::path out1 = work_dir / "output_p1.u64";
    const std::filesystem::path log = work_dir / "spu_softmax.log";

    try {
        write_u64_binary_file(in0, input_p0.data);
        write_u64_binary_file(in1, input_p1.data);
        const std::string shape =
            std::to_string(rows_to_eval) + "," + std::to_string(kSequenceLength);
        const std::string runner_command =
            shell_quote(kOpenBumbleBeeRawShareSoftmax) +
            " --shape=" + shell_quote(shape) +
            " --input-share0=" + shell_quote(in0.string()) +
            " --input-share1=" + shell_quote(in1.string()) +
            " --output-share0=" + shell_quote(out0.string()) +
            " --output-share1=" + shell_quote(out1.string()) +
            " --fxp-fraction-bits=" + shell_quote(std::to_string(kSoftmaxScaleBits)) +
            " --fxp-exp-iters=" + shell_quote(std::to_string(kSoftmaxExpIters));
        const std::string command =
            "/bin/bash -lc " +
            shell_quote(
                "set -o pipefail; cd " + shell_quote(kOpenBumbleBeeRoot) +
                " && " + runner_command + " 2>&1 | tee " +
                shell_quote(log.string()));

        const auto start = std::chrono::steady_clock::now();
        const int status = std::system(command.c_str());
        result.wall_ms = elapsed_ms_between(start, std::chrono::steady_clock::now());
        if (status != 0) {
            throw std::runtime_error(
                "OpenBumbleBee/SPU raw-share softmax runner failed with status " +
                std::to_string(status));
        }
        const std::string log_text = read_text_file(log);
        parse_openbumblebee_link_details(log_text, result);
        result.phase_profile = parse_spu_runtime_phase_profile(
            log_text, result.wall_ms, result.softmax_comm_bytes);
        result.p0.data = read_u64_binary_file(out0, values);
        result.p1.data = read_u64_binary_file(out1, values);
        std::filesystem::remove_all(work_dir);
    } catch (...) {
        std::filesystem::remove_all(work_dir);
        throw;
    }
    return result;
}

MpcLayerNormResult run_openbumblebee_spu_layernorm_mpc(
    const MpcMatrixShares& residual_shares,
    const std::vector<double>& gamma,
    const std::vector<double>& beta) {
    if (!std::filesystem::exists(kOpenBumbleBeeRawShareLayerNorm)) {
        throw std::runtime_error(
            "OpenBumbleBee raw-share LayerNorm runner is not built: " +
            std::string(kOpenBumbleBeeRawShareLayerNorm));
    }

    MpcLayerNormResult result;
    result.p0.rows = kSequenceLength;
    result.p0.cols = kHiddenSize;
    result.p0.ell = 64;
    result.p0.scale = kSoftmaxScaleBits;
    result.p0.signed_value = true;
    result.p1 = result.p0;

    const FixedSharePayload input_p0 =
        flatten_transposed_matrix_shares_to_spu_fm64(residual_shares, true);
    const FixedSharePayload input_p1 =
        flatten_transposed_matrix_shares_to_spu_fm64(residual_shares, false);
    const auto gamma_shares =
        secret_share_vector_to_spu_fm64(gamma, 0x1A7E12010000ULL);
    const auto beta_shares =
        secret_share_vector_to_spu_fm64(beta, 0x1A7E12020000ULL);
    const std::size_t values = kSequenceLength * kHiddenSize;

    const auto unique =
        std::to_string(static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::filesystem::path work_dir =
        std::filesystem::temp_directory_path() /
        ("transformer_ckks_spu_layernorm_" + unique);
    std::filesystem::create_directories(work_dir);
    const std::filesystem::path in0 = work_dir / "input_p0.u64";
    const std::filesystem::path in1 = work_dir / "input_p1.u64";
    const std::filesystem::path gamma0 = work_dir / "gamma_p0.u64";
    const std::filesystem::path gamma1 = work_dir / "gamma_p1.u64";
    const std::filesystem::path beta0 = work_dir / "beta_p0.u64";
    const std::filesystem::path beta1 = work_dir / "beta_p1.u64";
    const std::filesystem::path out0 = work_dir / "output_p0.u64";
    const std::filesystem::path out1 = work_dir / "output_p1.u64";
    const std::filesystem::path log = work_dir / "spu_layernorm.log";

    try {
        write_u64_binary_file(in0, input_p0.data);
        write_u64_binary_file(in1, input_p1.data);
        write_u64_binary_file(gamma0, gamma_shares.first.data);
        write_u64_binary_file(gamma1, gamma_shares.second.data);
        write_u64_binary_file(beta0, beta_shares.first.data);
        write_u64_binary_file(beta1, beta_shares.second.data);
        const std::string shape =
            std::to_string(kSequenceLength) + "," + std::to_string(kHiddenSize);
        const std::string runner_command =
            shell_quote(kOpenBumbleBeeRawShareLayerNorm) +
            " --shape=" + shell_quote(shape) +
            " --input-share0=" + shell_quote(in0.string()) +
            " --input-share1=" + shell_quote(in1.string()) +
            " --gamma-share0=" + shell_quote(gamma0.string()) +
            " --gamma-share1=" + shell_quote(gamma1.string()) +
            " --beta-share0=" + shell_quote(beta0.string()) +
            " --beta-share1=" + shell_quote(beta1.string()) +
            " --output-share0=" + shell_quote(out0.string()) +
            " --output-share1=" + shell_quote(out1.string()) +
            " --eps=" + shell_quote("1e-12") +
            " --fxp-fraction-bits=" + shell_quote(std::to_string(kSoftmaxScaleBits)) +
            (kLayerNormAffineWeightsSecret ? std::string() :
                 std::string(" --public-gamma-beta"));
        const std::string command =
            "/bin/bash -lc " +
            shell_quote(
                "set -o pipefail; cd " + shell_quote(kOpenBumbleBeeRoot) +
                " && " + runner_command + " 2>&1 | tee " +
                shell_quote(log.string()));

        const auto start = std::chrono::steady_clock::now();
        const int status = std::system(command.c_str());
        result.wall_ms =
            elapsed_ms_between(start, std::chrono::steady_clock::now());
        if (status != 0) {
            throw std::runtime_error(
                "OpenBumbleBee/SPU raw-share LayerNorm runner failed with status " +
                std::to_string(status));
        }
        const std::string log_text = read_text_file(log);
        parse_openbumblebee_link_details(log_text, result);
        result.phase_profile = parse_spu_runtime_phase_profile(
            log_text, result.wall_ms, result.comm_bytes);
        result.p0.data = read_u64_binary_file(out0, values);
        result.p1.data = read_u64_binary_file(out1, values);
        std::filesystem::remove_all(work_dir);
    } catch (...) {
        std::filesystem::remove_all(work_dir);
        throw;
    }
    return result;
}

MpcGeluResult run_openbumblebee_spu_gelu_mpc(
    const MpcMatrixShares& input_shares,
    std::size_t rows,
    std::size_t cols) {
    if (!std::filesystem::exists(kOpenBumbleBeeRawShareGelu)) {
        throw std::runtime_error(
            "OpenBumbleBee raw-share GeLU runner is not built: " +
            std::string(kOpenBumbleBeeRawShareGelu));
    }

    MpcGeluResult result;
    result.p0.rows = rows;
    result.p0.cols = cols;
    result.p0.ell = 64;
    result.p0.scale = kSoftmaxScaleBits;
    result.p0.signed_value = true;
    result.p1 = result.p0;

    const FixedSharePayload input_p0 =
        flatten_matrix_shares_to_spu_fm64(
            input_shares, true, rows, cols, "GeLU");
    const FixedSharePayload input_p1 =
        flatten_matrix_shares_to_spu_fm64(
            input_shares, false, rows, cols, "GeLU");
    const std::size_t values = rows * cols;

    const auto unique =
        std::to_string(static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::filesystem::path work_dir =
        std::filesystem::temp_directory_path() /
        ("transformer_ckks_spu_gelu_" + unique);
    std::filesystem::create_directories(work_dir);
    const std::filesystem::path in0 = work_dir / "input_p0.u64";
    const std::filesystem::path in1 = work_dir / "input_p1.u64";
    const std::filesystem::path out0 = work_dir / "output_p0.u64";
    const std::filesystem::path out1 = work_dir / "output_p1.u64";
    const std::filesystem::path log = work_dir / "spu_gelu.log";

    try {
        write_u64_binary_file(in0, input_p0.data);
        write_u64_binary_file(in1, input_p1.data);
        const std::string shape =
            std::to_string(rows) + "," + std::to_string(cols);
        const std::string runner_command =
            shell_quote(kOpenBumbleBeeRawShareGelu) +
            " --shape=" + shell_quote(shape) +
            " --input-share0=" + shell_quote(in0.string()) +
            " --input-share1=" + shell_quote(in1.string()) +
            " --output-share0=" + shell_quote(out0.string()) +
            " --output-share1=" + shell_quote(out1.string()) +
            " --fxp-fraction-bits=" + shell_quote(std::to_string(kSoftmaxScaleBits));
        const std::string command =
            "/bin/bash -lc " +
            shell_quote(
                "set -o pipefail; cd " + shell_quote(kOpenBumbleBeeRoot) +
                " && " + runner_command + " 2>&1 | tee " +
                shell_quote(log.string()));

        const auto start = std::chrono::steady_clock::now();
        const int status = std::system(command.c_str());
        result.wall_ms =
            elapsed_ms_between(start, std::chrono::steady_clock::now());
        if (status != 0) {
            throw std::runtime_error(
                "OpenBumbleBee/SPU raw-share GeLU runner failed with status " +
                std::to_string(status));
        }
        const std::string log_text = read_text_file(log);
        parse_openbumblebee_link_details(log_text, result);
        result.phase_profile = parse_spu_runtime_phase_profile(
            log_text, result.wall_ms, result.comm_bytes);
        result.p0.data = read_u64_binary_file(out0, values);
        result.p1.data = read_u64_binary_file(out1, values);
        std::filesystem::remove_all(work_dir);
    } catch (...) {
        std::filesystem::remove_all(work_dir);
        throw;
    }
    return result;
}

MpcQkScoreShares make_synthetic_softmax_score_shares(std::size_t rows_to_eval) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    MpcQkScoreShares shares;
    shares.p0.assign(
        kNumHeadsForQk, HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    shares.p1.assign(
        kNumHeadsForQk, HostMatrix(kSequenceLength, std::vector<double>(kSequenceLength, 0.0)));
    std::uint64_t state = 0x51A7C0DEULL;
    for (std::size_t softmax_row = 0; softmax_row < rows_to_eval; ++softmax_row) {
        const std::size_t head = softmax_row / kSequenceLength;
        const std::size_t query = softmax_row % kSequenceLength;
        for (std::size_t key = 0; key < kSequenceLength; ++key) {
            const double centered = (static_cast<double>(key) - 63.5) / 28.0;
            const double wave = 0.18 * std::sin(0.17 * static_cast<double>(key) +
                                                0.11 * static_cast<double>(softmax_row));
            const double scaled_score = -0.95 * centered * centered + wave;
            const double unscaled_qk_score = scaled_score / kAttentionScoreScale;
            const double mask = sample_softmax_mask_share(state);
            shares.p0[head][key][query] = mask;
            shares.p1[head][key][query] = unscaled_qk_score - mask;
        }
    }
    return shares;
}

int run_softmax_microbenchmark(std::size_t rows_to_eval,
                               bool use_he_batched_mul,
                               bool use_approx_less,
                               bool use_causal_mask,
                               bool use_openbumblebee_spu) {
    rows_to_eval = clamp_softmax_rows(rows_to_eval);
    if (rows_to_eval == 0) {
        throw std::invalid_argument("softmax microbenchmark needs at least one row");
    }
#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
    if (!use_openbumblebee_spu) {
        prewarm_reusable_sci_runtime_pool(1);
    }
#endif
    const MpcQkScoreShares shares = make_synthetic_softmax_score_shares(rows_to_eval);
    const auto reference =
        softmax_reference_from_mpc_scores(shares, rows_to_eval, use_causal_mask);
    const auto softmax = use_openbumblebee_spu
        ? run_openbumblebee_spu_softmax_mpc(shares, rows_to_eval, use_causal_mask)
        : run_bumblebee_style_softmax_mpc(
            shares, rows_to_eval, use_he_batched_mul, use_approx_less, use_causal_mask);
    const auto opened = open_softmax_payloads_to_transposed_scores(softmax.p0, softmax.p1);
    const ScoreErrorStats stats =
        compare_score_batches_selected_rows(opened, reference, rows_to_eval);

    std::cout << "===== "
              << (use_openbumblebee_spu
                  ? "OpenBumbleBee/SPU raw-share softmax microbenchmark"
                  : "BumbleBee-style EzPC/SCI softmax microbenchmark")
              << " =====\n";
    std::cout << "rows=" << rows_to_eval
              << ", cols=" << kSequenceLength
              << ", ell=" << softmax.p0.ell
              << ", f=" << softmax.p0.scale
              << ", T_exp=" << kSoftmaxTExp
              << ", n=" << kSoftmaxExpIters
              << ", mul_backend="
              << (use_openbumblebee_spu
                  ? "openbumblebee_spu_cheetah"
                  : (use_he_batched_mul ? "bfv_crt_ole" : "sci"))
              << ", party_threads=" << softmax.party_threads
              << ", exp_ring=" << (softmax_wide_exp_ring() ? "wide40" : "narrow20")
              << ", product_trunc="
              << (softmax_approx_product_trunc() ? "approx_local" : "secure_sci")
              << ", less_backend="
              << (use_approx_less ? "approx_ell32_f12" : "full_ell40_f18")
              << ", mask=" << (use_causal_mask ? "causal" : "none") << "\n";
    std::cout << std::fixed << std::setprecision(3)
              << "softmax_he_backend_setup_excluded_ms=" << softmax.he_backend_setup_ms << "\n"
              << "softmax_protocol_time_ms=" << softmax.wall_ms << "\n"
              << "softmax_protocol_comm_mib="
              << bytes_to_mib(softmax.softmax_comm_bytes) << "\n";
    if (use_openbumblebee_spu) {
        if (g_emit_offline_online_breakdown) {
            std::cout << "softmax_comm_profile=see OpenBumbleBee Link details above\n";
        }
    } else if (g_emit_offline_online_breakdown) {
        std::cout << "softmax_comm_p0_mib=" << bytes_to_mib(softmax.softmax_comm_p0_bytes) << "\n"
                  << "softmax_comm_p1_mib=" << bytes_to_mib(softmax.softmax_comm_p1_bytes) << "\n"
                  << "softmax_comm_total_mib=" << bytes_to_mib(softmax.softmax_comm_bytes) << "\n";
    }
    std::cout << std::defaultfloat;
    if (!use_openbumblebee_spu && g_emit_offline_online_breakdown) {
        print_softmax_stage_breakdown(softmax);
        print_bfv_ole_fine_profile(softmax);
    }
    print_score_error("softmax opened shares vs plaintext reference", stats);
    return stats.max_abs_error < 2.5e-2 ? 0 : 1;
}

void print_projection_summary(const ProjectionResult& result) {
    std::cout << result.name
              << ": RLWE->MLWE=" << std::fixed << std::setprecision(3)
              << micros_to_ms(result.timings.rlwe_to_mlwe_micros) << " ms"
              << ", UB=" << micros_to_ms(result.timings.ub_micros) << " ms"
              << ", UA=" << micros_to_ms(result.timings.ua_micros) << " ms"
              << ", MLWE rescale=" << micros_to_ms(result.timings.mlwe_rescale_micros) << " ms"
              << ", MLWE->RLWE=" << micros_to_ms(result.timings.mlwe_to_rlwe_micros) << " ms"
              << ", branch total=" << micros_to_ms(result.total_micros) << " ms"
              << std::defaultfloat << std::endl;
}


struct MlweProjectionResult {
    std::string name;
    PtCtTimingStats timings;
    long long total_micros = 0;
    ErrorStats error;
    MlweMatrixCiphertext output_mlwe;
    bool ok = false;
    std::string error_message;
};


void print_mlwe_projection_summary(const MlweProjectionResult& result) {
    std::cout << result.name
              << ": RLWE->MLWE=" << std::fixed << std::setprecision(3)
              << micros_to_ms(result.timings.rlwe_to_mlwe_micros) << " ms"
              << ", UB=" << micros_to_ms(result.timings.ub_micros) << " ms"
              << ", UA=" << micros_to_ms(result.timings.ua_micros) << " ms"
              << ", MLWE rescale=" << micros_to_ms(result.timings.mlwe_rescale_micros) << " ms"
              << ", MLWE->RLWE ModPack deferred"
              << ", branch total=" << micros_to_ms(result.total_micros) << " ms"
              << std::defaultfloat << std::endl;
}

void run_projection_to_mlwe(
    const ProjectionSpec& spec,
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& input_mlwe,
    const MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    bool branch_openmp,
    int branch_threads,
    const PtCtTimingStats& input_decomp_timing,
    MlweProjectionResult& result) {
    result.name = spec.name;
    result.timings.rlwe_to_mlwe_micros = input_decomp_timing.rlwe_to_mlwe_micros;

    try {
#if defined(_OPENMP)
        if (branch_openmp) {
            omp_set_dynamic(0);
            omp_set_num_threads(branch_threads);
        }
#endif
        const auto total_start = std::chrono::steady_clock::now();
        if (spec.encoded_weight != nullptr) {
            result.output_mlwe = ckks_matrix::multiply_encoded_plain_mlwe_matrix_timed(
                context, input_mlwe, *spec.encoded_weight, shape,
                rows_per_ciphertext, branch_openmp, &result.timings);
        } else {
            result.output_mlwe = ckks_matrix::multiply_plain_mlwe_matrix_timed(
                context, input_mlwe, *spec.weight_transposed, shape,
                rows_per_ciphertext, branch_openmp, &result.timings);
        }

        (void)secret_key;
        result.error = {};
        result.total_micros = elapsed_micros(total_start);
        result.ok = true;
    }
    catch (const std::exception& e) {
        result.ok = false;
        result.error_message = e.what();
    }
}


bool has_arg_prefix(int argc, char** argv, const std::string& prefix) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]).rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

}  // namespace

int TRANSFORMER_CKKS_ENTRYPOINT(int argc, char** argv) {
    try {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        openblas_set_num_threads(1);
#endif
        static_assert(kNumHeadsForQk * kHeadDimForQk == kHiddenSize, "invalid head layout");
        static_assert(kSequenceLength == 2 * kBlockDimForQk, "QK demo expects 2x2 blocks");
        const bool sequential_projections = has_arg(argc, argv, "--sequential-projections");
        const bool use_ccmm_mpc_pretranspose_right =
            has_arg(argc, argv, "--ccmm-pretranspose-right") ||
            has_arg(argc, argv, "--qk-pretranspose-right");
        const bool use_qk_mpc_pretranspose = use_ccmm_mpc_pretranspose_right;
        g_emit_offline_online_breakdown = has_arg(argc, argv, "--profile-offline-online");
        g_emit_bridge_debug_breakdown = g_emit_offline_online_breakdown;
        g_enable_localhost_bridge_transport =
            !has_arg(argc, argv, "--no-localhost-bridge-transport");
#if USE_VOLE
        bool use_he_batched_softmax_mul = false;
#else
        bool use_he_batched_softmax_mul = true;
#endif
        if (has_arg(argc, argv, "--softmax-sci-mul")) {
            use_he_batched_softmax_mul = false;
        }
        if (has_arg(argc, argv, "--softmax-he-mul")) {
            use_he_batched_softmax_mul = true;
        }
        if (has_arg(argc, argv, "--softmax-time-optimized")) {
            use_he_batched_softmax_mul = true;
        }
        if (has_arg(argc, argv, "--softmax-comm-optimized")) {
            use_he_batched_softmax_mul = false;
        }
        const bool use_openbumblebee_spu_softmax =
            has_arg(argc, argv, "--softmax-spu-openbumblebee");
        bool use_approx_softmax_less = true;
        if (has_arg(argc, argv, "--softmax-full-less")) {
            use_approx_softmax_less = false;
        }
        if (has_arg(argc, argv, "--softmax-approx-less")) {
            use_approx_softmax_less = true;
        }
        bool use_causal_softmax_mask = true;
        if (has_arg(argc, argv, "--softmax-no-causal-mask")) {
            use_causal_softmax_mask = false;
        }
        if (has_arg(argc, argv, "--softmax-causal-mask")) {
            use_causal_softmax_mask = true;
        }
        g_softmax_party_threads = parse_positive_int_arg(
            argc, argv, "--softmax-party-threads=", kDefaultSoftmaxPartyThreads);
        g_softmax_wide_exp_ring = false;
        if (has_arg(argc, argv, "--softmax-wide-exp-ring")) {
            g_softmax_wide_exp_ring = true;
        }
        if (has_arg(argc, argv, "--softmax-narrow-exp-ring")) {
            g_softmax_wide_exp_ring = false;
        }
        g_softmax_approx_product_trunc = false;
        if (has_arg(argc, argv, "--softmax-secure-product-trunc")) {
            g_softmax_approx_product_trunc = false;
        }
        if (has_arg(argc, argv, "--softmax-approx-product-trunc")) {
            g_softmax_approx_product_trunc = true;
        }
        const bool run_ffn_down_projection =
            has_arg(argc, argv, "--ffn-down-projection") ||
            has_arg(argc, argv, "--full-encoder-layer");
        const bool run_ffn_gelu =
            has_arg(argc, argv, "--ffn-gelu") ||
            has_arg(argc, argv, "--full-encoder-layer") ||
            run_ffn_down_projection;
        const bool run_ffn_up_projection =
            has_arg(argc, argv, "--ffn-up-projection") ||
            has_arg(argc, argv, "--full-encoder-layer") ||
            run_ffn_gelu;
        const bool run_attention_layernorm =
            has_arg(argc, argv, "--attention-layernorm") ||
            has_arg(argc, argv, "--full-attention") ||
            run_ffn_up_projection;
        const bool softmax_rows_explicit =
            has_arg_prefix(argc, argv, "--softmax-rows=");
        const std::size_t requested_softmax_rows =
            parse_softmax_rows_arg(argc, argv, kDefaultSoftmaxRows);
        const std::size_t softmax_rows =
            run_attention_layernorm && !softmax_rows_explicit
                ? attention_softmax_row_count()
                : requested_softmax_rows;
        if (run_attention_layernorm &&
            softmax_rows != attention_softmax_row_count()) {
            throw std::invalid_argument(
                "LayerNorm requires the complete attention output; use --softmax-rows=2048 "
                "or omit --softmax-rows with --attention-layernorm");
        }
        const bool run_attention_output_projection =
            has_arg(argc, argv, "--attention-output-projection") ||
            has_arg(argc, argv, "--full-attention") ||
            run_ffn_up_projection ||
            run_attention_layernorm;
        const bool run_attention_value =
            has_arg(argc, argv, "--attention-value") ||
            has_arg(argc, argv, "--full-attention") ||
            run_attention_output_projection;
        if (has_arg(argc, argv, "--sci-op-diagnostics")) {
            return run_sci_op_diagnostics();
        }
        if (has_arg(argc, argv, "--softmax-microbench")) {
            return run_softmax_microbenchmark(
                softmax_rows, use_he_batched_softmax_mul, use_approx_softmax_less,
                use_causal_softmax_mask, use_openbumblebee_spu_softmax);
        }

        const std::vector<int> coeff_modulus_bits = {60, 40, 60};
        const long double input_scale = std::ldexp(1.0L, kInputScaleBits);
        const std::size_t rows_per_ciphertext = kPolyModulusDegree / kSequenceLength;
        const MatmulShape qk_projection_shape{kHiddenSize, kHiddenSize, kSequenceLength};

        std::cout << "===== Transformer-CKKS BERT-large K*Q^T transposed attention scores =====\n";
        std::cout << "Projection computes W^T * H^T -> Q^T/K^T/V^T, each 1024x128.\n";
        std::cout << "KQ^T tiling computes 16 heads * 4 blocks = " << kQkBlockProducts
                  << " batch CCMM products of 64x64 matrices.\n";
        std::cout << "No 128x128 zero-padding is used for QK.\n";
        std::cout << "Softmax runs after K*Q^T for " << softmax_rows
                  << " selected row(s); final attention-value stage "
                  << (run_attention_value ? "is enabled" : "remains disabled")
                  << "; W_O output projection "
                  << (run_attention_output_projection ? "is enabled" : "remains disabled")
                  << "; LayerNorm "
                  << (run_attention_layernorm ? "is enabled" : "remains disabled")
                  << "; FFN up projection "
                  << (run_ffn_up_projection ? "is enabled" : "remains disabled")
                  << "; GeLU "
                  << (run_ffn_gelu ? "is enabled" : "remains disabled")
                  << "; FFN down projection "
                  << (run_ffn_down_projection ? "is enabled.\n" : "remains disabled.\n");
        std::cout << "Softmax multiplication backend: "
                  << (use_openbumblebee_spu_softmax
                      ? "OpenBumbleBee/SPU CHEETAH"
                      : (use_he_batched_softmax_mul ? "BFV/CRT batched OLE" : "SCI FixOp"))
                  << "; softmax party threads: " << softmax_party_threads()
                  << "; exp ring: " << (softmax_wide_exp_ring() ? "wide40" : "narrow20")
                  << "; product trunc: "
                  << (softmax_approx_product_trunc() ? "approx local" : "secure SCI")
                  << "; exp clip less-than: "
                  << (use_approx_softmax_less ? "approx ell=32 f=12" : "full ell=40 f=18")
                  << "; mask: " << (use_causal_softmax_mask ? "causal" : "none")
                  << ".\n";
        std::cout << "N=" << kPolyModulusDegree
                  << ", coeff_modulus_bits=" << modulus_bits_to_string(coeff_modulus_bits)
                  << ", input_scale=2^" << kInputScaleBits
                  << ", sequential_projections=" << (sequential_projections ? "true" : "false") << "\n";
        std::cout << "Profile mode: BumbleBee-style end-to-end protocol metrics "
                  << "(keygen/base OT and model/weight loading excluded); "
                  << "offline/online and fine-grained breakdown "
                  << (g_emit_offline_online_breakdown ? "enabled" : "disabled")
                  << "; localhost bridge transport "
                  << (g_enable_localhost_bridge_transport ? "enabled" : "disabled")
                  << ".\n";
        print_ckks_params_summary(
            coeff_modulus_bits, kInputScaleBits, rows_per_ciphertext);

        const auto preprocess_start = std::chrono::steady_clock::now();
        ckks_matrix::Options options;
        options.poly_modulus_degree = kPolyModulusDegree;
        options.scale_bits = kInputScaleBits;
        options.coeff_modulus_bits = coeff_modulus_bits;
        auto context = ckks_matrix::make_ckks_context(options);
        std::cout << "Actual first-level modulus bits: "
                  << modulus_bits_to_string(first_level_modulus_bits(context)) << "\n";

        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);

        std::cout << "Generating ModPack switching keys for Q/K projection...\n";
        const auto modpack_keys = ckks_matrix::create_mod_pack_switching_keys(
            context, secret_key, rows_per_ciphertext);

        const auto galois_elts = ckks_matrix::rlwe_batch_cmt_galois_elts(
            kPolyModulusDegree, kBlockDimForQk);
        std::cout << "Generating " << galois_elts.size()
                  << " batch-CMT Galois keys for dim=64...\n";
        seal::GaloisKeys galois_keys;
        keygen.create_galois_keys(galois_elts, galois_keys);
        std::cout << "Generating relinearization keys for batch CCMM...\n";
        seal::RelinKeys relin_keys;
        keygen.create_relin_keys(relin_keys);

        std::cout << "Preprocessing synthetic BERT-large Q/K/V"
                  << (run_attention_output_projection ? "/W_O" : "")
                  << (run_ffn_up_projection ? "/W_1" : "")
                  << (run_ffn_down_projection ? "/W_2" : "")
                  << " weights...\n";
        const HostMatrix wq = make_deterministic_matrix(
            kHiddenSize, kHiddenSize, 0x515155ULL, 0.03125);
        const HostMatrix wk = make_deterministic_matrix(
            kHiddenSize, kHiddenSize, 0x4B4B55ULL, 0.03125);
        const HostMatrix wv = make_deterministic_matrix(
            kHiddenSize, kHiddenSize, 0x565655ULL, 0.03125);
        HostMatrix wo;
        HostMatrix w1;
        HostMatrix w2;
        const HostMatrix wq_transposed = transpose_matrix(wq);
        const HostMatrix wk_transposed = transpose_matrix(wk);
        const HostMatrix wv_transposed = transpose_matrix(wv);
        HostMatrix wo_transposed;
        HostMatrix w1_transposed;
        HostMatrix w2_transposed;
        if (run_attention_output_projection) {
            wo = make_deterministic_matrix(
                kHiddenSize, kHiddenSize, 0x4F4F55ULL, 0.03125);
            wo_transposed = transpose_matrix(wo);
        }
        if (run_ffn_up_projection) {
            w1 = make_deterministic_matrix(
                kHiddenSize, kIntermediateSize, 0xF1F155ULL, 0.03125);
            w1_transposed = transpose_matrix(w1);
        }
        if (run_ffn_down_projection) {
            w2 = make_deterministic_matrix(
                kIntermediateSize, kHiddenSize, 0xF2F255ULL, 0.03125);
            w2_transposed = transpose_matrix(w2);
        }
        const auto first_level_moduli = ckks_matrix::coeff_moduli(context, context.first_parms_id());
        const long double ptct_plain_scale = static_cast<long double>(first_level_moduli.back());
        const std::vector<int64_t> wq_encoded =
            ckks_matrix::encode_plain_matrix_for_blas(wq_transposed, ptct_plain_scale);
        const std::vector<int64_t> wk_encoded =
            ckks_matrix::encode_plain_matrix_for_blas(wk_transposed, ptct_plain_scale);
        const std::vector<int64_t> wv_encoded =
            ckks_matrix::encode_plain_matrix_for_blas(wv_transposed, ptct_plain_scale);
        std::vector<int64_t> wo_encoded;
        if (run_attention_output_projection) {
            wo_encoded = ckks_matrix::encode_plain_matrix_for_blas(
                wo_transposed, ptct_plain_scale);
        }
        std::vector<int64_t> w1_encoded;
        if (run_ffn_up_projection) {
            w1_encoded = ckks_matrix::encode_plain_matrix_for_blas(
                w1_transposed, ptct_plain_scale);
        }
        std::vector<int64_t> w2_encoded;
        if (run_ffn_down_projection) {
            w2_encoded = ckks_matrix::encode_plain_matrix_for_blas(
                w2_transposed, ptct_plain_scale);
        }
        const SincPackingPrecompute qk_sinc_precompute =
            make_sinc_packing_precompute(context, kBlockDimForQk);
        const auto qk_block_indices = make_kq_block_tiling_indices();
        FreshZeroCiphertextPool qk_zero_pool = make_fresh_zero_ciphertext_pool(
            context, public_key, 2 * kBlockDimForQk, static_cast<double>(input_scale));
        std::cout << "EzPC/SCI softmax context will reuse the BumbleBee-style 2PC runtime.\n";
        const long long preprocessing_micros = elapsed_micros(preprocess_start);
        std::cout << "Preprocessing time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(preprocessing_micros) << " ms" << std::defaultfloat << "\n";
#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
        std::cout << "Prewarming SCI runtime/base OT outside measured protocol stages...\n";
        prewarm_reusable_sci_runtime_pool(1);
#endif

        std::cout << "Generating synthetic BERT-large activation...\n";
        const HostMatrix input = make_deterministic_matrix(
            kSequenceLength, kHiddenSize, 0xBEEFUL, 0.125);
        const HostMatrix input_transposed = transpose_matrix(input);
        const HostMatrix expected_q_transposed = multiply_left_plain(wq_transposed, input_transposed);
        const HostMatrix expected_k_transposed = multiply_left_plain(wk_transposed, input_transposed);
        const HostMatrix expected_v_transposed = multiply_left_plain(wv_transposed, input_transposed);

        std::cout << "Encrypting pre-transposed input H^T with coefficient packing...\n";
        auto encrypted_input = ckks_matrix::encrypt_matrix_strips(
            context, public_key, input_transposed, rows_per_ciphertext, input_scale);
        ckks_matrix::print_ciphertext_chain(
            context, "Encrypted H^T strip[0]", encrypted_input.front());
        print_ckks_chain_stage(
            context, "input_h_transposed_rlwe_after_encrypt",
            encrypted_input.front());

        PtCtTimingStats input_decomp_timing;
        std::cout << "Converting shared H^T from RLWE to MLWE once...\n";
        MlweMatrixCiphertext input_mlwe = ckks_matrix::decompose_rlwe_to_mlwe_timed(
            context, encrypted_input, qk_projection_shape, rows_per_ciphertext,
            &input_decomp_timing);
        print_pipeline_metric("input_rlwe_to_mlwe",
                              micros_to_ms(input_decomp_timing.rlwe_to_mlwe_micros),
                              0, 0.0, 0.0);

        MlweProjectionResult q_result;
        MlweProjectionResult k_result;
        MlweProjectionResult v_result;
        ProjectionSpec q_spec{"Q", &wq_transposed, &expected_q_transposed, &wq_encoded};
        ProjectionSpec k_spec{"K", &wk_transposed, &expected_k_transposed, &wk_encoded};
        ProjectionSpec v_spec{"V", &wv_transposed, &expected_v_transposed, &wv_encoded};

        std::cout << "Launching Q, K and V projection"
                  << (sequential_projections ? " sequentially...\n" : " threads...\n");
        const auto projection_start = std::chrono::steady_clock::now();
        if (sequential_projections) {
            run_projection_to_mlwe(q_spec, context, secret_key, input_mlwe,
                                   qk_projection_shape, rows_per_ciphertext,
                                   false, 1, input_decomp_timing, q_result);
            run_projection_to_mlwe(k_spec, context, secret_key, input_mlwe,
                                   qk_projection_shape, rows_per_ciphertext,
                                   false, 1, input_decomp_timing, k_result);
            run_projection_to_mlwe(v_spec, context, secret_key, input_mlwe,
                                   qk_projection_shape, rows_per_ciphertext,
                                   false, 1, input_decomp_timing, v_result);
        } else {
            std::thread q_worker(run_projection_to_mlwe, std::cref(q_spec),
                                 std::cref(context), std::cref(secret_key),
                                 std::cref(input_mlwe),
                                 std::cref(qk_projection_shape), rows_per_ciphertext,
                                 false, 1, std::cref(input_decomp_timing), std::ref(q_result));
            std::thread k_worker(run_projection_to_mlwe, std::cref(k_spec),
                                 std::cref(context), std::cref(secret_key),
                                 std::cref(input_mlwe),
                                 std::cref(qk_projection_shape), rows_per_ciphertext,
                                 false, 1, std::cref(input_decomp_timing), std::ref(k_result));
            std::thread v_worker(run_projection_to_mlwe, std::cref(v_spec),
                                 std::cref(context), std::cref(secret_key),
                                 std::cref(input_mlwe),
                                 std::cref(qk_projection_shape), rows_per_ciphertext,
                                 false, 1, std::cref(input_decomp_timing), std::ref(v_result));
            q_worker.join();
            k_worker.join();
            v_worker.join();
        }
        const long long projection_micros = elapsed_micros(projection_start);

        if (!q_result.ok || !k_result.ok || !v_result.ok) {
            if (!q_result.ok) {
                std::cerr << "Q failed: " << q_result.error_message << "\n";
            }
            if (!k_result.ok) {
                std::cerr << "K failed: " << k_result.error_message << "\n";
            }
            if (!v_result.ok) {
                std::cerr << "V failed: " << v_result.error_message << "\n";
            }
            return 1;
        }

        std::cout << "Q/K/V projection wall time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(projection_micros) << " ms\n" << std::defaultfloat;
        print_mlwe_projection_summary(q_result);
        print_mlwe_projection_summary(k_result);
        print_mlwe_projection_summary(v_result);
        const ErrorStats q_mlwe_error = compare_matrices(
            ckks_matrix::decrypt_matrix_mlwe(
                context, secret_key, q_result.output_mlwe, rows_per_ciphertext),
            expected_q_transposed);
        const ErrorStats k_mlwe_error = compare_matrices(
            ckks_matrix::decrypt_matrix_mlwe(
                context, secret_key, k_result.output_mlwe, rows_per_ciphertext),
            expected_k_transposed);
        const ErrorStats v_mlwe_error = compare_matrices(
            ckks_matrix::decrypt_matrix_mlwe(
                context, secret_key, v_result.output_mlwe, rows_per_ciphertext),
            expected_v_transposed);
        print_pipeline_metric("q_projection_mlwe",
                              micros_to_ms(q_result.total_micros), 0,
                              q_mlwe_error.mse, q_mlwe_error.max_abs_error);
        print_pipeline_metric("k_projection_mlwe",
                              micros_to_ms(k_result.total_micros), 0,
                              k_mlwe_error.mse, k_mlwe_error.max_abs_error);
        print_pipeline_metric("v_projection_mlwe",
                              micros_to_ms(v_result.total_micros), 0,
                              v_mlwe_error.mse, v_mlwe_error.max_abs_error);

        std::cout << "Packing Q/K/V MLWE states to ordinary coefficient-packed RLWE with Algorithm 2 ModPack...\n";
        PtCtTimingStats q_modpack_timings;
        PtCtTimingStats k_modpack_timings;
        PtCtTimingStats v_modpack_timings;
        const auto q_coeff_rlwe = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, q_result.output_mlwe, modpack_keys, rows_per_ciphertext,
            false, &q_modpack_timings);
        const auto k_coeff_rlwe = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, k_result.output_mlwe, modpack_keys, rows_per_ciphertext,
            false, &k_modpack_timings);
        const auto v_coeff_rlwe = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, v_result.output_mlwe, modpack_keys, rows_per_ciphertext,
            false, &v_modpack_timings);
        std::cout << "Q MLWE->RLWE ModPack time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(q_modpack_timings.mlwe_to_rlwe_micros) << " ms\n";
        std::cout << "K MLWE->RLWE ModPack time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(k_modpack_timings.mlwe_to_rlwe_micros) << " ms"
                  << std::defaultfloat << "\n";
        std::cout << "V MLWE->RLWE ModPack time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(v_modpack_timings.mlwe_to_rlwe_micros) << " ms"
                  << std::defaultfloat << "\n";
        ckks_matrix::print_ciphertext_chain(context, "Q coefficient-packed RLWE strip[0]", q_coeff_rlwe.front());
        ckks_matrix::print_ciphertext_chain(context, "K coefficient-packed RLWE strip[0]", k_coeff_rlwe.front());
        ckks_matrix::print_ciphertext_chain(context, "V coefficient-packed RLWE strip[0]", v_coeff_rlwe.front());
        print_ckks_chain_stage(context, "q_projection_after_mlwe_modpack", q_coeff_rlwe.front());
        print_ckks_chain_stage(context, "k_projection_after_mlwe_modpack", k_coeff_rlwe.front());
        print_ckks_chain_stage(context, "v_projection_after_mlwe_modpack", v_coeff_rlwe.front());
        const ErrorStats q_modpack_error = compare_matrices(
            decrypt_coeff_rlwe_matrix(
                context, secret_key, q_coeff_rlwe,
                qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
                rows_per_ciphertext),
            expected_q_transposed);
        const ErrorStats k_modpack_error = compare_matrices(
            decrypt_coeff_rlwe_matrix(
                context, secret_key, k_coeff_rlwe,
                qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
                rows_per_ciphertext),
            expected_k_transposed);
        const ErrorStats v_modpack_error = compare_matrices(
            decrypt_coeff_rlwe_matrix(
                context, secret_key, v_coeff_rlwe,
                qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
                rows_per_ciphertext),
            expected_v_transposed);
        print_pipeline_metric("q_mlwe_to_rlwe_modpack",
                              micros_to_ms(q_modpack_timings.mlwe_to_rlwe_micros), 0,
                              q_modpack_error.mse, q_modpack_error.max_abs_error);
        print_pipeline_metric("k_mlwe_to_rlwe_modpack",
                              micros_to_ms(k_modpack_timings.mlwe_to_rlwe_micros), 0,
                              k_modpack_error.mse, k_modpack_error.max_abs_error);
        print_pipeline_metric("v_mlwe_to_rlwe_modpack",
                              micros_to_ms(v_modpack_timings.mlwe_to_rlwe_micros), 0,
                              v_modpack_error.mse, v_modpack_error.max_abs_error);

        const auto q_shares = secure_coeff_rlwe_to_mpc_matrix_shares(
            context, public_key, secret_key, q_coeff_rlwe,
            qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
            rows_per_ciphertext, 0x51510000ULL, "Q");
        const auto k_shares = secure_coeff_rlwe_to_mpc_matrix_shares(
            context, public_key, secret_key, k_coeff_rlwe,
            qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
            rows_per_ciphertext, 0x4B4B0000ULL, "K");
        const auto v_shares = secure_coeff_rlwe_to_mpc_matrix_shares(
            context, public_key, secret_key, v_coeff_rlwe,
            qk_projection_shape.plaintext_rows, qk_projection_shape.ciphertext_cols,
            rows_per_ciphertext, 0x56560000ULL, "V");
        const ErrorStats q_mpc_error = compare_matrices(
            combine_matrix_shares(q_shares), expected_q_transposed);
        const ErrorStats k_mpc_error = compare_matrices(
            combine_matrix_shares(k_shares), expected_k_transposed);
        const ErrorStats v_mpc_error = compare_matrices(
            combine_matrix_shares(v_shares), expected_v_transposed);
        print_pipeline_metric("q_rlwe_to_mpc", q_shares.wall_ms,
                              q_shares.comm_bytes,
                              q_mpc_error.mse, q_mpc_error.max_abs_error,
                              phase_from_mpc_matrix_shares(q_shares));
        print_pipeline_metric("k_rlwe_to_mpc", k_shares.wall_ms,
                              k_shares.comm_bytes,
                              k_mpc_error.mse, k_mpc_error.max_abs_error,
                              phase_from_mpc_matrix_shares(k_shares));
        print_pipeline_metric("v_rlwe_to_mpc", v_shares.wall_ms,
                              v_shares.comm_bytes,
                              v_mpc_error.mse, v_mpc_error.max_abs_error,
                              phase_from_mpc_matrix_shares(v_shares));

        const auto qk_plaintext_reference = kq_scores_from_transposed(
            expected_q_transposed, expected_k_transposed);

        std::vector<HostMatrix> left_blocks_p0;
        std::vector<HostMatrix> right_blocks_p0;
        std::vector<HostMatrix> left_blocks_p1;
        std::vector<HostMatrix> right_blocks_p1;
        make_kq_block_batches(q_shares.p0, k_shares.p0, qk_block_indices,
                              left_blocks_p0, right_blocks_p0);
        make_kq_block_batches(q_shares.p1, k_shares.p1, qk_block_indices,
                              left_blocks_p1, right_blocks_p1);
        std::vector<ComplexMatrix> left_complex_p0;
        std::vector<ComplexMatrix> right_complex_p0;
        std::vector<ComplexMatrix> left_complex_p1;
        std::vector<ComplexMatrix> right_complex_p1;
        make_kq_complex_block_batches(left_blocks_p0, right_blocks_p0,
                                      left_complex_p0, right_complex_p0);
        make_kq_complex_block_batches(left_blocks_p1, right_blocks_p1,
                                      left_complex_p1, right_complex_p1);

        std::cout << "Secure CKKScoeff->MPC->CKKSSinC bridge: P0 sees only masked Q/K polynomials; "
                  << "SinC/block-tiling is applied locally to each party share.\n";
        std::cout << "QK orientation: K^T is materialized as K, then batch-CCMM computes K * Q^T.\n";
        std::cout << "Packing order per head: (A0,B0), (A0,B1), (A1,B0), (A1,B1).\n";
        std::cout << "Complex SinC packing folds each head into two complex slots: "
                  << "(A0+i*A1)*B0 and (A0+i*A1)*B1, so 64 real products use "
                  << kQkComplexBlockProducts << " complex blocks.\n";
        const auto repack_start = std::chrono::steady_clock::now();
        std::vector<ComplexMatrix> right_complex_p0_transposed;
        std::vector<ComplexMatrix> right_complex_p1_transposed;
        const std::vector<ComplexMatrix>* right_pack_p0 = &right_complex_p0;
        const std::vector<ComplexMatrix>* right_pack_p1 = &right_complex_p1;
        if (use_qk_mpc_pretranspose) {
            right_complex_p0_transposed = transpose_complex_block_batch(right_complex_p0);
            right_complex_p1_transposed = transpose_complex_block_batch(right_complex_p1);
            right_pack_p0 = &right_complex_p0_transposed;
            right_pack_p1 = &right_complex_p1_transposed;
            std::cout << "QK optimization enabled: Q-right MPC shares are packed as transposed SinC columns; "
                      << "the CCMM skips the homomorphic right-column CMT.\n";
        }
        const auto left_ct = encrypt_complex_sinc_matrix_columns_from_mpc_shares(
            context, public_key, left_complex_p0, left_complex_p1,
            kBlockDimForQk, input_scale, "K-left", &qk_sinc_precompute, &qk_zero_pool);
        const auto right_ct = encrypt_complex_sinc_matrix_columns_from_mpc_shares(
            context, public_key, *right_pack_p0, *right_pack_p1,
            kBlockDimForQk, input_scale,
            use_qk_mpc_pretranspose ? "Q-right-preT" : "Q-right",
            &qk_sinc_precompute, &qk_zero_pool);
        const auto repack_end = std::chrono::steady_clock::now();
        const std::uint64_t qk_repack_comm =
            ciphertext_columns_wire_bytes(left_ct) +
            ciphertext_columns_wire_bytes(right_ct);
        ckks_matrix::print_ciphertext_chain(context, "K SinC column[0]", left_ct.front());
        ckks_matrix::print_ciphertext_chain(context, "Q SinC column[0]", right_ct.front());
        print_ckks_chain_stage(context, "qk_k_share_sinc_after_repack", left_ct.front());
        print_ckks_chain_stage(context, "qk_q_share_sinc_after_repack", right_ct.front());

        std::cout << "Running one batch CCMM for 32 complex slots carrying 64 KQ^T block products...\n";
        ckks_matrix::RlweBatchCcmmStats qk_stats;
        const auto ccmm_start = std::chrono::steady_clock::now();
        std::vector<seal::Ciphertext> qk_block_ct;
        if (use_qk_mpc_pretranspose) {
            qk_block_ct = ckks_matrix::rlwe_batch_ccmm_right_transposed(
                context, galois_keys, relin_keys, left_ct, right_ct,
                kBlockDimForQk, &qk_stats);
        } else {
            qk_block_ct = ckks_matrix::rlwe_batch_ccmm(
                context, galois_keys, relin_keys, left_ct, right_ct,
                kBlockDimForQk, &qk_stats);
        }
        const auto ccmm_end = std::chrono::steady_clock::now();
        print_ckks_chain_stage(
            context, "qk_batch_ccmm_output_sinc", qk_block_ct.front());

        std::cout << "Encrypted K*Q^T is ready; softmax will consume MPC shares derived from this ciphertext.\n";

        const auto decode_start = std::chrono::steady_clock::now();
        const auto decoded_complex_blocks = decrypt_complex_sinc_matrix_columns(
            context, secret_key, qk_block_ct, kBlockDimForQk,
            kQkComplexBlockProducts, &qk_sinc_precompute);
        const auto decoded_blocks = split_kq_complex_products(decoded_complex_blocks);
        const auto qk_scores = reassemble_qk_scores(decoded_blocks);
        const auto decode_end = std::chrono::steady_clock::now();

        const ScoreErrorStats vs_plaintext = compare_score_batches(qk_scores, qk_plaintext_reference);

        std::cout << "===== K*Q^T batch-CCMM timing summary =====\n";
        std::cout << std::fixed << std::setprecision(3)
                  << "qk_ccmm_mode="
                  << (use_qk_mpc_pretranspose ? "mpc_pretransposed_right" : "baseline_right_cmt")
                  << "\n"
                  << "qk_ckks_mpc_sinc_repack_ms=" << elapsed_ms_between(repack_start, repack_end) << "\n"
                  << "qk_ccmm_wall_ms=" << elapsed_ms_between(ccmm_start, ccmm_end) << "\n"
                  << (use_qk_mpc_pretranspose ? "  right_layout_ms=" : "  right_cmt_ms=")
                  << qk_stats.right_cmt_ms << "\n"
                  << "  ppmm_ms=" << qk_stats.ppmm_ms << "\n"
                  << "  cmt1_ms=" << qk_stats.first_result_cmt_ms << "\n"
                  << "  cmt2_ms=" << qk_stats.second_result_cmt_ms << "\n"
                  << "  relin_ms=" << qk_stats.relin_ms << "\n"
                  << "  combine_rescale_ms=" << qk_stats.combine_rescale_ms << "\n"
                  << "qk_decode_reassemble_ms=" << elapsed_ms_between(decode_start, decode_end)
                  << std::defaultfloat << "\n";
        print_score_error("KQ^T vs plaintext K/Q reference", vs_plaintext);
        print_pipeline_metric("qk_mpc_to_sinc",
                              elapsed_ms_between(repack_start, repack_end),
                              qk_repack_comm, 0.0, 0.0);
        print_pipeline_metric("qk_batch_ccmm",
                              elapsed_ms_between(ccmm_start, ccmm_end),
                              0,
                              vs_plaintext.mse,
                              vs_plaintext.max_abs_error);
        constexpr double qk_tolerance = 1e-3;
        if (vs_plaintext.max_abs_error > qk_tolerance) {
            std::cerr << "ERROR: CKKS-to-MPC SinC bridge validation failed; max_abs_error exceeds "
                      << qk_tolerance << ".\n";
            return 1;
        }

        if (softmax_rows > 0) {
            const auto qk_complex_mpc_bridge = secure_complex_sinc_columns_to_mpc_shares(
                context, secret_key, qk_block_ct, kBlockDimForQk,
                kQkComplexBlockProducts, &qk_sinc_precompute,
                0x5F07A5F7ULL, "KQ^T");
            const MpcQkScoreShares qk_score_mpc =
                qk_score_shares_from_complex_sinc_shares(qk_complex_mpc_bridge);
            const auto opened_bridge_scores = combine_score_shares(qk_score_mpc);
            const ScoreErrorStats qk_bridge_stats =
                compare_score_batches(opened_bridge_scores, qk_scores);
            print_score_error(
                "KQ^T MPC bridge shares vs decrypted KQ^T",
                qk_bridge_stats);
            print_pipeline_metric("qk_sinc_to_mpc",
                                  qk_score_mpc.bridge_wall_ms,
                                  qk_score_mpc.bridge_comm_bytes,
                                  qk_bridge_stats.mse,
                                  qk_bridge_stats.max_abs_error);

            const auto softmax_reference =
                softmax_reference_from_mpc_scores(
                    qk_score_mpc, softmax_rows, use_causal_softmax_mask);
            const auto softmax_mpc = use_openbumblebee_spu_softmax
                ? run_openbumblebee_spu_softmax_mpc(
                    qk_score_mpc, softmax_rows, use_causal_softmax_mask)
                : run_bumblebee_style_softmax_mpc(
                    qk_score_mpc, softmax_rows, use_he_batched_softmax_mul,
                    use_approx_softmax_less, use_causal_softmax_mask);
            const auto opened_softmax =
                open_softmax_payloads_to_transposed_scores(softmax_mpc.p0, softmax_mpc.p1);
            const ScoreErrorStats softmax_stats =
                compare_score_batches_selected_rows(opened_softmax, softmax_reference, softmax_rows);

            std::cout << "===== "
                      << (use_openbumblebee_spu_softmax
                          ? "OpenBumbleBee/SPU raw-share softmax summary"
                          : "BumbleBee-style EzPC/SCI softmax summary")
                      << " =====\n";
            std::cout << "rows=" << softmax_rows
                      << ", cols=" << kSequenceLength
                      << ", ell=" << softmax_mpc.p0.ell
                      << ", f=" << softmax_mpc.p0.scale
                      << ", T_exp=" << kSoftmaxTExp
                      << ", n=" << kSoftmaxExpIters
                      << ", mul_backend="
                      << (use_openbumblebee_spu_softmax
                          ? "openbumblebee_spu_cheetah"
                          : (use_he_batched_softmax_mul ? "bfv_crt_ole" : "sci"))
                      << ", party_threads=" << softmax_mpc.party_threads
                      << ", exp_ring=" << (softmax_wide_exp_ring() ? "wide40" : "narrow20")
                      << ", product_trunc="
                      << (softmax_approx_product_trunc() ? "approx_local" : "secure_sci")
                      << ", less_backend="
                      << (use_approx_softmax_less ? "approx_ell32_f12" : "full_ell40_f18")
                      << ", mask=" << (use_causal_softmax_mask ? "causal" : "none")
                      << "\n";
            std::cout << std::fixed << std::setprecision(3)
                      << "qk_sinc_to_mpc_bridge_ms=" << qk_score_mpc.bridge_wall_ms << "\n"
                      << "qk_sinc_to_mpc_bridge_comm_mib="
                      << bytes_to_mib(qk_score_mpc.bridge_comm_bytes) << "\n"
                      << "softmax_he_backend_setup_excluded_ms="
                      << softmax_mpc.he_backend_setup_ms << "\n"
                      << "softmax_protocol_time_ms=" << softmax_mpc.wall_ms << "\n"
                      << "softmax_protocol_comm_mib="
                      << bytes_to_mib(softmax_mpc.softmax_comm_bytes) << "\n"
                      << "softmax_output_share_mib="
                      << bytes_to_mib(static_cast<std::uint64_t>(
                             (softmax_mpc.p0.data.size() + softmax_mpc.p1.data.size()) *
                             sizeof(std::uint64_t)))
                      << std::defaultfloat << "\n";
            if (g_emit_offline_online_breakdown) {
                std::cout << std::fixed << std::setprecision(3)
                          << "softmax_offline_time_ms=" << softmax_mpc.phase_profile.offline_ms << "\n"
                          << "softmax_online_time_ms=" << softmax_mpc.phase_profile.online_ms << "\n"
                          << "softmax_offline_comm_mib="
                          << bytes_to_mib(softmax_mpc.phase_profile.offline_comm_bytes) << "\n"
                          << "softmax_online_comm_mib="
                          << bytes_to_mib(softmax_mpc.phase_profile.online_comm_bytes)
                          << std::defaultfloat << "\n";
            }
            if (use_openbumblebee_spu_softmax) {
                if (g_emit_offline_online_breakdown) {
                    std::cout << "softmax_comm_profile=see OpenBumbleBee Link details above\n";
                }
            } else if (g_emit_offline_online_breakdown) {
                std::cout << std::fixed << std::setprecision(3)
                          << "softmax_comm_p0_mib="
                          << bytes_to_mib(softmax_mpc.softmax_comm_p0_bytes) << "\n"
                          << "softmax_comm_p1_mib="
                          << bytes_to_mib(softmax_mpc.softmax_comm_p1_bytes) << "\n"
                          << "softmax_comm_total_mib="
                          << bytes_to_mib(softmax_mpc.softmax_comm_bytes)
                          << std::defaultfloat << "\n";
                print_softmax_stage_breakdown(softmax_mpc);
                print_bfv_ole_fine_profile(softmax_mpc);
            }
            print_score_error("softmax opened shares vs plaintext reference", softmax_stats);
            constexpr double softmax_tolerance = 2.5e-2;
            if (softmax_stats.max_abs_error > softmax_tolerance) {
                std::cerr << "ERROR: BumbleBee-style softmax validation failed; max_abs_error exceeds "
                          << softmax_tolerance << ".\n";
                return 1;
            }

            print_pipeline_metric("softmax_mpc", softmax_mpc.wall_ms,
                                  softmax_mpc.softmax_comm_bytes,
                                  softmax_stats.mse,
                                  softmax_stats.max_abs_error,
                                  softmax_mpc.phase_profile);

            if (run_attention_value) {
                std::cout << "Preparing softmax shares for CKKSSinC final attention-value test.\n";
                std::cout << "Using secure softmax raw-share->SinC bridge: raw FM64 shares are "
                          << "converted to small additive fixed-point shares with SCI wrap/B2A; "
                          << "the softmax payload is not opened by the bridge.\n";
                const MpcQkScoreShares softmax_sinc_shares =
                    make_sinc_ready_softmax_shares_secure(
                        softmax_mpc.p0, softmax_mpc.p1);
                const auto opened_sinc_ready_softmax =
                    combine_score_shares(softmax_sinc_shares);
                const ScoreErrorStats softmax_sinc_ready_stats =
                    compare_score_batches_selected_rows(
                        opened_sinc_ready_softmax, softmax_reference, softmax_rows);
                print_pipeline_metric("softmax_raw_share_to_sinc_ready",
                                      softmax_sinc_shares.bridge_wall_ms,
                                      softmax_sinc_shares.bridge_comm_bytes,
                                      softmax_sinc_ready_stats.mse,
                                      softmax_sinc_ready_stats.max_abs_error);

                std::vector<ComplexMatrix> av_left_complex_p0;
                std::vector<ComplexMatrix> av_right_complex_p0;
                std::vector<ComplexMatrix> av_left_complex_p1;
                std::vector<ComplexMatrix> av_right_complex_p1;
                make_attention_value_complex_block_batches(
                    v_shares.p0, softmax_sinc_shares.p0,
                    av_left_complex_p0, av_right_complex_p0);
                make_attention_value_complex_block_batches(
                    v_shares.p1, softmax_sinc_shares.p1,
                    av_left_complex_p1, av_right_complex_p1);

                FreshZeroCiphertextPool av_zero_pool =
                    make_fresh_zero_ciphertext_pool(
                        context, public_key, 2 * kBlockDimForQk,
                        static_cast<double>(input_scale));
                const auto av_repack_start = std::chrono::steady_clock::now();
                std::vector<ComplexMatrix> av_right_complex_p0_transposed;
                std::vector<ComplexMatrix> av_right_complex_p1_transposed;
                const std::vector<ComplexMatrix>* av_right_pack_p0 = &av_right_complex_p0;
                const std::vector<ComplexMatrix>* av_right_pack_p1 = &av_right_complex_p1;
                if (use_ccmm_mpc_pretranspose_right) {
                    av_right_complex_p0_transposed =
                        transpose_complex_block_batch(av_right_complex_p0);
                    av_right_complex_p1_transposed =
                        transpose_complex_block_batch(av_right_complex_p1);
                    av_right_pack_p0 = &av_right_complex_p0_transposed;
                    av_right_pack_p1 = &av_right_complex_p1_transposed;
                    std::cout << "Attention-value optimization enabled: Softmax-right MPC shares are "
                              << "packed as transposed SinC columns; the CCMM skips the "
                              << "homomorphic right-column CMT.\n";
                }
                const auto av_left_ct =
                    encrypt_complex_sinc_matrix_columns_from_mpc_shares(
                        context, public_key, av_left_complex_p0, av_left_complex_p1,
                        kBlockDimForQk, input_scale, "V-left",
                        &qk_sinc_precompute, &av_zero_pool);
                const auto av_right_ct =
                    encrypt_complex_sinc_matrix_columns_from_mpc_shares(
                        context, public_key, *av_right_pack_p0, *av_right_pack_p1,
                        kBlockDimForQk, input_scale,
                        use_ccmm_mpc_pretranspose_right
                            ? "Softmax-right-preT"
                            : "Softmax-right",
                        &qk_sinc_precompute, &av_zero_pool);
                const double av_repack_ms =
                    elapsed_ms_between(av_repack_start, std::chrono::steady_clock::now());
                const std::uint64_t av_repack_comm =
                    ciphertext_columns_wire_bytes(av_left_ct) +
                    ciphertext_columns_wire_bytes(av_right_ct);
                print_pipeline_metric("attention_value_mpc_to_sinc",
                                      av_repack_ms, av_repack_comm, 0.0, 0.0);

                std::cout << "Running final batch CCMM for V^T * softmax^T.\n";
                ckks_matrix::RlweBatchCcmmStats av_stats;
                const auto av_ccmm_start = std::chrono::steady_clock::now();
                std::vector<seal::Ciphertext> av_block_ct;
                if (use_ccmm_mpc_pretranspose_right) {
                    av_block_ct = ckks_matrix::rlwe_batch_ccmm_right_transposed(
                        context, galois_keys, relin_keys, av_left_ct, av_right_ct,
                        kBlockDimForQk, &av_stats);
                } else {
                    av_block_ct = ckks_matrix::rlwe_batch_ccmm(
                        context, galois_keys, relin_keys, av_left_ct, av_right_ct,
                        kBlockDimForQk, &av_stats);
                }
                const auto av_ccmm_end = std::chrono::steady_clock::now();
                print_ckks_chain_stage(
                    context, "attention_value_batch_ccmm_output_sinc",
                    av_block_ct.front());

                const HostMatrix attention_reference =
                    attention_value_reference_from_softmax(
                        expected_v_transposed, softmax_reference, softmax_rows);
                const auto decoded_av_complex = decrypt_complex_sinc_matrix_columns(
                    context, secret_key, av_block_ct, kBlockDimForQk,
                    kNumHeadsForQk * 2, &qk_sinc_precompute);
                const HostMatrix opened_attention_ct =
                    reassemble_attention_value_from_complex_products(decoded_av_complex);
                const ErrorStats attention_ct_stats =
                    compare_attention_output_selected_queries(
                        opened_attention_ct, attention_reference, softmax_rows);
                print_pipeline_metric("attention_value_batch_ccmm",
                                      elapsed_ms_between(av_ccmm_start, av_ccmm_end),
                                      0,
                                      attention_ct_stats.mse,
                                      attention_ct_stats.max_abs_error);
                std::cout << std::fixed << std::setprecision(3)
                          << "attention_value_ccmm_mode="
                          << (use_ccmm_mpc_pretranspose_right
                                  ? "mpc_pretransposed_right"
                                  : "baseline_right_cmt")
                          << "\n"
                          << "attention_value_ccmm_breakdown_s: "
                          << (use_ccmm_mpc_pretranspose_right
                                  ? "right_layout="
                                  : "right_cmt=")
                          << av_stats.right_cmt_ms / 1000.0
                          << ", ppmm=" << av_stats.ppmm_ms / 1000.0
                          << ", cmt1=" << av_stats.first_result_cmt_ms / 1000.0
                          << ", cmt2=" << av_stats.second_result_cmt_ms / 1000.0
                          << ", relin=" << av_stats.relin_ms / 1000.0
                          << ", combine_rescale="
                          << av_stats.combine_rescale_ms / 1000.0
                          << std::defaultfloat << "\n";

                const auto av_complex_mpc_bridge =
                    secure_complex_sinc_columns_to_mpc_shares(
                        context, secret_key, av_block_ct, kBlockDimForQk,
                        kNumHeadsForQk * 2, &qk_sinc_precompute,
                        0xA77100B5ULL, "AttentionValue");
                const MpcMatrixShares attention_mpc =
                    attention_value_shares_from_complex_sinc_shares(
                        av_complex_mpc_bridge);
                const ErrorStats attention_mpc_stats =
                    compare_attention_output_selected_queries(
                        combine_matrix_shares(attention_mpc),
                        attention_reference, softmax_rows);
                print_pipeline_metric("attention_value_sinc_to_mpc",
                                      attention_mpc.wall_ms,
                                      attention_mpc.comm_bytes,
                                      attention_mpc_stats.mse,
                                      attention_mpc_stats.max_abs_error);

                if (run_attention_output_projection) {
                    if (softmax_rows != attention_softmax_row_count()) {
                        std::cout << "NOTE: W_O projection is running on the selected softmax rows only; "
                                  << "unset --softmax-rows or use --softmax-rows="
                                  << attention_softmax_row_count()
                                  << " for a complete BERT attention output.\n";
                    }
                    print_pipeline_metric("multi_head_concat",
                                          0.0, 0,
                                          attention_mpc_stats.mse,
                                          attention_mpc_stats.max_abs_error);

                    std::cout << "Converting concat attention O^T MPC shares to coefficient-packed RLWE "
                              << "for W_O^T * O^T PT-CT projection.\n";
                    const auto attention_rlwe =
                        encrypt_coeff_matrix_from_mpc_shares(
                            context, public_key, attention_mpc,
                            rows_per_ciphertext, input_scale,
                            "AttentionOutput O^T");
                    const HostMatrix opened_attention_rlwe =
                        decrypt_coeff_rlwe_matrix(
                            context, secret_key, attention_rlwe.ciphertexts,
                            kHiddenSize, kSequenceLength, rows_per_ciphertext);
                    const ErrorStats attention_rlwe_stats =
                        compare_attention_output_selected_queries(
                            opened_attention_rlwe, attention_reference, softmax_rows);
                    print_pipeline_metric("attention_output_mpc_to_rlwe",
                                          attention_rlwe.wall_ms,
                                          attention_rlwe.comm_bytes,
                                          attention_rlwe_stats.mse,
                                          attention_rlwe_stats.max_abs_error,
                                          attention_rlwe.phase_profile);
                    print_ckks_chain_stage(
                        context, "attention_output_input_rlwe_from_mpc",
                        attention_rlwe.ciphertexts.front());

                    const HostMatrix expected_output_projection =
                        multiply_left_plain(wo_transposed, attention_reference);
                    ProjectionSpec wo_spec{
                        "AttentionOutput-WO",
                        &wo_transposed,
                        &expected_output_projection,
                        &wo_encoded};
                    MlweProjectionResult wo_result;
                    PtCtTimingStats wo_decomp_timing;
                    PtCtTimingStats wo_modpack_timing;
                    const auto wo_projection_start = std::chrono::steady_clock::now();
                    const MlweMatrixCiphertext attention_mlwe =
                        ckks_matrix::decompose_rlwe_to_mlwe_timed(
                            context, attention_rlwe.ciphertexts,
                            qk_projection_shape, rows_per_ciphertext,
                            &wo_decomp_timing);
                    run_projection_to_mlwe(
                        wo_spec, context, secret_key, attention_mlwe,
                        qk_projection_shape, rows_per_ciphertext,
                        false, 1, wo_decomp_timing, wo_result);
                    if (!wo_result.ok) {
                        std::cerr << "Attention output W_O projection failed: "
                                  << wo_result.error_message << "\n";
                        return 1;
                    }
                    wo_modpack_timing = wo_result.timings;
                    const auto output_projection_rlwe =
                        ckks_matrix::pack_mlwe_to_rlwe_timed(
                            context, wo_result.output_mlwe, modpack_keys,
                            rows_per_ciphertext, false, &wo_modpack_timing);
                    const double wo_projection_ms =
                        elapsed_ms_between(wo_projection_start,
                                           std::chrono::steady_clock::now());
                    const HostMatrix opened_output_projection =
                        decrypt_coeff_rlwe_matrix(
                            context, secret_key, output_projection_rlwe,
                            kHiddenSize, kSequenceLength, rows_per_ciphertext);
                    const ErrorStats wo_projection_stats =
                        compare_matrices(
                            opened_output_projection, expected_output_projection);
                    print_pipeline_metric("attention_output_projection_wo_ptct",
                                          wo_projection_ms, 0,
                                          wo_projection_stats.mse,
                                          wo_projection_stats.max_abs_error);
                    std::cout << std::fixed << std::setprecision(3)
                              << "attention_output_projection_breakdown_s: rlwe_to_mlwe="
                              << wo_decomp_timing.rlwe_to_mlwe_micros / 1000000.0
                              << ", ptct_ub="
                              << wo_result.timings.ub_micros / 1000000.0
                              << ", ptct_ua="
                              << wo_result.timings.ua_micros / 1000000.0
                              << ", mlwe_rescale="
                              << wo_result.timings.mlwe_rescale_micros / 1000000.0
                              << ", mlwe_to_rlwe_modpack="
                              << wo_modpack_timing.mlwe_to_rlwe_micros / 1000000.0
                              << std::defaultfloat << "\n";
                    ckks_matrix::print_ciphertext_chain(
                        context, "Attention output projection Y^T RLWE strip[0]",
                        output_projection_rlwe.front());
                    print_ckks_chain_stage(
                        context, "attention_output_projection_after_modpack",
                        output_projection_rlwe.front());

                    const auto output_projection_mpc =
                        secure_coeff_rlwe_to_mpc_matrix_shares(
                            context, public_key, secret_key, output_projection_rlwe,
                            kHiddenSize, kSequenceLength, rows_per_ciphertext,
                            0xA7700F00ULL, "AttentionOutput Y^T");
                    const ErrorStats output_projection_mpc_stats =
                        compare_matrices(
                            combine_matrix_shares(output_projection_mpc),
                            expected_output_projection);
                    print_pipeline_metric("attention_output_rlwe_to_mpc",
                                          output_projection_mpc.wall_ms,
                                          output_projection_mpc.comm_bytes,
                                          output_projection_mpc_stats.mse,
                                          output_projection_mpc_stats.max_abs_error,
                                          phase_from_mpc_matrix_shares(output_projection_mpc));

                    std::cout << "Preparing attention input H^T MPC shares for residual add. "
                              << "In an integrated multi-layer path this should come directly "
                              << "from the upstream MPC state.\n";
                    const auto attention_input_mpc =
                        secure_coeff_rlwe_to_mpc_matrix_shares(
                            context, public_key, secret_key, encrypted_input,
                            kHiddenSize, kSequenceLength, rows_per_ciphertext,
                            0xA7701A10ULL, "AttentionInput H^T");
                    const ErrorStats attention_input_mpc_stats =
                        compare_matrices(
                            combine_matrix_shares(attention_input_mpc),
                            input_transposed);
                    print_pipeline_metric("attention_input_rlwe_to_mpc_for_residual",
                                          attention_input_mpc.wall_ms,
                                          attention_input_mpc.comm_bytes,
                                          attention_input_mpc_stats.mse,
                                          attention_input_mpc_stats.max_abs_error,
                                          phase_from_mpc_matrix_shares(attention_input_mpc));

                    HostMatrix expected_residual = expected_output_projection;
                    for (std::size_t row = 0; row < expected_residual.size(); ++row) {
                        for (std::size_t col = 0; col < expected_residual[row].size(); ++col) {
                            expected_residual[row][col] += input_transposed[row][col];
                        }
                    }
                    const auto residual_start = std::chrono::steady_clock::now();
                    const MpcMatrixShares residual_mpc =
                        add_matrix_shares(output_projection_mpc, attention_input_mpc);
                    const double residual_ms =
                        elapsed_ms_between(residual_start, std::chrono::steady_clock::now());
                    const ErrorStats residual_stats =
                        compare_matrices(
                            combine_matrix_shares(residual_mpc),
                            expected_residual);
                    print_pipeline_metric("attention_residual_add_mpc",
                                          residual_ms, 0,
                                          residual_stats.mse,
                                          residual_stats.max_abs_error);

                    if (run_attention_layernorm) {
                        std::cout << "Running LayerNorm on residual MPC shares with "
                                  << "OpenBumbleBee/SPU CHEETAH raw-share backend.\n";
                        const std::vector<double> layernorm_gamma =
                            make_layernorm_scale_vector();
                        const std::vector<double> layernorm_beta =
                            make_layernorm_bias_vector();
                        const HostMatrix expected_layernorm =
                            make_layernorm_reference_transposed(
                                expected_residual, layernorm_gamma,
                                layernorm_beta, kLayerNormEpsilon);
                        const auto layernorm_mpc =
                            run_openbumblebee_spu_layernorm_mpc(
                                residual_mpc, layernorm_gamma, layernorm_beta);
                        const HostMatrix opened_layernorm =
                            open_spu_matrix_payload_to_transposed(
                                layernorm_mpc.p0, layernorm_mpc.p1);
                        const ErrorStats layernorm_stats =
                            compare_matrices(opened_layernorm, expected_layernorm);
                        std::cout << "===== OpenBumbleBee/SPU raw-share LayerNorm summary =====\n";
                        std::cout << "shape=" << kSequenceLength << "x" << kHiddenSize
                                  << ", ell=" << layernorm_mpc.p0.ell
                                  << ", f=" << layernorm_mpc.p0.scale
                                  << ", eps=" << std::scientific
                                  << kLayerNormEpsilon
                                  << std::defaultfloat << "\n";
                        std::cout << std::fixed << std::setprecision(3)
                                  << "layernorm_protocol_time_ms="
                                  << layernorm_mpc.wall_ms << "\n"
                                  << "layernorm_protocol_comm_mib="
                                  << bytes_to_mib(layernorm_mpc.comm_bytes) << "\n"
                                  << "layernorm_output_share_mib="
                                  << bytes_to_mib(static_cast<std::uint64_t>(
                                         (layernorm_mpc.p0.data.size() +
                                          layernorm_mpc.p1.data.size()) *
                                         sizeof(std::uint64_t)))
                                  << std::defaultfloat << "\n";
                        if (g_emit_offline_online_breakdown) {
                            std::cout << std::fixed << std::setprecision(3)
                                      << "layernorm_comm_p0_mib="
                                      << bytes_to_mib(layernorm_mpc.comm_p0_bytes) << "\n"
                                      << "layernorm_comm_p1_mib="
                                      << bytes_to_mib(layernorm_mpc.comm_p1_bytes) << "\n"
                                      << "layernorm_comm_total_mib="
                                      << bytes_to_mib(layernorm_mpc.comm_bytes)
                                      << std::defaultfloat << "\n";
                        }
                        print_pipeline_metric("attention_layernorm_spu",
                                              layernorm_mpc.wall_ms,
                                              layernorm_mpc.comm_bytes,
                                              layernorm_stats.mse,
                                              layernorm_stats.max_abs_error,
                                              layernorm_mpc.phase_profile);
                        constexpr double layernorm_tolerance = 2.5e-2;
                        if (layernorm_stats.max_abs_error > layernorm_tolerance) {
                            std::cerr << "ERROR: LayerNorm validation failed; max_abs_error exceeds "
                                      << layernorm_tolerance << ".\n";
                            return 1;
                        }
                        if (run_ffn_up_projection) {
                            std::cout << "Preparing LayerNorm output shares for FFN up projection. "
                                      << "Using BumbleBee/CKKS-MPC-style batched probabilistic "
                                      << "ring-to-field lift and coefficient-packing directly into CKKS RLWE; "
                                      << "the LayerNorm payload is not opened by the bridge.\n";
                            const auto ffn_input_rlwe =
                                encrypt_coeff_matrix_from_raw_fm64_shares_ring_to_field(
                                    context, public_key, layernorm_mpc.p0,
                                    layernorm_mpc.p1, kHiddenSize, kSequenceLength,
                                    kLayerNormRlweBridgeEll, rows_per_ciphertext,
                                    input_scale, "FFNInput H_attn^T", true);
                            const HostMatrix opened_ffn_input =
                                decrypt_coeff_rlwe_matrix(
                                    context, secret_key, ffn_input_rlwe.ciphertexts,
                                    kHiddenSize, kSequenceLength,
                                    rows_per_ciphertext);
                            const ErrorStats ffn_input_stats =
                                compare_matrices(opened_ffn_input,
                                                 opened_layernorm);
                            print_pipeline_metric("ffn_up_input_raw_r2f_to_rlwe",
                                                  ffn_input_rlwe.wall_ms,
                                                  ffn_input_rlwe.comm_bytes,
                                                  ffn_input_stats.mse,
                                                  ffn_input_stats.max_abs_error,
                                                  ffn_input_rlwe.phase_profile);
                            print_pipeline_metric("layernorm_raw_share_to_rlwe",
                                                  ffn_input_rlwe.wall_ms,
                                                  ffn_input_rlwe.comm_bytes,
                                                  ffn_input_stats.mse,
                                                  ffn_input_stats.max_abs_error,
                                                  ffn_input_rlwe.phase_profile);
                            const MpcMatrixShares layernorm_residual_mpc =
                                secure_coeff_rlwe_to_mpc_matrix_shares(
                                    context, public_key, secret_key, ffn_input_rlwe.ciphertexts,
                                    kHiddenSize, kSequenceLength,
                                    rows_per_ciphertext,
                                    0xF1F1AA77U,
                                    "LayerNorm H_attn^T residual");
                            const ErrorStats layernorm_residual_mpc_stats =
                                compare_matrices(
                                    combine_matrix_shares(layernorm_residual_mpc),
                                    opened_layernorm);
                            print_pipeline_metric("layernorm_rlwe_to_mpc_for_ffn_residual",
                                                  layernorm_residual_mpc.wall_ms,
                                                  layernorm_residual_mpc.comm_bytes,
                                                  layernorm_residual_mpc_stats.mse,
                                                  layernorm_residual_mpc_stats.max_abs_error,
                                                  phase_from_mpc_matrix_shares(layernorm_residual_mpc));
                            print_ckks_chain_stage(
                                context, "ffn_up_input_rlwe_from_layernorm_mpc",
                                ffn_input_rlwe.ciphertexts.front());

                            const MatmulShape ffn_up_shape{
                                kIntermediateSize, kHiddenSize, kSequenceLength};
                            const HostMatrix expected_ffn_up_from_opened_layernorm =
                                multiply_left_plain(w1_transposed,
                                                    opened_layernorm);
                            const HostMatrix expected_ffn_up_reference =
                                multiply_left_plain(w1_transposed,
                                                    expected_layernorm);
                            ProjectionSpec w1_spec{
                                "FFN-Up-W1",
                                &w1_transposed,
                                &expected_ffn_up_from_opened_layernorm,
                                &w1_encoded};
                            MlweProjectionResult ffn_up_result;
                            PtCtTimingStats ffn_up_decomp_timing;
                            PtCtTimingStats ffn_up_modpack_timing;
                            const auto ffn_up_projection_start =
                                std::chrono::steady_clock::now();
                            const MlweMatrixCiphertext ffn_input_mlwe =
                                ckks_matrix::decompose_rlwe_to_mlwe_timed(
                                    context, ffn_input_rlwe.ciphertexts,
                                    ffn_up_shape, rows_per_ciphertext,
                                    &ffn_up_decomp_timing);
                            run_projection_to_mlwe(
                                w1_spec, context, secret_key, ffn_input_mlwe,
                                ffn_up_shape, rows_per_ciphertext,
                                false, 1, ffn_up_decomp_timing, ffn_up_result);
                            if (!ffn_up_result.ok) {
                                std::cerr << "FFN up W_1 projection failed: "
                                          << ffn_up_result.error_message << "\n";
                                return 1;
                            }
                            ffn_up_modpack_timing = ffn_up_result.timings;
                            const auto ffn_up_rlwe =
                                ckks_matrix::pack_mlwe_to_rlwe_timed(
                                    context, ffn_up_result.output_mlwe,
                                    modpack_keys, rows_per_ciphertext,
                                    false, &ffn_up_modpack_timing);
                            const double ffn_up_projection_ms =
                                elapsed_ms_between(
                                    ffn_up_projection_start,
                                    std::chrono::steady_clock::now());
                            const HostMatrix opened_ffn_up =
                                decrypt_coeff_rlwe_matrix(
                                    context, secret_key, ffn_up_rlwe,
                                    kIntermediateSize, kSequenceLength,
                                    rows_per_ciphertext);
                            const ErrorStats ffn_up_projection_stats =
                                compare_matrices(
                                    opened_ffn_up,
                                    expected_ffn_up_from_opened_layernorm);
                            print_pipeline_metric("ffn_up_projection_w1_ptct",
                                                  ffn_up_projection_ms, 0,
                                                  ffn_up_projection_stats.mse,
                                                  ffn_up_projection_stats.max_abs_error);
                            std::cout << std::fixed << std::setprecision(3)
                                      << "ffn_up_projection_breakdown_s: rlwe_to_mlwe="
                                      << ffn_up_decomp_timing.rlwe_to_mlwe_micros / 1000000.0
                                      << ", ptct_ub="
                                      << ffn_up_result.timings.ub_micros / 1000000.0
                                      << ", ptct_ua="
                                      << ffn_up_result.timings.ua_micros / 1000000.0
                                      << ", mlwe_rescale="
                                      << ffn_up_result.timings.mlwe_rescale_micros / 1000000.0
                                      << ", mlwe_to_rlwe_modpack="
                                      << ffn_up_modpack_timing.mlwe_to_rlwe_micros / 1000000.0
                                      << std::defaultfloat << "\n";
                            const ErrorStats ffn_up_end_to_end_stats =
                                compare_matrices(
                                    opened_ffn_up,
                                    expected_ffn_up_reference);
                            print_pipeline_metric("ffn_up_end_to_end_vs_reference",
                                                  0.0, 0,
                                                  ffn_up_end_to_end_stats.mse,
                                                  ffn_up_end_to_end_stats.max_abs_error);
                            std::cout << "FFN up output shape: "
                                      << ckks_matrix::row_count(opened_ffn_up)
                                      << "x"
                                      << ckks_matrix::col_count(opened_ffn_up)
                                      << " (W_1^T * H_attn^T).\n";
                            ckks_matrix::print_ciphertext_chain(
                                context, "FFN up projection W_1^T*H_attn^T RLWE strip[0]",
                                ffn_up_rlwe.front());
                            print_ckks_chain_stage(
                                context, "ffn_up_projection_after_modpack",
                                ffn_up_rlwe.front());
                            constexpr double ffn_up_projection_tolerance = 5e-2;
                            if (ffn_up_projection_stats.max_abs_error >
                                ffn_up_projection_tolerance) {
                                std::cerr << "ERROR: FFN up validation failed; max_abs_error exceeds "
                                          << ffn_up_projection_tolerance << ".\n";
                                return 1;
                            }
                            if (run_ffn_gelu) {
                                std::cout << "Converting FFN up Z^T RLWE output to MPC shares "
                                          << "for OpenBumbleBee/SPU raw-share GeLU.\n";
                                const auto ffn_up_mpc =
                                    secure_coeff_rlwe_to_mpc_matrix_shares(
                                        context, public_key, secret_key, ffn_up_rlwe,
                                        kIntermediateSize, kSequenceLength,
                                        rows_per_ciphertext,
                                        0xF1F16E1U, "FFNUp Z^T");
                                const ErrorStats ffn_up_mpc_stats =
                                    compare_matrices(
                                        combine_matrix_shares(ffn_up_mpc),
                                        opened_ffn_up);
                                print_pipeline_metric("ffn_up_rlwe_to_mpc",
                                                      ffn_up_mpc.wall_ms,
                                                      ffn_up_mpc.comm_bytes,
                                                      ffn_up_mpc_stats.mse,
                                                      ffn_up_mpc_stats.max_abs_error,
                                                      phase_from_mpc_matrix_shares(ffn_up_mpc));

                                std::cout << "Running GeLU on FFN up MPC shares with "
                                          << "OpenBumbleBee/SPU CHEETAH raw-share backend.\n";
                                const HostMatrix expected_gelu_from_opened_ffn =
                                    make_gelu_reference_matrix(opened_ffn_up);
                                const HostMatrix expected_gelu_reference =
                                    make_gelu_reference_matrix(
                                        expected_ffn_up_reference);
                                const auto gelu_mpc =
                                    run_openbumblebee_spu_gelu_mpc(
                                        ffn_up_mpc, kIntermediateSize,
                                        kSequenceLength);
                                const HostMatrix opened_gelu =
                                    open_spu_matrix_payload(
                                        gelu_mpc.p0, gelu_mpc.p1,
                                        kIntermediateSize, kSequenceLength,
                                        "GeLU");
                                const ErrorStats gelu_stats =
                                    compare_matrices(
                                        opened_gelu,
                                        expected_gelu_from_opened_ffn);
                                std::cout << "===== OpenBumbleBee/SPU raw-share GeLU summary =====\n";
                                std::cout << "shape=" << kIntermediateSize
                                          << "x" << kSequenceLength
                                          << ", ell=" << gelu_mpc.p0.ell
                                          << ", f=" << gelu_mpc.p0.scale
                                          << ", backend=seg3_gelu_small_ring\n";
                                std::cout << std::fixed << std::setprecision(3)
                                          << "gelu_protocol_time_ms="
                                          << gelu_mpc.wall_ms << "\n"
                                          << "gelu_protocol_comm_mib="
                                          << bytes_to_mib(gelu_mpc.comm_bytes) << "\n"
                                          << "gelu_output_share_mib="
                                          << bytes_to_mib(static_cast<std::uint64_t>(
                                                 (gelu_mpc.p0.data.size() +
                                                  gelu_mpc.p1.data.size()) *
                                                 sizeof(std::uint64_t)))
                                          << std::defaultfloat << "\n";
                                if (g_emit_offline_online_breakdown) {
                                    std::cout << std::fixed << std::setprecision(3)
                                              << "gelu_comm_p0_mib="
                                              << bytes_to_mib(gelu_mpc.comm_p0_bytes) << "\n"
                                              << "gelu_comm_p1_mib="
                                              << bytes_to_mib(gelu_mpc.comm_p1_bytes) << "\n"
                                              << "gelu_comm_total_mib="
                                              << bytes_to_mib(gelu_mpc.comm_bytes)
                                              << std::defaultfloat << "\n";
                                }
                                print_pipeline_metric("ffn_gelu_spu",
                                                      gelu_mpc.wall_ms,
                                                      gelu_mpc.comm_bytes,
                                                      gelu_stats.mse,
                                                      gelu_stats.max_abs_error,
                                                      gelu_mpc.phase_profile);
                                const ErrorStats gelu_end_to_end_stats =
                                    compare_matrices(
                                        opened_gelu,
                                        expected_gelu_reference);
                                print_pipeline_metric("ffn_gelu_end_to_end_vs_reference",
                                                      0.0, 0,
                                                      gelu_end_to_end_stats.mse,
                                                      gelu_end_to_end_stats.max_abs_error);
                                std::cout << "FFN GeLU output shape: "
                                          << ckks_matrix::row_count(opened_gelu)
                                          << "x"
                                          << ckks_matrix::col_count(opened_gelu)
                                          << " as two OpenBumbleBee/SPU additive MPC shares.\n";
                                constexpr double gelu_tolerance = 3e-2;
                                if (gelu_stats.max_abs_error > gelu_tolerance) {
                                    std::cerr << "ERROR: GeLU validation failed; max_abs_error exceeds "
                                              << gelu_tolerance << ".\n";
                                    return 1;
                                }
                                if (run_ffn_down_projection) {
                                    std::cout << "Preparing GeLU output shares for FFN down projection. "
                                              << "Using BumbleBee/CKKS-MPC-style batched probabilistic "
                                              << "ring-to-field lift and coefficient-packing directly into CKKS RLWE; "
                                              << "the GeLU payload is not opened by the bridge.\n";
                                    const auto ffn_down_input_rlwe =
                                        encrypt_coeff_matrix_from_raw_fm64_shares_ring_to_field(
                                            context, public_key, gelu_mpc.p0, gelu_mpc.p1,
                                            kIntermediateSize, kSequenceLength,
                                            kGeluRlweBridgeEll, rows_per_ciphertext,
                                            input_scale, "FFNDown GeLU^T");
                                    const HostMatrix opened_ffn_down_input =
                                        decrypt_coeff_rlwe_matrix(
                                            context, secret_key,
                                            ffn_down_input_rlwe.ciphertexts,
                                            kIntermediateSize, kSequenceLength,
                                            rows_per_ciphertext);
                                    const ErrorStats ffn_down_input_stats =
                                        compare_matrices(opened_ffn_down_input,
                                                         opened_gelu);
                                    print_pipeline_metric("ffn_down_input_raw_r2f_to_rlwe",
                                                          ffn_down_input_rlwe.wall_ms,
                                                          ffn_down_input_rlwe.comm_bytes,
                                                          ffn_down_input_stats.mse,
                                                          ffn_down_input_stats.max_abs_error,
                                                          ffn_down_input_rlwe.phase_profile);
                                    print_pipeline_metric("ffn_gelu_raw_share_to_rlwe",
                                                          ffn_down_input_rlwe.wall_ms,
                                                          ffn_down_input_rlwe.comm_bytes,
                                                          ffn_down_input_stats.mse,
                                                          ffn_down_input_stats.max_abs_error,
                                                          ffn_down_input_rlwe.phase_profile);
                                    print_ckks_chain_stage(
                                        context, "ffn_down_input_rlwe_from_gelu_mpc",
                                        ffn_down_input_rlwe.ciphertexts.front());

                                    const MatmulShape ffn_down_shape{
                                        kHiddenSize, kIntermediateSize, kSequenceLength};
                                    const HostMatrix expected_ffn_down_from_opened_gelu =
                                        multiply_left_plain(w2_transposed,
                                                            opened_gelu);
                                    const HostMatrix expected_ffn_down_reference =
                                        multiply_left_plain(w2_transposed,
                                                            expected_gelu_reference);
                                    ProjectionSpec w2_spec{
                                        "FFN-Down-W2",
                                        &w2_transposed,
                                        &expected_ffn_down_from_opened_gelu,
                                        &w2_encoded};
                                    MlweProjectionResult ffn_down_result;
                                    PtCtTimingStats ffn_down_decomp_timing;
                                    PtCtTimingStats ffn_down_modpack_timing;
                                    const auto ffn_down_projection_start =
                                        std::chrono::steady_clock::now();
                                    const MlweMatrixCiphertext ffn_down_input_mlwe =
                                        ckks_matrix::decompose_rlwe_to_mlwe_timed(
                                            context,
                                            ffn_down_input_rlwe.ciphertexts,
                                            ffn_down_shape,
                                            rows_per_ciphertext,
                                            &ffn_down_decomp_timing);
                                    run_projection_to_mlwe(
                                        w2_spec, context, secret_key,
                                        ffn_down_input_mlwe, ffn_down_shape,
                                        rows_per_ciphertext, false, 1,
                                        ffn_down_decomp_timing,
                                        ffn_down_result);
                                    if (!ffn_down_result.ok) {
                                        std::cerr << "FFN down W_2 projection failed: "
                                                  << ffn_down_result.error_message
                                                  << "\n";
                                        return 1;
                                    }
                                    ffn_down_modpack_timing =
                                        ffn_down_result.timings;
                                    const auto ffn_down_rlwe =
                                        ckks_matrix::pack_mlwe_to_rlwe_timed(
                                            context,
                                            ffn_down_result.output_mlwe,
                                            modpack_keys, rows_per_ciphertext,
                                            false, &ffn_down_modpack_timing);
                                    const double ffn_down_projection_ms =
                                        elapsed_ms_between(
                                            ffn_down_projection_start,
                                            std::chrono::steady_clock::now());
                                    const HostMatrix opened_ffn_down =
                                        decrypt_coeff_rlwe_matrix(
                                            context, secret_key,
                                            ffn_down_rlwe,
                                            kHiddenSize, kSequenceLength,
                                            rows_per_ciphertext);
                                    const ErrorStats ffn_down_projection_stats =
                                        compare_matrices(
                                            opened_ffn_down,
                                            expected_ffn_down_from_opened_gelu);
                                    print_pipeline_metric("ffn_down_projection_w2_ptct",
                                                          ffn_down_projection_ms,
                                                          0,
                                                          ffn_down_projection_stats.mse,
                                                          ffn_down_projection_stats.max_abs_error);
                                    std::cout << std::fixed << std::setprecision(3)
                                              << "ffn_down_projection_breakdown_s: rlwe_to_mlwe="
                                              << ffn_down_decomp_timing.rlwe_to_mlwe_micros / 1000000.0
                                              << ", ptct_ub="
                                              << ffn_down_result.timings.ub_micros / 1000000.0
                                              << ", ptct_ua="
                                              << ffn_down_result.timings.ua_micros / 1000000.0
                                              << ", mlwe_rescale="
                                              << ffn_down_result.timings.mlwe_rescale_micros / 1000000.0
                                              << ", mlwe_to_rlwe_modpack="
                                              << ffn_down_modpack_timing.mlwe_to_rlwe_micros / 1000000.0
                                              << std::defaultfloat << "\n";
                                    const ErrorStats ffn_down_end_to_end_stats =
                                        compare_matrices(
                                            opened_ffn_down,
                                            expected_ffn_down_reference);
                                    print_pipeline_metric("ffn_down_end_to_end_vs_reference",
                                                          0.0, 0,
                                                          ffn_down_end_to_end_stats.mse,
                                                          ffn_down_end_to_end_stats.max_abs_error);
                                    std::cout << "FFN down output shape: "
                                              << ckks_matrix::row_count(opened_ffn_down)
                                              << "x"
                                              << ckks_matrix::col_count(opened_ffn_down)
                                              << " (W_2^T * GeLU^T).\n";
                                    ckks_matrix::print_ciphertext_chain(
                                        context,
                                        "FFN down projection W_2^T*GeLU^T RLWE strip[0]",
                                        ffn_down_rlwe.front());
                                    print_ckks_chain_stage(
                                        context, "ffn_down_projection_after_modpack",
                                        ffn_down_rlwe.front());
                                    constexpr double ffn_down_projection_tolerance = 5e-2;
                                    if (ffn_down_projection_stats.max_abs_error >
                                        ffn_down_projection_tolerance) {
                                        std::cerr << "ERROR: FFN down validation failed; "
                                                  << "max_abs_error exceeds "
                                                  << ffn_down_projection_tolerance
                                                  << ".\n";
                                        return 1;
                                    }

                                    std::cout << "Converting FFN down output RLWE to MPC shares "
                                              << "for FFN residual add and final LayerNorm.\n";
                                    const auto ffn_down_mpc =
                                        secure_coeff_rlwe_to_mpc_matrix_shares(
                                            context, public_key, secret_key, ffn_down_rlwe,
                                            kHiddenSize, kSequenceLength,
                                            rows_per_ciphertext,
                                            0xF2F20F00ULL, "FFNDown Y^T");
                                    const ErrorStats ffn_down_mpc_stats =
                                        compare_matrices(
                                            combine_matrix_shares(ffn_down_mpc),
                                            opened_ffn_down);
                                    print_pipeline_metric("ffn_down_rlwe_to_mpc",
                                                          ffn_down_mpc.wall_ms,
                                                          ffn_down_mpc.comm_bytes,
                                                          ffn_down_mpc_stats.mse,
                                                          ffn_down_mpc_stats.max_abs_error,
                                                          phase_from_mpc_matrix_shares(ffn_down_mpc));

                                    HostMatrix expected_ffn_residual_from_opened =
                                        opened_ffn_down;
                                    HostMatrix expected_ffn_residual_reference =
                                        expected_ffn_down_reference;
                                    for (std::size_t row = 0;
                                         row < expected_ffn_residual_from_opened.size();
                                         ++row) {
                                        for (std::size_t col = 0;
                                             col < expected_ffn_residual_from_opened[row].size();
                                             ++col) {
                                            expected_ffn_residual_from_opened[row][col] +=
                                                opened_layernorm[row][col];
                                            expected_ffn_residual_reference[row][col] +=
                                                expected_layernorm[row][col];
                                        }
                                    }

                                    const auto ffn_residual_start =
                                        std::chrono::steady_clock::now();
                                    const MpcMatrixShares ffn_residual_mpc =
                                        add_matrix_shares(ffn_down_mpc,
                                                          layernorm_residual_mpc);
                                    const double ffn_residual_ms =
                                        elapsed_ms_between(
                                            ffn_residual_start,
                                            std::chrono::steady_clock::now());
                                    const HostMatrix opened_ffn_residual =
                                        combine_matrix_shares(ffn_residual_mpc);
                                    const ErrorStats ffn_residual_stats =
                                        compare_matrices(
                                            opened_ffn_residual,
                                            expected_ffn_residual_from_opened);
                                    print_pipeline_metric("ffn_residual_add_mpc",
                                                          ffn_residual_ms, 0,
                                                          ffn_residual_stats.mse,
                                                          ffn_residual_stats.max_abs_error);
                                    const ErrorStats ffn_residual_end_to_end_stats =
                                        compare_matrices(
                                            opened_ffn_residual,
                                            expected_ffn_residual_reference);
                                    print_pipeline_metric("ffn_residual_end_to_end_vs_reference",
                                                          0.0, 0,
                                                          ffn_residual_end_to_end_stats.mse,
                                                          ffn_residual_end_to_end_stats.max_abs_error);

                                    std::cout << "Running final encoder-block LayerNorm on "
                                              << "FFN residual MPC shares with OpenBumbleBee/SPU "
                                              << "CHEETAH raw-share backend.\n";
                                    const std::vector<double> ffn_layernorm_gamma =
                                        make_layernorm_scale_vector();
                                    const std::vector<double> ffn_layernorm_beta =
                                        make_layernorm_bias_vector();
                                    const HostMatrix expected_encoder_output_from_opened =
                                        make_layernorm_reference_transposed(
                                            expected_ffn_residual_from_opened,
                                            ffn_layernorm_gamma,
                                            ffn_layernorm_beta,
                                            kLayerNormEpsilon);
                                    const HostMatrix expected_encoder_output_reference =
                                        make_layernorm_reference_transposed(
                                            expected_ffn_residual_reference,
                                            ffn_layernorm_gamma,
                                            ffn_layernorm_beta,
                                            kLayerNormEpsilon);
                                    const auto ffn_layernorm_mpc =
                                        run_openbumblebee_spu_layernorm_mpc(
                                            ffn_residual_mpc,
                                            ffn_layernorm_gamma,
                                            ffn_layernorm_beta);
                                    const HostMatrix opened_encoder_output =
                                        open_spu_matrix_payload_to_transposed(
                                            ffn_layernorm_mpc.p0,
                                            ffn_layernorm_mpc.p1);
                                    const ErrorStats ffn_layernorm_stats =
                                        compare_matrices(
                                            opened_encoder_output,
                                            expected_encoder_output_from_opened);
                                    std::cout << "===== OpenBumbleBee/SPU raw-share FFN LayerNorm summary =====\n";
                                    std::cout << "shape=" << kSequenceLength
                                              << "x" << kHiddenSize
                                              << ", ell=" << ffn_layernorm_mpc.p0.ell
                                              << ", f=" << ffn_layernorm_mpc.p0.scale
                                              << ", eps=" << std::scientific
                                              << kLayerNormEpsilon
                                              << std::defaultfloat << "\n";
                                    std::cout << std::fixed << std::setprecision(3)
                                              << "ffn_layernorm_protocol_time_ms="
                                              << ffn_layernorm_mpc.wall_ms
                                              << "\n"
                                              << "ffn_layernorm_protocol_comm_mib="
                                              << bytes_to_mib(ffn_layernorm_mpc.comm_bytes)
                                              << "\n"
                                              << "ffn_layernorm_output_share_mib="
                                              << bytes_to_mib(static_cast<std::uint64_t>(
                                                     (ffn_layernorm_mpc.p0.data.size() +
                                                      ffn_layernorm_mpc.p1.data.size()) *
                                                     sizeof(std::uint64_t)))
                                              << std::defaultfloat << "\n";
                                    if (g_emit_offline_online_breakdown) {
                                        std::cout << std::fixed << std::setprecision(3)
                                                  << "ffn_layernorm_comm_p0_mib="
                                                  << bytes_to_mib(ffn_layernorm_mpc.comm_p0_bytes)
                                                  << "\n"
                                                  << "ffn_layernorm_comm_p1_mib="
                                                  << bytes_to_mib(ffn_layernorm_mpc.comm_p1_bytes)
                                                  << "\n"
                                                  << "ffn_layernorm_comm_total_mib="
                                                  << bytes_to_mib(ffn_layernorm_mpc.comm_bytes)
                                                  << std::defaultfloat << "\n";
                                    }
                                    print_pipeline_metric("ffn_layernorm_spu",
                                                          ffn_layernorm_mpc.wall_ms,
                                                          ffn_layernorm_mpc.comm_bytes,
                                                          ffn_layernorm_stats.mse,
                                                          ffn_layernorm_stats.max_abs_error,
                                                          ffn_layernorm_mpc.phase_profile);
                                    std::cout << "Preparing final FFN LayerNorm output shares "
                                              << "as next-layer coefficient-packed RLWE input "
                                              << "with the same batched probabilistic R2F bridge.\n";
                                    const auto next_layer_input_rlwe =
                                        encrypt_coeff_matrix_from_raw_fm64_shares_ring_to_field(
                                            context, public_key,
                                            ffn_layernorm_mpc.p0,
                                            ffn_layernorm_mpc.p1,
                                            kHiddenSize, kSequenceLength,
                                            kLayerNormRlweBridgeEll,
                                            rows_per_ciphertext,
                                            input_scale,
                                            "NextLayerInput H^T",
                                            true);
                                    const HostMatrix opened_next_layer_input =
                                        decrypt_coeff_rlwe_matrix(
                                            context, secret_key,
                                            next_layer_input_rlwe.ciphertexts,
                                            kHiddenSize, kSequenceLength,
                                            rows_per_ciphertext);
                                    const ErrorStats next_layer_input_stats =
                                        compare_matrices(opened_next_layer_input,
                                                         opened_encoder_output);
                                    print_pipeline_metric(
                                        "ffn_layernorm_raw_share_to_next_layer_rlwe",
                                        next_layer_input_rlwe.wall_ms,
                                        next_layer_input_rlwe.comm_bytes,
                                        next_layer_input_stats.mse,
                                        next_layer_input_stats.max_abs_error,
                                        next_layer_input_rlwe.phase_profile);
                                    print_ckks_chain_stage(
                                        context,
                                        "next_layer_input_rlwe_from_ffn_layernorm",
                                        next_layer_input_rlwe.ciphertexts.front());
                                    const ErrorStats encoder_block_output_stats =
                                        compare_matrices(
                                            opened_encoder_output,
                                            expected_encoder_output_reference);
                                    print_pipeline_metric("encoder_block_output",
                                                          0.0, 0,
                                                          encoder_block_output_stats.mse,
                                                          encoder_block_output_stats.max_abs_error);
                                    std::cout << "Encoder block output shape: "
                                              << ckks_matrix::row_count(opened_encoder_output)
                                              << "x"
                                              << ckks_matrix::col_count(opened_encoder_output)
                                              << " as two OpenBumbleBee/SPU additive MPC shares.\n";
                                    if (ffn_layernorm_stats.max_abs_error >
                                        layernorm_tolerance) {
                                        std::cerr << "ERROR: FFN LayerNorm validation failed; "
                                                  << "max_abs_error exceeds "
                                                  << layernorm_tolerance << ".\n";
                                        return 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            std::cout << "Softmax rows set to 0; MPC softmax stage skipped.\n";
        }
        std::cout << "Output layout: 16 transposed attention score matrices, each 128x128.\n";
        std::cout << "Softmax output remains two additive MPC shares; validation opens only selected rows.\n";
        std::cout << "Final V^T*softmax^T output "
                  << (run_attention_value
                          ? "is produced as two additive MPC shares for selected rows.\n"
                          : "remains disabled for this target.\n");
        std::cout << "Attention output projection W_O^T*O^T "
                  << (run_attention_output_projection
                          ? "is produced as coefficient-packed RLWE, converted to MPC, "
                            "and residual-added with H^T in MPC.\n"
                          : "remains disabled for this target.\n");
        std::cout << "LayerNorm "
                  << (run_attention_layernorm
                          ? "is produced as two OpenBumbleBee/SPU additive MPC shares.\n"
                          : "remains disabled for this target.\n");
        std::cout << "FFN up projection W_1^T*H_attn^T "
                  << (run_ffn_up_projection
                          ? "is produced as coefficient-packed RLWE strips with shape 4096x128.\n"
                          : "remains disabled for this target.\n");
        std::cout << "FFN GeLU "
                  << (run_ffn_gelu
                          ? "is produced as two OpenBumbleBee/SPU additive MPC shares.\n"
                          : "remains disabled for this target.\n");
        std::cout << "FFN down projection W_2^T*GeLU^T "
                  << (run_ffn_down_projection
                          ? "is produced as coefficient-packed RLWE strips with shape 1024x128.\n"
                          : "remains disabled for this target.\n");
        std::cout << "Final FFN LayerNorm next-layer input "
                  << (run_ffn_down_projection
                          ? "is additionally materialized as coefficient-packed RLWE H^T strips.\n"
                          : "remains disabled for this target.\n");
        std::cout << "bert_qk_attention_scores passed.\n";
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
