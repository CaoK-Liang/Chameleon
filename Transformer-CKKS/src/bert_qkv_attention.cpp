#include "algorithm2.hpp"
#include "blas_ppmm.hpp"
#include "rlwe_batch_ccmm.hpp"
#include "matrix.hpp"
#include "modular_arith.hpp"
#include "options.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
#include "FloatingPoint/fixed-point.h"
#include "FloatingPoint/fp-math.h"
#include "Millionaire/millionaire.h"
#include "NonLinear/drelu-field.h"
#include "OT/ot_pack.h"
#include "utils/io_pack.h"
#endif

#if defined(CKKS_MATRIX_USE_OPENBLAS)
#include <cblas.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using ckks_matrix::HostMatrix;
using ckks_matrix::MatmulShape;
using ckks_matrix::MlweMatrixCiphertext;
using ckks_matrix::PtCtTimingStats;
using ComplexMatrix = std::vector<std::vector<std::complex<double>>>;

#ifndef TRANSFORMER_CKKS_Q_ONLY_DEFAULT
#define TRANSFORMER_CKKS_Q_ONLY_DEFAULT 0
#endif

#ifndef TRANSFORMER_CKKS_DEFAULT_BRANCH_THREADS
#define TRANSFORMER_CKKS_DEFAULT_BRANCH_THREADS 1
#endif

constexpr std::size_t kSequenceLength = 128;
constexpr std::size_t kHiddenSize = 1024;
constexpr std::size_t kPolyModulusDegree = 8192;
constexpr int kInputScaleBits = 40;
constexpr std::size_t kAttentionHeads = 16;
constexpr std::size_t kHeadDim = 64;
constexpr std::size_t kSincBlockDim = 64;
constexpr std::size_t kSincBlocksPerProjection = kAttentionHeads * 2;
bool g_emit_bridge_debug_breakdown = false;
bool g_enable_localhost_bridge_transport = true;
int g_sinc_pack_column_threads = 1;

struct ErrorStats {
    double max_abs_error = 0.0;
    double mse = 0.0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

struct ProjectionResult {
    std::string name;
    PtCtTimingStats timings;
    long long total_micros = 0;
    ErrorStats error;
    std::vector<seal::Ciphertext> output;
    std::vector<seal::Ciphertext> sinc_output;
    bool ok = false;
    std::string error_message;
};

struct ProjectionSpec {
    const char* name = nullptr;
    const HostMatrix* weight_transposed = nullptr;
    const HostMatrix* expected = nullptr;
    const std::vector<int64_t>* encoded_weight = nullptr;
};

long long elapsed_micros(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
}

double micros_to_ms(long long micros) {
    return static_cast<double>(micros) / 1000.0;
}

std::string errno_message(const char* operation) {
    return std::string(operation) + " failed: " + std::strerror(errno);
}

void close_fd_noexcept(int fd) {
    if (fd >= 0) {
        ::close(fd);
    }
}

void send_all_bytes(int fd, std::uint64_t byte_count) {
    static constexpr std::size_t kChunkSize = 1 << 20;
    std::vector<char> buffer(kChunkSize, 0);
    std::uint64_t remaining = byte_count;
    while (remaining > 0) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, buffer.size()));
        const char* ptr = buffer.data();
        std::size_t left = chunk;
        while (left > 0) {
            const ssize_t sent = ::send(fd, ptr, left, 0);
            if (sent < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(errno_message("send"));
            }
            if (sent == 0) {
                throw std::runtime_error(
                    "send returned zero during localhost bridge payload transfer");
            }
            ptr += sent;
            left -= static_cast<std::size_t>(sent);
        }
        remaining -= chunk;
    }
}

void recv_all_bytes(int fd, std::uint64_t byte_count) {
    static constexpr std::size_t kChunkSize = 1 << 20;
    std::vector<char> buffer(kChunkSize, 0);
    std::uint64_t remaining = byte_count;
    while (remaining > 0) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, buffer.size()));
        char* ptr = buffer.data();
        std::size_t left = chunk;
        while (left > 0) {
            const ssize_t received = ::recv(fd, ptr, left, 0);
            if (received < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(errno_message("recv"));
            }
            if (received == 0) {
                throw std::runtime_error(
                    "localhost bridge payload stream closed early");
            }
            ptr += received;
            left -= static_cast<std::size_t>(received);
        }
        remaining -= chunk;
    }
}

void transfer_localhost_payload_bytes(std::uint64_t byte_count,
                                      const char* label,
                                      const char* direction) {
    if (!g_enable_localhost_bridge_transport || byte_count == 0) {
        return;
    }

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        throw std::runtime_error(errno_message("socket"));
    }
    try {
        int one = 1;
        if (::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR,
                         &one, sizeof(one)) != 0) {
            throw std::runtime_error(errno_message("setsockopt"));
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error(errno_message("bind"));
        }
        if (::listen(listen_fd, 1) != 0) {
            throw std::runtime_error(errno_message("listen"));
        }
        socklen_t addr_len = sizeof(addr);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &addr_len) != 0) {
            throw std::runtime_error(errno_message("getsockname"));
        }
        const std::uint16_t port = ntohs(addr.sin_port);

        std::exception_ptr receiver_error;
        std::thread receiver([&]() {
            int conn_fd = -1;
            try {
                for (;;) {
                    conn_fd = ::accept(listen_fd, nullptr, nullptr);
                    if (conn_fd >= 0) {
                        break;
                    }
                    if (errno != EINTR) {
                        throw std::runtime_error(errno_message("accept"));
                    }
                }
                recv_all_bytes(conn_fd, byte_count);
            } catch (...) {
                receiver_error = std::current_exception();
            }
            close_fd_noexcept(conn_fd);
        });

        int client_fd = -1;
        try {
            client_fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (client_fd < 0) {
                throw std::runtime_error(errno_message("client socket"));
            }
            sockaddr_in peer{};
            peer.sin_family = AF_INET;
            peer.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            peer.sin_port = htons(port);
            if (::connect(client_fd, reinterpret_cast<sockaddr*>(&peer), sizeof(peer)) != 0) {
                throw std::runtime_error(errno_message("connect"));
            }
            send_all_bytes(client_fd, byte_count);
            ::shutdown(client_fd, SHUT_WR);
        } catch (...) {
            close_fd_noexcept(client_fd);
            close_fd_noexcept(listen_fd);
            listen_fd = -1;
            receiver.join();
            throw;
        }
        close_fd_noexcept(client_fd);
        receiver.join();
        if (receiver_error) {
            std::rethrow_exception(receiver_error);
        }
        close_fd_noexcept(listen_fd);
        listen_fd = -1;
    } catch (...) {
        close_fd_noexcept(listen_fd);
        throw;
    }

    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " localhost bridge transport: " << direction
                  << ", bytes=" << byte_count << ".\n";
    }
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

HostMatrix make_deterministic_matrix(
    std::size_t rows, std::size_t cols, std::uint64_t seed, double amplitude) {
    HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    std::uint64_t state = seed;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const std::uint64_t bits = splitmix64(state);
            const int centered = static_cast<int>(bits % 2001ULL) - 1000;
            matrix[row][col] = amplitude * static_cast<double>(centered) / 1000.0;
        }
    }
    return matrix;
}

HostMatrix transpose_matrix(const HostMatrix& matrix) {
    const std::size_t rows = ckks_matrix::row_count(matrix);
    const std::size_t cols = ckks_matrix::col_count(matrix);
    HostMatrix transposed(cols, std::vector<double>(rows, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        if (matrix[row].size() != cols) {
            throw std::invalid_argument("ragged matrix cannot be transposed");
        }
        for (std::size_t col = 0; col < cols; ++col) {
            transposed[col][row] = matrix[row][col];
        }
    }
    return transposed;
}

HostMatrix multiply_left_plain(const HostMatrix& left, const HostMatrix& right) {
    const std::size_t rows = ckks_matrix::row_count(left);
    const std::size_t shared = ckks_matrix::col_count(left);
    const std::size_t right_rows = ckks_matrix::row_count(right);
    const std::size_t cols = ckks_matrix::col_count(right);
    if (shared != right_rows) {
        throw std::invalid_argument("reference multiply shape mismatch");
    }

    HostMatrix result(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t k = 0; k < shared; ++k) {
            const double value = left[row][k];
            if (value == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                result[row][col] += value * right[k][col];
            }
        }
    }
    return result;
}

ErrorStats compare_matrices(const HostMatrix& actual, const HostMatrix& expected) {
    const std::size_t rows = ckks_matrix::row_count(actual);
    const std::size_t cols = ckks_matrix::col_count(actual);
    if (rows != ckks_matrix::row_count(expected) || cols != ckks_matrix::col_count(expected)) {
        throw std::invalid_argument("comparison shape mismatch");
    }

    ErrorStats stats;
    long double squared_sum = 0.0L;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double diff = actual[row][col] - expected[row][col];
            const double error = std::abs(diff);
            squared_sum += static_cast<long double>(error) * static_cast<long double>(error);
            if (error > stats.max_abs_error) {
                stats.max_abs_error = error;
                stats.worst_row = row;
                stats.worst_col = col;
                stats.worst_actual = actual[row][col];
                stats.worst_expected = expected[row][col];
            }
        }
    }
    stats.mse = static_cast<double>(
        squared_sum / static_cast<long double>(rows * cols));
    return stats;
}

void print_modulus_bits(const std::vector<int>& bits) {
    std::cout << "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            std::cout << ",";
        }
        std::cout << bits[i];
    }
    std::cout << "}";
}

std::vector<int> first_level_modulus_bits(const seal::SEALContext& context) {
    std::vector<int> bits;
    const auto data = context.get_context_data(context.first_parms_id());
    if (!data) {
        return bits;
    }

    for (std::size_t i = 0; i < data->parms().coeff_modulus().size(); ++i) {
        bits.push_back(data->parms().coeff_modulus()[i].bit_count());
    }
    return bits;
}

void print_context_summary(const seal::SEALContext& context) {
    std::cout << "Actual first-level modulus bits: ";
    print_modulus_bits(first_level_modulus_bits(context));
    std::cout << std::endl;
}

void print_timing_line(const ProjectionResult& result) {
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

void print_error_line(const ProjectionResult& result) {
    std::cout << result.name
              << ": max_abs_error=" << std::scientific << std::setprecision(6)
              << result.error.max_abs_error
              << ", mse=" << result.error.mse
              << std::defaultfloat
              << ", worst=(" << result.error.worst_row << "," << result.error.worst_col << ")"
              << ", actual=" << result.error.worst_actual
              << ", expected=" << result.error.worst_expected
              << std::endl;
}


struct ProjectionSincBlockIndex {
    std::size_t head_base = 0;
    std::size_t token_base = 0;
};

std::vector<ProjectionSincBlockIndex> make_projection_sinc_block_indices() {
    static_assert(kAttentionHeads * kHeadDim == kHiddenSize, "invalid attention head layout");
    static_assert(kSequenceLength == 2 * kSincBlockDim, "projection SinC packing expects two token blocks");
    std::vector<ProjectionSincBlockIndex> indices;
    indices.reserve(kSincBlocksPerProjection);
    for (std::size_t head = 0; head < kAttentionHeads; ++head) {
        for (std::size_t token_block = 0; token_block < 2; ++token_block) {
            indices.push_back({head * kHeadDim, token_block * kSincBlockDim});
        }
    }
    return indices;
}

std::vector<HostMatrix> make_projection_sinc_blocks(
    const HostMatrix& projection_transposed,
    const std::vector<ProjectionSincBlockIndex>& indices) {
    if (ckks_matrix::row_count(projection_transposed) != kHiddenSize ||
        ckks_matrix::col_count(projection_transposed) != kSequenceLength) {
        throw std::invalid_argument("projection SinC packing expects a 1024x128 transposed matrix");
    }
    std::vector<HostMatrix> blocks;
    blocks.reserve(indices.size());
    for (const auto& index : indices) {
        HostMatrix block(kSincBlockDim, std::vector<double>(kSincBlockDim, 0.0));
        for (std::size_t feature = 0; feature < kSincBlockDim; ++feature) {
            for (std::size_t token = 0; token < kSincBlockDim; ++token) {
                block[feature][token] =
                    projection_transposed[index.head_base + feature][index.token_base + token];
            }
        }
        blocks.push_back(std::move(block));
    }
    return blocks;
}

std::vector<HostMatrix> make_projection_sinc_blocks(const HostMatrix& projection_transposed) {
    return make_projection_sinc_blocks(projection_transposed, make_projection_sinc_block_indices());
}

ErrorStats compare_block_batches(const std::vector<HostMatrix>& actual,
                                 const std::vector<HostMatrix>& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("SinC block batch size mismatch");
    }
    ErrorStats worst;
    long double squared_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const ErrorStats stats = compare_matrices(actual[i], expected[i]);
        if (stats.max_abs_error > worst.max_abs_error) {
            worst = stats;
        }
        squared_sum += static_cast<long double>(stats.mse) *
                       static_cast<long double>(kSincBlockDim * kSincBlockDim);
        count += kSincBlockDim * kSincBlockDim;
    }
    worst.mse = static_cast<double>(squared_sum / static_cast<long double>(count));
    return worst;
}


struct MpcMatrixShares {
    HostMatrix p0;
    HostMatrix p1;
    std::uint64_t comm_bytes = 0;
    std::uint64_t offline_comm_bytes = 0;
    std::uint64_t online_comm_bytes = 0;
    double offline_ms = 0.0;
    double online_ms = 0.0;
    double wall_ms = 0.0;
};

struct SincRealDftPlan {
    std::size_t slot_count = 0;
    std::size_t subring_degree = 0;
    std::vector<double> real_weights;
    std::vector<double> imag_weights;
};

SincRealDftPlan make_sinc_real_dft_plan(std::size_t slot_count) {
    if (slot_count == 0) {
        throw std::invalid_argument("SinC real DFT plan needs at least one slot");
    }
    constexpr double pi = 3.141592653589793238462643383279502884;
    SincRealDftPlan plan;
    plan.slot_count = slot_count;
    plan.subring_degree = 2 * slot_count;
    plan.real_weights.assign(plan.subring_degree * plan.slot_count, 0.0);
    plan.imag_weights.assign(plan.subring_degree * plan.slot_count, 0.0);

    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        for (std::size_t t = 0; t < plan.slot_count; ++t) {
            const double angle = pi * static_cast<double>((2 * t + 1) * n) /
                                 static_cast<double>(plan.subring_degree);
            plan.real_weights[n * plan.slot_count + t] =
                2.0 * std::cos(angle) / static_cast<double>(plan.subring_degree);
            plan.imag_weights[n * plan.slot_count + t] =
                2.0 * std::sin(angle) / static_cast<double>(plan.subring_degree);
        }
    }
    return plan;
}

void sinc_real_slots_encode_with_plan(const SincRealDftPlan& plan,
                                      const std::vector<double>& slots,
                                      std::vector<double>& coeffs) {
    if (slots.size() > plan.slot_count) {
        throw std::invalid_argument("too many active SinC slots for DFT plan");
    }
    coeffs.assign(plan.subring_degree, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        const double* weights = plan.real_weights.data() + n * plan.slot_count;
        double sum = 0.0;
        for (std::size_t t = 0; t < slots.size(); ++t) {
            sum += slots[t] * weights[t];
        }
        coeffs[n] = sum;
    }
}

void sinc_complex_slots_encode_with_plan(const SincRealDftPlan& plan,
                                         const std::vector<std::complex<double>>& slots,
                                         std::vector<double>& coeffs) {
    if (slots.size() > plan.slot_count) {
        throw std::invalid_argument("too many active complex SinC slots for DFT plan");
    }
    coeffs.assign(plan.subring_degree, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        const double* real_weights = plan.real_weights.data() + n * plan.slot_count;
        const double* imag_weights = plan.imag_weights.data() + n * plan.slot_count;
        double sum = 0.0;
        for (std::size_t t = 0; t < slots.size(); ++t) {
            sum += slots[t].real() * real_weights[t] + slots[t].imag() * imag_weights[t];
        }
        coeffs[n] = sum;
    }
}

std::vector<std::complex<double>> sinc_complex_slots_decode_with_plan(
    const SincRealDftPlan& plan,
    const std::vector<double>& coeffs) {
    if (coeffs.size() != plan.subring_degree) {
        throw std::invalid_argument("complex SinC decode coefficient count mismatch");
    }
    std::vector<std::complex<double>> slots(plan.slot_count, {0.0, 0.0});
    const double decode_scale = static_cast<double>(plan.subring_degree) / 2.0;
    for (std::size_t t = 0; t < plan.slot_count; ++t) {
        double real = 0.0;
        double imag = 0.0;
        for (std::size_t n = 0; n < plan.subring_degree; ++n) {
            const std::size_t index = n * plan.slot_count + t;
            real += coeffs[n] * plan.real_weights[index];
            imag += coeffs[n] * plan.imag_weights[index];
        }
        slots[t] = {decode_scale * real, decode_scale * imag};
    }
    return slots;
}

struct SincPackingPrecompute {
    std::size_t matrix_dim = 0;
    std::size_t ring_degree = 0;
    std::size_t subring_degree = 0;
    std::size_t slot_count = 0;
    SincRealDftPlan dft_plan;
    std::vector<std::size_t> coeff_index_map;
};

SincPackingPrecompute make_sinc_packing_precompute(
    const seal::SEALContext& context,
    std::size_t matrix_dim) {
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for SinC precompute");
    }
    SincPackingPrecompute precompute;
    precompute.matrix_dim = matrix_dim;
    precompute.ring_degree = data->parms().poly_modulus_degree();
    if (precompute.ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    precompute.subring_degree = precompute.ring_degree / matrix_dim;
    precompute.slot_count = precompute.subring_degree / 2;
    precompute.dft_plan = make_sinc_real_dft_plan(precompute.slot_count);
    precompute.coeff_index_map.assign(matrix_dim * precompute.subring_degree, 0);
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
            precompute.coeff_index_map[row * precompute.subring_degree + h] = row + h * matrix_dim;
        }
    }
    return precompute;
}

struct FreshZeroCiphertextPool {
    std::vector<seal::Ciphertext> ciphertexts;
    std::size_t next = 0;

    seal::Ciphertext take(double scale) {
        if (next >= ciphertexts.size()) {
            throw std::runtime_error("fresh encrypted-zero pool exhausted");
        }
        seal::Ciphertext result = std::move(ciphertexts[next++]);
        result.scale() = scale;
        return result;
    }
};

FreshZeroCiphertextPool make_fresh_zero_ciphertext_pool(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    std::size_t count,
    double scale) {
    FreshZeroCiphertextPool pool;
    pool.ciphertexts.reserve(count);
    seal::Encryptor encryptor(context, public_key);
    const auto parms_id = context.first_parms_id();
    for (std::size_t i = 0; i < count; ++i) {
        seal::Ciphertext encrypted_zero;
        encryptor.encrypt_zero(parms_id, encrypted_zero);
        encrypted_zero.scale() = scale;
        pool.ciphertexts.push_back(std::move(encrypted_zero));
    }
    return pool;
}

std::uint64_t sample_modulus_element(std::uint64_t& state, std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

struct RingShareVectors {
    std::vector<std::int64_t> p0;
    std::vector<std::int64_t> p1;
    std::uint64_t comm_bytes = 0;
};

int modulus_bit_length(std::uint64_t modulus) {
    int bits = 0;
    while (modulus != 0) {
        ++bits;
        modulus >>= 1;
    }
    return bits;
}

std::uint16_t reserve_sci_port() {
    constexpr std::uint32_t port_min = 20000;
    constexpr std::uint32_t port_step = 200;
    constexpr std::uint32_t port_slots = 200;
    static const std::uint32_t start_offset = port_step * static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count() %
        port_slots);
    static std::atomic<std::uint32_t> next{0};
    const std::uint32_t offset =
        (start_offset + port_step * (next.fetch_add(1) % port_slots)) %
        (port_step * port_slots);
    return static_cast<std::uint16_t>(port_min + offset);
}

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
struct ReusableSciPartyRuntime {
    int party = 0;
    std::unique_ptr<sci::IOPack> iopack;
    std::unique_ptr<sci::OTPack> otpack;
    std::unique_ptr<FPMath> fpmath;

    ReusableSciPartyRuntime(int runtime_party, std::uint16_t port)
        : party(runtime_party) {
        iopack = std::make_unique<sci::IOPack>(party, port, "127.0.0.1");
        otpack = std::make_unique<sci::OTPack>(iopack.get(), party);
        fpmath = std::make_unique<FPMath>(party, iopack.get(), otpack.get());
    }
};

struct ReusableSci2pcRuntime {
    std::uint16_t port = 0;
    std::unique_ptr<ReusableSciPartyRuntime> alice;
    std::unique_ptr<ReusableSciPartyRuntime> bob;

    explicit ReusableSci2pcRuntime(std::uint16_t runtime_port) : port(runtime_port) {
        std::exception_ptr eptr0;
        std::exception_ptr eptr1;
        std::thread alice_thread([&]() {
            try {
                alice = std::make_unique<ReusableSciPartyRuntime>(sci::ALICE, port);
            } catch (...) {
                eptr0 = std::current_exception();
            }
        });
        std::thread bob_thread([&]() {
            try {
                bob = std::make_unique<ReusableSciPartyRuntime>(sci::BOB, port);
            } catch (...) {
                eptr1 = std::current_exception();
            }
        });
        alice_thread.join();
        bob_thread.join();
        if (eptr0) {
            std::rethrow_exception(eptr0);
        }
        if (eptr1) {
            std::rethrow_exception(eptr1);
        }
    }

    ReusableSciPartyRuntime& for_party(int runtime_party) {
        return runtime_party == sci::ALICE ? *alice : *bob;
    }
};

class ReusableSciRuntimePool {
public:
    ReusableSci2pcRuntime& get(std::size_t index) {
        std::lock_guard<std::mutex> lock(mu_);
        while (runtimes_.size() <= index) {
            const std::uint16_t port = reserve_sci_port();
            const auto start = std::chrono::steady_clock::now();
            runtimes_.push_back(std::make_unique<ReusableSci2pcRuntime>(port));
            const double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::cout << "Reusable SCI runtime[" << (runtimes_.size() - 1)
                      << "] ready on port " << port
                      << ", setup_excluded_ms=" << std::fixed << std::setprecision(3)
                      << setup_ms << std::defaultfloat
                      << " (runtime/base OT warmup; excluded from protocol metrics)\n";
        }
        return *runtimes_[index];
    }

    void prewarm(std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            (void)get(i);
        }
    }
private:
    std::mutex mu_;
    std::vector<std::unique_ptr<ReusableSci2pcRuntime>> runtimes_;
};

ReusableSciRuntimePool& reusable_sci_runtime_pool() {
    static ReusableSciRuntimePool pool;
    return pool;
}

void prewarm_reusable_sci_runtime_pool(std::size_t count) {
    reusable_sci_runtime_pool().prewarm(count);
}
class BumbleBeeStyleBitB2A {
public:
    BumbleBeeStyleBitB2A(int party, sci::OTPack& otpack)
        : party_(party), otpack_(otpack) {}

    std::vector<std::int64_t> exact_single_bit(
        const std::vector<std::uint8_t>& bit_share) const {
        // Mirrors BumbleBee/Cheetah BasicOTProtocols::SingleB2A: keep the
        // application code at the B2A abstraction level and hide raw OT calls
        // inside the protocol helper. Here we need exact small integer shares
        // for the public correction bits, not modulo-2^k shares, before local
        // CKKS SinC re-encoding.
        constexpr std::int64_t kCorrectionMaskRange = 2;
        const std::size_t count = bit_share.size();
        std::vector<std::int64_t> signed_share(count, 0);
        if (count == 0) {
            return signed_share;
        }
        if (party_ == sci::ALICE) {
            sci::PRG128 prg;
            std::vector<std::uint64_t> random_words(count, 0);
            prg.random_data(random_words.data(),
                            static_cast<int>(random_words.size() * sizeof(std::uint64_t)));
            std::vector<std::array<std::uint64_t, 2>> owned_messages(count);
            std::vector<std::uint64_t*> ot_messages(count, nullptr);
            for (std::size_t i = 0; i < count; ++i) {
                const std::int64_t mask = static_cast<std::int64_t>(
                    random_words[i] % static_cast<std::uint64_t>(2 * kCorrectionMaskRange + 1)) -
                    kCorrectionMaskRange;
                signed_share[i] = mask;
                const std::int64_t alice_bit = static_cast<std::int64_t>(bit_share[i] & 1U);
                owned_messages[i][0] = static_cast<std::uint64_t>(alice_bit - mask);
                owned_messages[i][1] = static_cast<std::uint64_t>((1 - alice_bit) - mask);
                ot_messages[i] = owned_messages[i].data();
            }
            otpack_.iknp_straight->send(ot_messages.data(), static_cast<int>(count), 64);
        } else {
            std::vector<std::uint8_t> choices(count, 0);
            std::vector<std::uint64_t> received(count, 0);
            for (std::size_t i = 0; i < count; ++i) {
                choices[i] = bit_share[i] & 1U;
            }
            otpack_.iknp_straight->recv(received.data(), choices.data(), static_cast<int>(count), 64);
            for (std::size_t i = 0; i < count; ++i) {
                signed_share[i] = static_cast<std::int64_t>(received[i]);
            }
        }
        return signed_share;
    }
private:
    int party_;
    sci::OTPack& otpack_;
};

RingShareVectors field_to_ring_shares_with_ezpc_sci(
    const std::vector<std::uint64_t>& p0_q,
    const std::vector<std::uint64_t>& p1_q,
    std::uint64_t modulus,
    const char* label) {
    if (p0_q.size() != p1_q.size()) {
        throw std::invalid_argument("SCI field-to-ring share size mismatch");
    }
    const std::size_t count = p0_q.size();
    RingShareVectors result;
    result.p0.assign(count, 0);
    result.p1.assign(count, 0);
    if (count == 0) {
        return result;
    }

    const int bitlength = modulus_bit_length(modulus);
    if (bitlength > 63) {
        throw std::invalid_argument("BumbleBee-style SCI field2ring expects a <=63-bit modulus here");
    }
    const std::uint64_t ring_mask = bitlength == 64 ? ~0ULL : ((1ULL << bitlength) - 1);
    const std::uint64_t sign_bit = 1ULL << (bitlength - 1);
    auto center_ring_value = [&](std::uint64_t value) -> std::int64_t {
        value &= ring_mask;
        if ((value & sign_bit) == 0) {
            return static_cast<std::int64_t>(value);
        }
        const __int128 centered =
            static_cast<__int128>(value) - (static_cast<__int128>(1) << bitlength);
        return static_cast<std::int64_t>(centered);
    };

    ReusableSci2pcRuntime& runtime = reusable_sci_runtime_pool().get(0);
    std::exception_ptr eptr0;
    std::exception_ptr eptr1;
    std::uint64_t comm0 = 0;
    std::uint64_t comm1 = 0;

    auto party_worker = [&](int party,
                            const std::vector<std::uint64_t>& q_share,
                            std::vector<std::int64_t>& ring_share,
                            std::uint64_t& comm_out,
                            std::exception_ptr& eptr) {
        try {
            ReusableSciPartyRuntime& party_runtime = runtime.for_party(party);
            sci::IOPack& iopack = *party_runtime.iopack;
            sci::OTPack& otpack = *party_runtime.otpack;
            const std::uint64_t comm_start = iopack.get_comm();
            XTProtocol xt(party, &iopack, &otpack);

            std::vector<std::uint64_t> mutable_share(q_share.begin(), q_share.end());
            std::vector<std::uint8_t> msb_share(count, 0);
            std::vector<std::uint8_t> wrap_share(count, 0);
            xt.aux->MSB_to_Wrap(mutable_share.data(), msb_share.data(), wrap_share.data(),
                                static_cast<int32_t>(count), bitlength);

            for (std::size_t i = 0; i < count; ++i) {
                const std::uint64_t converted =
                    (mutable_share[i] % modulus -
                     (static_cast<std::uint64_t>(wrap_share[i] & 1U) * modulus)) &
                    ring_mask;
                ring_share[i] = center_ring_value(converted);
            }
            comm_out = iopack.get_comm() - comm_start;
        } catch (...) {
            eptr = std::current_exception();
        }
    };

    std::thread p0_thread(party_worker, sci::ALICE, std::cref(p0_q),
                          std::ref(result.p0), std::ref(comm0), std::ref(eptr0));
    std::thread p1_thread(party_worker, sci::BOB, std::cref(p1_q),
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
    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " EzPC/SCI BumbleBee-style F2R: converted " << count
                  << " coefficient shares over localhost 2PC, comm="
                  << result.comm_bytes << " bytes.\n";
    }
    return result;
}
#else
RingShareVectors field_to_ring_shares_with_ezpc_sci(
    const std::vector<std::uint64_t>& p0_q,
    const std::vector<std::uint64_t>& p1_q,
    std::uint64_t modulus,
    const char*) {
    RingShareVectors result;
    result.p0.resize(p0_q.size());
    result.p1.resize(p1_q.size());
    for (std::size_t i = 0; i < p0_q.size(); ++i) {
        const std::uint64_t combined = ckks_matrix::add_mod(p0_q[i], p1_q[i], modulus);
        const std::int64_t centered_combined = ckks_matrix::centered_from_mod(combined, modulus);
        result.p1[i] = ckks_matrix::centered_from_mod(p1_q[i], modulus);
        result.p0[i] = centered_combined - result.p1[i];
    }
    return result;
}
#endif

MpcMatrixShares secure_coeff_rlwe_to_mpc_matrix_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext,
    std::uint64_t seed,
    const char* label) {
    if (ciphertexts.empty()) {
        throw std::invalid_argument("secure CKKScoeff->MPC conversion needs ciphertexts");
    }
    const auto bridge_start = std::chrono::steady_clock::now();
    (void)public_key;
    struct CoeffShareEntry {
        std::size_t row;
        std::size_t col;
        std::uint64_t p0_q;
        std::uint64_t p1_q;
    };

    MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::vector<CoeffShareEntry> entries;
    entries.reserve(rows * cols);

    seal::Decryptor decryptor(context, secret_key);
    std::uint64_t active_modulus = 0;
    double active_scale = 0.0;
    std::uint64_t masked_ciphertext_comm_bytes = 0;
    for (std::size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        const seal::Ciphertext& ct = ciphertexts[strip];
        const auto parms_id = ct.parms_id();
        const auto data = context.get_context_data(parms_id);
        if (!data) {
            throw std::invalid_argument("invalid parms_id in secure CKKScoeff->MPC conversion");
        }
        if (!ct.is_ntt_form()) {
            throw std::invalid_argument("secure CKKScoeff->MPC conversion expects NTT ciphertexts");
        }
        const std::size_t ring_degree = data->parms().poly_modulus_degree();
        const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
        if (moduli.empty()) {
            throw std::invalid_argument("secure CKKScoeff->MPC conversion saw empty modulus chain");
        }
        if (rows_per_ciphertext * cols > ring_degree) {
            throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
        }
        if (active_modulus == 0) {
            active_modulus = moduli.front();
            active_scale = ct.scale();
        } else if (active_modulus != moduli.front()) {
            throw std::invalid_argument("secure CKKScoeff->MPC conversion saw inconsistent moduli");
        }

        std::vector<std::uint64_t> mask_coeffs(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                mask_coeffs[base + i] = sample_modulus_element(seed, modulus);
            }
        }

        std::vector<std::uint64_t> mask_ntt = mask_coeffs;
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, mask_ntt.data());

        seal::Ciphertext masked = ct;
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                masked.data(0)[base + i] =
                    ckks_matrix::add_mod(masked.data(0)[base + i],
                                         mask_ntt[base + i], modulus);
            }
        }
        masked_ciphertext_comm_bytes += static_cast<std::uint64_t>(
            masked.save_size(seal::compr_mode_type::none));

        seal::Plaintext masked_plain;
        decryptor.decrypt(masked, masked_plain);
        std::vector<std::uint64_t> masked_coeffs(
            masked_plain.data(), masked_plain.data() + masked_plain.coeff_count());
        ckks_matrix::transform_poly_from_ntt_inplace(context, parms_id, masked_coeffs.data());

        const std::uint64_t modulus = moduli.front();
        for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
            const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ciphertext + row_in_strip;
                const std::uint64_t p0_q = masked_coeffs[coeff_index] % modulus;
                const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                entries.push_back({row, col, p0_q, p1_q});
            }
        }
    }

    const auto masked_transport_start = std::chrono::steady_clock::now();
    transfer_localhost_payload_bytes(masked_ciphertext_comm_bytes, label,
                                     "P1->P0 masked coefficient-RLWE ciphertexts");
    const double masked_transport_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() -
                                           masked_transport_start)
                                           .count();

    std::vector<std::uint64_t> p0_q(entries.size(), 0);
    std::vector<std::uint64_t> p1_q(entries.size(), 0);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        p0_q[i] = entries[i].p0_q;
        p1_q[i] = entries[i].p1_q;
    }
    const auto ring_shares = field_to_ring_shares_with_ezpc_sci(p0_q, p1_q, active_modulus, label);
    shares.offline_comm_bytes = 0;
    shares.online_comm_bytes = masked_ciphertext_comm_bytes + ring_shares.comm_bytes;
    const std::uint64_t rlwe_to_mpc_comm_bytes =
        shares.offline_comm_bytes + shares.online_comm_bytes;
    shares.comm_bytes = rlwe_to_mpc_comm_bytes;
    shares.wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - bridge_start)
                         .count();
    shares.offline_ms = 0.0;
    shares.online_ms = shares.wall_ms;
    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " RLWE->MPC Algorithm 1 comm: masked_ciphertexts="
                  << masked_ciphertext_comm_bytes
                  << " bytes, f2r=" << ring_shares.comm_bytes
                  << " bytes, masked_transport_ms=" << masked_transport_ms
                  << ", offline="
                  << shares.offline_comm_bytes
                  << " bytes, online_total=" << shares.online_comm_bytes
                  << " bytes, total=" << rlwe_to_mpc_comm_bytes << " bytes.\n";
    }
    for (std::size_t i = 0; i < entries.size(); ++i) {
        shares.p0[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p0[i]) / active_scale;
        shares.p1[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p1[i]) / active_scale;
    }

    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " secure CKKScoeff->MPC: P1 adds a plaintext random "
                  << "polynomial mask to the ciphertext and sends only masked ciphertexts; "
                  << "P0 decrypts Encode(x)+r, P1 keeps -r, then F2R uses EzPC/SCI "
                  << "BumbleBee-style field2ring.\n";
    }
    return shares;
}

void validate_sinc_share_batches(const std::vector<HostMatrix>& p0_blocks,
                                 const std::vector<HostMatrix>& p1_blocks,
                                 std::size_t matrix_dim) {
    if (p0_blocks.size() != p1_blocks.size() || p0_blocks.empty()) {
        throw std::invalid_argument("SinC MPC share batch size mismatch");
    }
    for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
        if (ckks_matrix::row_count(p0_blocks[batch]) != matrix_dim ||
            ckks_matrix::col_count(p0_blocks[batch]) != matrix_dim ||
            ckks_matrix::row_count(p1_blocks[batch]) != matrix_dim ||
            ckks_matrix::col_count(p1_blocks[batch]) != matrix_dim) {
            throw std::invalid_argument("SinC MPC share matrix shape mismatch");
        }
    }
}

std::size_t complex_row_count(const ComplexMatrix& matrix) {
    return matrix.size();
}

std::size_t complex_col_count(const ComplexMatrix& matrix) {
    return matrix.empty() ? 0 : matrix.front().size();
}

void validate_sinc_complex_share_batches(const std::vector<ComplexMatrix>& p0_blocks,
                                         const std::vector<ComplexMatrix>& p1_blocks,
                                         std::size_t matrix_dim) {
    if (p0_blocks.size() != p1_blocks.size() || p0_blocks.empty()) {
        throw std::invalid_argument("complex SinC MPC share batch size mismatch");
    }
    for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
        if (complex_row_count(p0_blocks[batch]) != matrix_dim ||
            complex_col_count(p0_blocks[batch]) != matrix_dim ||
            complex_row_count(p1_blocks[batch]) != matrix_dim ||
            complex_col_count(p1_blocks[batch]) != matrix_dim) {
            throw std::invalid_argument("complex SinC MPC share matrix shape mismatch");
        }
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            if (p0_blocks[batch][row].size() != matrix_dim ||
                p1_blocks[batch][row].size() != matrix_dim) {
                throw std::invalid_argument("ragged complex SinC MPC share matrix");
            }
        }
    }
}

std::vector<seal::Ciphertext> encrypt_sinc_matrix_columns_from_mpc_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const std::vector<HostMatrix>& p0_blocks,
    const std::vector<HostMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    const char* label,
    const SincPackingPrecompute* precompute = nullptr,
    FreshZeroCiphertextPool* zero_pool = nullptr) {
    validate_sinc_share_batches(p0_blocks, p1_blocks, matrix_dim);
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for MPC->CKKSSinC conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    SincPackingPrecompute local_precompute;
    const SincPackingPrecompute* sinc_precompute = precompute;
    if (sinc_precompute == nullptr) {
        local_precompute = make_sinc_packing_precompute(context, matrix_dim);
        sinc_precompute = &local_precompute;
    }
    if (sinc_precompute->matrix_dim != matrix_dim || sinc_precompute->ring_degree != ring_degree ||
        sinc_precompute->subring_degree != subring_degree || sinc_precompute->slot_count != slot_count) {
        throw std::invalid_argument("SinC precompute does not match the requested packing shape");
    }
    if (p0_blocks.size() > slot_count) {
        throw std::invalid_argument("SinC MPC packing has more blocks than local slots");
    }

    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    const SincRealDftPlan& sinc_plan = sinc_precompute->dft_plan;
    std::vector<seal::Ciphertext> columns(matrix_dim);
    std::vector<std::uint64_t> column_comm_bytes(matrix_dim, 0);
    const int column_threads =
        zero_pool == nullptr ? std::max(1, g_sinc_pack_column_threads) : 1;

    auto pack_column = [&](std::size_t col) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<double> p0_slots(p0_blocks.size(), 0.0);
        std::vector<double> p1_slots(p1_blocks.size(), 0.0);
        std::vector<double> p0_coeffs;
        std::vector<double> p1_coeffs;

        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
                p0_slots[batch] = p0_blocks[batch][row][col];
                p1_slots[batch] = p1_blocks[batch][row][col];
            }
            sinc_real_slots_encode_with_plan(sinc_plan, p0_slots, p0_coeffs);
            sinc_real_slots_encode_with_plan(sinc_plan, p1_slots, p1_coeffs);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t h = 0; h < subring_degree; ++h) {
                    const std::size_t coeff_index =
                        sinc_precompute->coeff_index_map[row * subring_degree + h];
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p0_coeffs[h], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p1_coeffs[h], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());
        seal::Ciphertext encrypted;
        if (zero_pool != nullptr) {
            encrypted = zero_pool->take(static_cast<double>(scale));
        } else {
            seal::Encryptor encryptor(context, public_key);
            encryptor.encrypt_zero(parms_id, encrypted);
            encrypted.scale() = static_cast<double>(scale);
        }
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i], p0_plain_ntt[base + i], modulus);
            }
        }
        column_comm_bytes[col] = static_cast<std::uint64_t>(
            encrypted.save_size(seal::compr_mode_type::none));
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i], p1_plain_ntt[base + i], modulus);
            }
        }
        columns[col] = std::move(encrypted);
    };

    if (column_threads > 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(column_threads)
#endif
        for (long long col = 0; col < static_cast<long long>(matrix_dim); ++col) {
            pack_column(static_cast<std::size_t>(col));
        }
    } else {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            pack_column(col);
        }
    }

    std::uint64_t mpc_to_sinc_comm_bytes = 0;
    for (std::uint64_t bytes : column_comm_bytes) {
        mpc_to_sinc_comm_bytes += bytes;
    }
    transfer_localhost_payload_bytes(mpc_to_sinc_comm_bytes, label,
                                     "P0->P1 SinC ciphertext batch");

    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " MPC->SinC comm: p0_sinc_ciphertexts="
                  << mpc_to_sinc_comm_bytes << " bytes.\n";
        std::cout << label << " secure MPC->CKKSSinC: P0 encrypted its SinC share; P1 added its plaintext SinC share.\n";
    }
    return columns;
}

std::vector<seal::Ciphertext> encrypt_complex_sinc_matrix_columns_from_mpc_shares(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const std::vector<ComplexMatrix>& p0_blocks,
    const std::vector<ComplexMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    const char* label,
    const SincPackingPrecompute* precompute = nullptr,
    FreshZeroCiphertextPool* zero_pool = nullptr) {
    validate_sinc_complex_share_batches(p0_blocks, p1_blocks, matrix_dim);
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for complex MPC->CKKSSinC conversion");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    SincPackingPrecompute local_precompute;
    const SincPackingPrecompute* sinc_precompute = precompute;
    if (sinc_precompute == nullptr) {
        local_precompute = make_sinc_packing_precompute(context, matrix_dim);
        sinc_precompute = &local_precompute;
    }
    if (sinc_precompute->matrix_dim != matrix_dim || sinc_precompute->ring_degree != ring_degree ||
        sinc_precompute->subring_degree != subring_degree || sinc_precompute->slot_count != slot_count) {
        throw std::invalid_argument("complex SinC precompute does not match the requested packing shape");
    }
    if (p0_blocks.size() > slot_count) {
        throw std::invalid_argument("complex SinC MPC packing has more blocks than local slots");
    }

    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    const SincRealDftPlan& sinc_plan = sinc_precompute->dft_plan;
    std::vector<seal::Ciphertext> columns(matrix_dim);
    std::vector<std::uint64_t> column_comm_bytes(matrix_dim, 0);
    const int column_threads =
        zero_pool == nullptr ? std::max(1, g_sinc_pack_column_threads) : 1;

    auto pack_column = [&](std::size_t col) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::complex<double>> p0_slots(p0_blocks.size(), {0.0, 0.0});
        std::vector<std::complex<double>> p1_slots(p1_blocks.size(), {0.0, 0.0});
        std::vector<double> p0_coeffs;
        std::vector<double> p1_coeffs;

        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
                p0_slots[batch] = p0_blocks[batch][row][col];
                p1_slots[batch] = p1_blocks[batch][row][col];
            }
            sinc_complex_slots_encode_with_plan(sinc_plan, p0_slots, p0_coeffs);
            sinc_complex_slots_encode_with_plan(sinc_plan, p1_slots, p1_coeffs);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t h = 0; h < subring_degree; ++h) {
                    const std::size_t coeff_index =
                        sinc_precompute->coeff_index_map[row * subring_degree + h];
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p0_coeffs[h], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(p1_coeffs[h], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, p1_plain_ntt.data());
        seal::Ciphertext encrypted;
        if (zero_pool != nullptr) {
            encrypted = zero_pool->take(static_cast<double>(scale));
        } else {
            seal::Encryptor encryptor(context, public_key);
            encryptor.encrypt_zero(parms_id, encrypted);
            encrypted.scale() = static_cast<double>(scale);
        }
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i], p0_plain_ntt[base + i], modulus);
            }
        }
        column_comm_bytes[col] = static_cast<std::uint64_t>(
            encrypted.save_size(seal::compr_mode_type::none));
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                encrypted.data(0)[base + i] =
                    ckks_matrix::add_mod(encrypted.data(0)[base + i], p1_plain_ntt[base + i], modulus);
            }
        }
        columns[col] = std::move(encrypted);
    };

    if (column_threads > 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(column_threads)
#endif
        for (long long col = 0; col < static_cast<long long>(matrix_dim); ++col) {
            pack_column(static_cast<std::size_t>(col));
        }
    } else {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            pack_column(col);
        }
    }

    std::uint64_t mpc_to_sinc_comm_bytes = 0;
    for (std::uint64_t bytes : column_comm_bytes) {
        mpc_to_sinc_comm_bytes += bytes;
    }
    transfer_localhost_payload_bytes(mpc_to_sinc_comm_bytes, label,
                                     "P0->P1 complex SinC ciphertext batch");

    if (g_emit_bridge_debug_breakdown) {
        std::cout << label << " complex MPC->SinC comm: p0_sinc_ciphertexts="
                  << mpc_to_sinc_comm_bytes << " bytes.\n";
        std::cout << label << " secure complex MPC->CKKSSinC: P0 encrypted its SinC share; "
                  << "P1 added its plaintext SinC share.\n";
    }
    return columns;
}

std::vector<ComplexMatrix> decrypt_complex_sinc_matrix_columns(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    const SincPackingPrecompute* precompute = nullptr) {
    if (columns.empty() || columns.size() != matrix_dim) {
        throw std::invalid_argument("complex SinC ciphertext column shape mismatch");
    }
    const auto parms_id = columns.front().parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid parms_id for complex SinC decode");
    }
    for (const auto& ct : columns) {
        if (ct.parms_id() != parms_id) {
            throw std::invalid_argument("complex SinC ciphertext columns must have matching level");
        }
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    const std::size_t subring_degree = ring_degree / matrix_dim;
    const std::size_t slot_count = subring_degree / 2;
    if (batch_count > slot_count) {
        throw std::invalid_argument("requested complex SinC batch count exceeds local slot count");
    }
    SincPackingPrecompute local_precompute;
    const SincPackingPrecompute* sinc_precompute = precompute;
    if (sinc_precompute == nullptr) {
        local_precompute = make_sinc_packing_precompute(context, matrix_dim);
        sinc_precompute = &local_precompute;
    }
    if (sinc_precompute->matrix_dim != matrix_dim || sinc_precompute->ring_degree != ring_degree ||
        sinc_precompute->subring_degree != subring_degree || sinc_precompute->slot_count != slot_count) {
        throw std::invalid_argument("complex SinC decode precompute does not match ciphertext shape");
    }

    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    const std::uint64_t modulus = moduli.front();
    const double active_scale = columns.front().scale();
    seal::Decryptor decryptor(context, secret_key);
    std::vector<ComplexMatrix> decoded(
        batch_count,
        ComplexMatrix(matrix_dim, std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0})));

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        seal::Plaintext plain;
        decryptor.decrypt(columns[col], plain);
        std::vector<std::uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        ckks_matrix::transform_poly_from_ntt_inplace(context, plain.parms_id(), coeffs.data());
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(subring_degree, 0.0);
            for (std::size_t h = 0; h < subring_degree; ++h) {
                const std::size_t coeff_index =
                    sinc_precompute->coeff_index_map[row * subring_degree + h];
                local_coeffs[h] =
                    static_cast<double>(ckks_matrix::centered_from_mod(coeffs[coeff_index], modulus)) /
                    active_scale;
            }
            const auto slots = sinc_complex_slots_decode_with_plan(sinc_precompute->dft_plan, local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                decoded[batch][row][col] = slots[batch];
            }
        }
    }
    return decoded;
}

void run_projection(
    const ProjectionSpec& spec,
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& input_mlwe,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    bool branch_openmp,
    int branch_threads,
    const PtCtTimingStats& input_decomp_timing,
    ProjectionResult& result) {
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
        MlweMatrixCiphertext product_mlwe;
        if (spec.encoded_weight != nullptr) {
            product_mlwe = ckks_matrix::multiply_encoded_plain_mlwe_matrix_timed(
                context, input_mlwe, *spec.encoded_weight, shape,
                rows_per_ciphertext, branch_openmp, &result.timings);
        } else {
            product_mlwe = ckks_matrix::multiply_plain_mlwe_matrix_timed(
                context, input_mlwe, *spec.weight_transposed, shape,
                rows_per_ciphertext, branch_openmp, &result.timings);
        }

        result.output = ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, product_mlwe, switching_keys, rows_per_ciphertext,
            branch_openmp, &result.timings);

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

bool has_arg(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

int int_arg(int argc, char** argv, const std::string& flag, int default_value) {
    const std::string prefix = flag + "=";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == flag) {
            if (i + 1 >= argc) {
                throw std::invalid_argument(flag + " requires an integer value");
            }
            return std::stoi(argv[i + 1]);
        }
        if (arg.rfind(prefix, 0) == 0) {
            return std::stoi(arg.substr(prefix.size()));
        }
    }
    return default_value;
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0
              << " [--only-q] [--sequential-projections] [--branch-openmp]"
              << " [--branch-threads n] [--profile-offline-online]"
              << " [--no-localhost-bridge-transport]" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (has_arg(argc, argv, "--help")) {
            print_usage(argv[0]);
            return 0;
        }

        const bool q_only =
            has_arg(argc, argv, "--only-q") || TRANSFORMER_CKKS_Q_ONLY_DEFAULT != 0;
        const int branch_threads =
            int_arg(argc, argv, "--branch-threads", TRANSFORMER_CKKS_DEFAULT_BRANCH_THREADS);
        const bool sequential_projections = has_arg(argc, argv, "--sequential-projections");
        g_emit_bridge_debug_breakdown = has_arg(argc, argv, "--profile-offline-online");
        g_enable_localhost_bridge_transport =
            !has_arg(argc, argv, "--no-localhost-bridge-transport");
        if (branch_threads < 1) {
            throw std::invalid_argument("--branch-threads must be positive");
        }

        const bool branch_openmp =
            has_arg(argc, argv, "--branch-openmp") || branch_threads > 1;

#if defined(CKKS_MATRIX_USE_OPENBLAS)
        openblas_set_num_threads(1);
#endif

        const std::size_t projection_count = q_only ? 1 : 3;
        const std::vector<int> coeff_modulus_bits = {60, 40, 60};
        const std::size_t rows_per_ciphertext = kPolyModulusDegree / kSequenceLength;
        const long double input_scale = std::ldexp(1.0L, kInputScaleBits);
        const MatmulShape qkv_shape{kHiddenSize, kHiddenSize, kSequenceLength};

        ckks_matrix::validate_matmul_shape(qkv_shape, kPolyModulusDegree);

        std::cout << "===== Transformer-CKKS BERT-large "
                  << (q_only ? "Q attention projection" : "Q/K/V attention projection")
                  << " =====" << std::endl;
        std::cout << "Input is pre-transposed and encrypted as H^T: "
                  << kHiddenSize << "x" << kSequenceLength << std::endl;
        std::cout << "Projection computes W^T * H^T -> "
                  << kHiddenSize << "x" << kSequenceLength << std::endl;
        std::cout << "N=" << kPolyModulusDegree
                  << ", rows_per_ciphertext=" << rows_per_ciphertext
                  << ", input_scale=2^" << kInputScaleBits
                  << ", coeff_modulus_bits=";
        print_modulus_bits(coeff_modulus_bits);
        std::cout << ", mode=" << (q_only ? "Q-only" : "Q/K/V")
                  << ", projection_threads=" << (sequential_projections ? 1 : projection_count)
                  << ", branch_openmp=" << (branch_openmp ? "true" : "false")
                  << ", branch_threads=" << branch_threads
                  << ", sequential_projections=" << (sequential_projections ? "true" : "false")
                  << ", localhost_bridge_transport="
                  << (g_enable_localhost_bridge_transport ? "enabled" : "disabled")
                  << ", total_projection_worker_threads="
                  << ((sequential_projections ? 1 : projection_count) * static_cast<std::size_t>(branch_threads))
                  << std::endl;

#if defined(_OPENMP)
        std::cout << "OpenMP max threads=" << omp_get_max_threads() << std::endl;
#else
        std::cout << "OpenMP unavailable" << std::endl;
#endif
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        std::cout << "OpenBLAS threads per branch=" << openblas_get_num_threads() << std::endl;
#endif

        const auto preprocess_start = std::chrono::steady_clock::now();
        ckks_matrix::Options options;
        options.poly_modulus_degree = kPolyModulusDegree;
        options.scale_bits = kInputScaleBits;
        options.coeff_modulus_bits = coeff_modulus_bits;

        auto context = ckks_matrix::make_ckks_context(options);
        print_context_summary(context);

        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);

        std::cout << "Generating ModPack switching keys for "
                  << rows_per_ciphertext << " MLWE components..." << std::endl;
        auto switching_keys =
            ckks_matrix::create_mod_pack_switching_keys(context, secret_key, rows_per_ciphertext);

        std::cout << "Preprocessing synthetic BERT-large "
                  << (q_only ? "Q weight..." : "Q/K/V weights...") << std::endl;
        const HostMatrix wq = make_deterministic_matrix(
            kHiddenSize, kHiddenSize, 0x515155ULL, 0.03125);
        HostMatrix wk;
        HostMatrix wv;
        if (!q_only) {
            wk = make_deterministic_matrix(kHiddenSize, kHiddenSize, 0x4B4B55ULL, 0.03125);
            wv = make_deterministic_matrix(kHiddenSize, kHiddenSize, 0x565655ULL, 0.03125);
        }
        const HostMatrix wq_transposed = transpose_matrix(wq);
        HostMatrix wk_transposed;
        HostMatrix wv_transposed;
        if (!q_only) {
            wk_transposed = transpose_matrix(wk);
            wv_transposed = transpose_matrix(wv);
        }
        const auto first_level_moduli = ckks_matrix::coeff_moduli(context, context.first_parms_id());
        const long double ptct_plain_scale = static_cast<long double>(first_level_moduli.back());
        const std::vector<int64_t> wq_encoded = ckks_matrix::encode_plain_matrix_for_blas(wq_transposed, ptct_plain_scale);
        std::vector<int64_t> wk_encoded;
        std::vector<int64_t> wv_encoded;
        if (!q_only) {
            wk_encoded = ckks_matrix::encode_plain_matrix_for_blas(wk_transposed, ptct_plain_scale);
            wv_encoded = ckks_matrix::encode_plain_matrix_for_blas(wv_transposed, ptct_plain_scale);
        }
        const SincPackingPrecompute projection_sinc_precompute =
            make_sinc_packing_precompute(context, kSincBlockDim);
        const auto projection_block_indices = make_projection_sinc_block_indices();
        FreshZeroCiphertextPool sinc_zero_pool = make_fresh_zero_ciphertext_pool(
            context, public_key, projection_count * kSincBlockDim, static_cast<double>(input_scale));
        const long long preprocessing_micros = elapsed_micros(preprocess_start);
        std::cout << "Preprocessing time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(preprocessing_micros) << " ms"
                  << std::defaultfloat << std::endl;

        std::cout << "Generating synthetic BERT-large activation..." << std::endl;
        const HostMatrix input = make_deterministic_matrix(
            kSequenceLength, kHiddenSize, 0xBEEFUL, 0.125);
        const HostMatrix input_transposed = transpose_matrix(input);

        std::cout << "Computing plaintext references for "
                  << (q_only ? "Q^T" : "Q^T/K^T/V^T") << "..." << std::endl;
        const HostMatrix expected_q = multiply_left_plain(wq_transposed, input_transposed);
        HostMatrix expected_k;
        HostMatrix expected_v;
        if (!q_only) {
            expected_k = multiply_left_plain(wk_transposed, input_transposed);
            expected_v = multiply_left_plain(wv_transposed, input_transposed);
        }

        std::cout << "Encrypting pre-transposed input H^T with RLWE coefficient packing..." << std::endl;
        auto encrypted_input = ckks_matrix::encrypt_matrix_strips(
            context, public_key, input_transposed, rows_per_ciphertext, input_scale);
        ckks_matrix::print_ciphertext_chain(context, "Encrypted H^T strip[0]", encrypted_input.front());

        PtCtTimingStats input_decomp_timing;
        std::cout << "Converting shared input from RLWE to MLWE once..." << std::endl;
        MlweMatrixCiphertext input_mlwe =
            ckks_matrix::decompose_rlwe_to_mlwe_timed(
                context, encrypted_input, qkv_shape, rows_per_ciphertext,
                &input_decomp_timing);
        std::cout << "Shared RLWE->MLWE time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(input_decomp_timing.rlwe_to_mlwe_micros) << " ms"
                  << std::defaultfloat << std::endl;

        std::vector<ProjectionSpec> specs;
        specs.push_back({"Q", &wq_transposed, &expected_q, &wq_encoded});
        if (!q_only) {
            specs.push_back({"K", &wk_transposed, &expected_k, &wk_encoded});
            specs.push_back({"V", &wv_transposed, &expected_v, &wv_encoded});
        }

        std::vector<ProjectionResult> results(specs.size());
        std::vector<std::thread> workers;
        workers.reserve(specs.size());

        std::cout << "Launching " << (q_only ? "Q" : "Q/K/V")
                  << (sequential_projections ? " projection(s) sequentially..." : " projection thread(s)...")
                  << std::endl;
        const auto qkv_parallel_start = std::chrono::steady_clock::now();
        if (sequential_projections) {
            for (std::size_t i = 0; i < specs.size(); ++i) {
                run_projection(specs[i], context, secret_key, input_mlwe, switching_keys,
                               qkv_shape, rows_per_ciphertext, branch_openmp, branch_threads,
                               input_decomp_timing, results[i]);
            }
        } else {
            for (std::size_t i = 0; i < specs.size(); ++i) {
                workers.emplace_back(run_projection, std::cref(specs[i]),
                                     std::cref(context), std::cref(secret_key),
                                     std::cref(input_mlwe), std::cref(switching_keys),
                                     std::cref(qkv_shape), rows_per_ciphertext,
                                     branch_openmp, branch_threads, std::cref(input_decomp_timing),
                                     std::ref(results[i]));
            }
            for (auto& worker : workers) {
                worker.join();
            }
        }
        const long long qkv_parallel_micros = elapsed_micros(qkv_parallel_start);

        bool ok = true;
        std::cout << "===== " << (q_only ? "Q" : "Q/K/V") << " timing summary =====" << std::endl;
        std::cout << (q_only ? "Q wall time: " : "Q/K/V parallel wall time: ")
                  << std::fixed << std::setprecision(3)
                  << micros_to_ms(qkv_parallel_micros) << " ms"
                  << std::defaultfloat << std::endl;
        for (const auto& result : results) {
            if (!result.ok) {
                ok = false;
                std::cerr << result.name << " failed: " << result.error_message << std::endl;
                continue;
            }
            print_timing_line(result);
        }

        if (!ok) {
            return 1;
        }

        std::cout << "Converting final " << (q_only ? "Q" : "Q/K/V")
                  << " coefficient-packed RLWE outputs to SinC via secure CKKScoeff->MPC->CKKSSinC protocol..." << std::endl;
        const auto sinc_pack_start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < results.size(); ++i) {
            auto& result = results[i];
            const auto shares = secure_coeff_rlwe_to_mpc_matrix_shares(
                context, public_key, secret_key, result.output, qkv_shape.plaintext_rows,
                qkv_shape.ciphertext_cols, rows_per_ciphertext,
                0xC0EFFEE000ULL + static_cast<std::uint64_t>(i), result.name.c_str());
            const auto p0_sinc_blocks = make_projection_sinc_blocks(shares.p0, projection_block_indices);
            const auto p1_sinc_blocks = make_projection_sinc_blocks(shares.p1, projection_block_indices);
            result.sinc_output = encrypt_sinc_matrix_columns_from_mpc_shares(
                context, public_key, p0_sinc_blocks, p1_sinc_blocks,
                kSincBlockDim, input_scale, result.name.c_str(),
                &projection_sinc_precompute, &sinc_zero_pool);
            ckks_matrix::print_ciphertext_chain(
                context, result.name + std::string(" SinC column[0]"), result.sinc_output.front());
            const auto decoded_sinc = ckks_matrix::rlwe_decrypt_sinc_matrix_columns(
                context, secret_key, result.sinc_output, kSincBlockDim, p0_sinc_blocks.size());
            const auto expected_sinc_blocks = make_projection_sinc_blocks(
                *specs[i].expected, projection_block_indices);
            const ErrorStats sinc_error = compare_block_batches(decoded_sinc, expected_sinc_blocks);
            std::cout << result.name << " SinC output: blocks=" << p0_sinc_blocks.size()
                      << ", columns=" << result.sinc_output.size()
                      << ", max_abs_error=" << std::scientific << std::setprecision(6)
                      << sinc_error.max_abs_error << ", mse=" << sinc_error.mse
                      << std::defaultfloat << std::endl;
        }
        std::cout << "SinC output layout per projection: 16 heads * 2 token blocks = "
                  << kSincBlocksPerProjection << " real 64x64 blocks, encoded into 64 SinC columns." << std::endl;
        std::cout << "CKKS->MPC->SinC repack wall time: " << std::fixed << std::setprecision(3)
                  << micros_to_ms(elapsed_micros(sinc_pack_start)) << " ms"
                  << std::defaultfloat << std::endl;

        std::cout << (q_only ? "bert_q_attention" : "bert_qkv_attention") << " passed." << std::endl;
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
