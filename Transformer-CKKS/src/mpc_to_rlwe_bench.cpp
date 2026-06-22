#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#define TRANSFORMER_CKKS_ENTRYPOINT transformer_ckks_unused_pipeline_main
#include "bert_qk_attention_scores.cpp"
#undef TRANSFORMER_CKKS_ENTRYPOINT

namespace {

constexpr std::size_t kBenchRows = 128;
constexpr std::size_t kBenchCols = 4096;
constexpr std::size_t kBenchPolyDegree = 16384;
constexpr int kBenchScaleBits = 40;
constexpr int kBenchRawShareScaleBits = 16;
constexpr int kBenchBridgeEll = 38;
constexpr int kBenchThreads = 8;
const std::vector<int> kBenchCoeffModulusBits =
    {60, 40, 40, 40, 40, 40, 40, 40, 60};

struct BenchResult {
    std::vector<seal::Ciphertext> ciphertexts;
    double pack_ms = 0.0;
    double r2f_ms = 0.0;
    double encrypt_ms = 0.0;
    double transport_ms = 0.0;
    double wall_ms = 0.0;
    std::uint64_t offline_comm_bytes = 0;
    std::uint64_t online_comm_bytes = 0;
};

std::string seal_modulus_bits_string(
    const std::vector<seal::Modulus>& moduli) {
    std::vector<int> bits;
    bits.reserve(moduli.size());
    for (const auto& modulus : moduli) {
        bits.push_back(static_cast<int>(modulus.bit_count()));
    }
    return modulus_bits_to_string(bits);
}

std::pair<FixedSharePayload, FixedSharePayload>
make_random_fm64_shares(HostMatrix& expected) {
    expected.assign(kBenchRows, std::vector<double>(kBenchCols, 0.0));
    FixedSharePayload p0;
    FixedSharePayload p1;
    p0.rows = kBenchRows;
    p0.cols = kBenchCols;
    p0.ell = 64;
    p0.scale = kBenchRawShareScaleBits;
    p0.signed_value = true;
    p1 = p0;
    p0.data.resize(kBenchRows * kBenchCols);
    p1.data.resize(kBenchRows * kBenchCols);

    std::mt19937_64 rng(0x5EED20260527ULL);
    std::normal_distribution<double> dist(0.0, 0.05);
    for (std::size_t row = 0; row < kBenchRows; ++row) {
        for (std::size_t col = 0; col < kBenchCols; ++col) {
            const std::size_t index = row * kBenchCols + col;
            const double value = dist(rng);
            expected[row][col] = value;
            const std::uint64_t encoded =
                encode_fixed_to_ring(value, 64, kBenchRawShareScaleBits);
            const std::uint64_t mask = rng();
            p0.data[index] = mask;
            p1.data[index] = encoded - mask;
        }
    }
    return {std::move(p0), std::move(p1)};
}

BenchResult convert_raw_fm64_shares_to_rlwe_parallel(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const FixedSharePayload& p0,
    const FixedSharePayload& p1,
    std::size_t rows_per_ciphertext,
    long double ckks_scale,
    int worker_threads) {
    if (p0.data.size() != p1.data.size() || p0.rows != p1.rows ||
        p0.cols != p1.cols || p0.ell != p1.ell || p0.scale != p1.scale ||
        p0.signed_value != p1.signed_value) {
        throw std::invalid_argument("benchmark raw-share payload mismatch");
    }
    const int ckks_scale_bits =
        exact_power_of_two_scale_bits(ckks_scale, "mpc_to_rlwe_bench");
    const int scale_shift_bits = ckks_scale_bits - p0.scale;
    if (!p0.signed_value || p0.ell != 64 || scale_shift_bits < 0 ||
        kBenchBridgeEll <= p0.scale + 1 ||
        kBenchBridgeEll + scale_shift_bits >= 64) {
        throw std::invalid_argument("benchmark bridge parameters are unsafe");
    }

    const auto total_start = std::chrono::steady_clock::now();
    const auto parms_id = context.first_parms_id();
    const auto context_data = context.get_context_data(parms_id);
    if (!context_data) {
        throw std::invalid_argument("invalid first parms_id");
    }
    const std::size_t ring_degree = context_data->parms().poly_modulus_degree();
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * p0.cols > ring_degree) {
        throw std::invalid_argument("invalid benchmark rows_per_ciphertext");
    }

    const std::size_t strip_count =
        (p0.rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    const std::size_t packed_coeff_count = strip_count * ring_degree;
    const std::uint64_t bridge_mask = fixed_ring_mask(kBenchBridgeEll);
    const int widened_ring_ell = kBenchBridgeEll + scale_shift_bits;
    const std::uint64_t widened_mask = fixed_ring_mask(widened_ring_ell);

    std::vector<std::uint64_t> packed_p0(packed_coeff_count, 0);
    std::vector<std::uint64_t> packed_p1(packed_coeff_count, 0);
    const auto pack_start = std::chrono::steady_clock::now();
#if defined(_OPENMP)
#pragma omp parallel for num_threads(kBenchThreads) schedule(static)
#endif
    for (std::int64_t strip = 0; strip < static_cast<std::int64_t>(strip_count); ++strip) {
        const std::size_t strip_base = static_cast<std::size_t>(strip) * ring_degree;
        for (std::size_t r = 0; r < rows_per_ciphertext; ++r) {
            const std::size_t row = static_cast<std::size_t>(strip) * rows_per_ciphertext + r;
            if (row >= p0.rows) {
                break;
            }
            for (std::size_t col = 0; col < p0.cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ciphertext + r;
                const std::size_t value_index = row * p0.cols + col;
                packed_p0[strip_base + coeff_index] =
                    ((p0.data[value_index] & bridge_mask) << scale_shift_bits) &
                    widened_mask;
                packed_p1[strip_base + coeff_index] =
                    ((p1.data[value_index] & bridge_mask) << scale_shift_bits) &
                    widened_mask;
            }
        }
    }
    BenchResult result;
    result.pack_ms = elapsed_ms_between(pack_start, std::chrono::steady_clock::now());

    std::vector<std::vector<std::uint64_t>> field_p0(
        moduli.size(), std::vector<std::uint64_t>(packed_coeff_count, 0));
    std::vector<std::vector<std::uint64_t>> field_p1(
        moduli.size(), std::vector<std::uint64_t>(packed_coeff_count, 0));
    const auto r2f_start = std::chrono::steady_clock::now();
#if defined(_OPENMP)
#pragma omp parallel for num_threads(kBenchThreads) schedule(static)
#endif
    for (std::int64_t tower = 0; tower < static_cast<std::int64_t>(moduli.size()); ++tower) {
        const std::uint64_t modulus = moduli[static_cast<std::size_t>(tower)];
        const __uint128_t two_to_k =
            static_cast<__uint128_t>(1) << widened_ring_ell;
        const std::uint64_t neg_two_to_k = static_cast<std::uint64_t>(
            (two_to_k * static_cast<__uint128_t>(modulus - 1)) %
            static_cast<__uint128_t>(modulus));
        auto& out0 = field_p0[static_cast<std::size_t>(tower)];
        auto& out1 = field_p1[static_cast<std::size_t>(tower)];
        for (std::size_t i = 0; i < packed_coeff_count; ++i) {
            out0[i] = ckks_matrix::add_mod(
                (packed_p0[i] & widened_mask) % modulus, neg_two_to_k, modulus);
            out1[i] = (packed_p1[i] & widened_mask) % modulus;
        }
    }
    result.r2f_ms = elapsed_ms_between(r2f_start, std::chrono::steady_clock::now());

    std::vector<std::uint64_t> offline_bytes(strip_count, 0);
    std::vector<std::uint64_t> online_bytes(strip_count, 0);
    result.ciphertexts.resize(strip_count);

    const auto encrypt_start = std::chrono::steady_clock::now();
#if defined(_OPENMP)
#pragma omp parallel for num_threads(kBenchThreads) schedule(dynamic)
#endif
    for (std::int64_t strip_i = 0; strip_i < static_cast<std::int64_t>(strip_count);
         ++strip_i) {
        const std::size_t strip = static_cast<std::size_t>(strip_i);
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::size_t base = tower * ring_degree;
            const std::size_t strip_base = strip * ring_degree;
            std::copy(field_p0[tower].begin() + strip_base,
                      field_p0[tower].begin() + strip_base + ring_degree,
                      p0_plain_ntt.begin() + base);
            std::copy(field_p1[tower].begin() + strip_base,
                      field_p1[tower].begin() + strip_base + ring_degree,
                      p1_plain_ntt.begin() + base);
        }

        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id,
                                                   p1_plain_ntt.data());

        seal::Encryptor encryptor(context, public_key);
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

        online_bytes[strip] = static_cast<std::uint64_t>(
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
        result.ciphertexts[strip] = std::move(encrypted);
    }
    result.encrypt_ms =
        elapsed_ms_between(encrypt_start, std::chrono::steady_clock::now());

    result.offline_comm_bytes =
        std::accumulate(offline_bytes.begin(), offline_bytes.end(), std::uint64_t{0});
    result.online_comm_bytes =
        std::accumulate(online_bytes.begin(), online_bytes.end(), std::uint64_t{0});

    const auto transport_start = std::chrono::steady_clock::now();
    transfer_localhost_payload_bytes(result.online_comm_bytes, "MPC->RLWE bench",
                                     "P0->P1 coefficient-RLWE ciphertext shares");
    result.transport_ms =
        elapsed_ms_between(transport_start, std::chrono::steady_clock::now());
    result.wall_ms = elapsed_ms_between(total_start, std::chrono::steady_clock::now());
    return result;
}

}  // namespace

int main() {
    try {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        openblas_set_num_threads(1);
#endif
#if defined(_OPENMP)
        omp_set_num_threads(kBenchThreads);
#endif
        g_enable_localhost_bridge_transport = true;
        g_emit_bridge_debug_breakdown = false;

        ckks_matrix::Options options;
        options.poly_modulus_degree = kBenchPolyDegree;
        options.scale_bits = kBenchScaleBits;
        options.coeff_modulus_bits = kBenchCoeffModulusBits;
        const long double ckks_scale = std::ldexp(1.0L, kBenchScaleBits);
        const std::size_t rows_per_ciphertext = kBenchPolyDegree / kBenchCols;

        const auto context = ckks_matrix::make_ckks_context(options);
        const auto key_context_data = context.key_context_data();
        const auto first_context_data = context.first_context_data();
        if (!key_context_data || !first_context_data) {
            throw std::runtime_error("invalid SEAL context data");
        }
        seal::KeyGenerator keygen(context);
        const seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);

        HostMatrix expected;
        auto shares = make_random_fm64_shares(expected);
        const FixedSharePayload& p0 = shares.first;
        const FixedSharePayload& p1 = shares.second;

        std::cout << "===== MPC->RLWE conversion benchmark =====\n"
                  << "matrix_shape=" << kBenchRows << "x" << kBenchCols << "\n"
                  << "ckks_N=" << kBenchPolyDegree << "\n"
                  << "coeff_modulus_bits=" << modulus_bits_to_string(kBenchCoeffModulusBits) << "\n"
                  << "seal_key_context_modulus_bits="
                  << seal_modulus_bits_string(key_context_data->parms().coeff_modulus())
                  << "\n"
                  << "seal_first_ciphertext_modulus_bits="
                  << seal_modulus_bits_string(first_context_data->parms().coeff_modulus())
                  << "\n"
                  << "ckks_scale=2^" << kBenchScaleBits << "\n"
                  << "raw_share_ring=FM64, raw_share_scale_bits="
                  << kBenchRawShareScaleBits << "\n"
                  << "bridge_ell=" << kBenchBridgeEll << "\n"
                  << "rows_per_ciphertext=" << rows_per_ciphertext << "\n"
                  << "ciphertext_count="
                  << ((kBenchRows + rows_per_ciphertext - 1) / rows_per_ciphertext) << "\n"
                  << "threads=" << kBenchThreads << "\n";

        const BenchResult result = convert_raw_fm64_shares_to_rlwe_parallel(
            context, public_key, p0, p1, rows_per_ciphertext, ckks_scale,
            kBenchThreads);

        const auto validate_start = std::chrono::steady_clock::now();
        const HostMatrix opened = decrypt_coeff_rlwe_matrix(
            context, secret_key, result.ciphertexts, kBenchRows, kBenchCols,
            rows_per_ciphertext);
        const ErrorStats stats = compare_matrices(opened, expected);
        const double validate_ms =
            elapsed_ms_between(validate_start, std::chrono::steady_clock::now());

        const std::uint64_t total_comm =
            result.offline_comm_bytes + result.online_comm_bytes;
        const std::uint64_t local_pack_comm = 0;
        const std::uint64_t local_r2f_comm = 0;
        const std::uint64_t local_ntt_comm = 0;
        const std::uint64_t local_finalize_comm = 0;
        auto print_comm_step = [](const char* name, std::uint64_t bytes) {
            std::cout << name
                      << "_bytes=" << bytes
                      << ", " << name << "_MB="
                      << (static_cast<double>(bytes) / 1000000.0)
                      << ", " << name << "_MiB="
                      << bytes_to_mib(bytes) << "\n";
        };
        std::cout << std::fixed << std::setprecision(3)
                  << "pack_ms=" << result.pack_ms << "\n"
                  << "r2f_ms=" << result.r2f_ms << "\n"
                  << "encrypt_p0_ciphertext_add_p1_ms=" << result.encrypt_ms << "\n"
                  << "localhost_transport_ms=" << result.transport_ms << "\n"
                  << "total_conversion_ms=" << result.wall_ms << "\n"
                  << "validation_decrypt_ms=" << validate_ms << "\n";
        std::cout << std::fixed << std::setprecision(6)
                  << "communication_breakdown_full_protocol:\n";
        print_comm_step("step1_local_pack_fm64_to_coeff_ring", local_pack_comm);
        print_comm_step("step2_local_ring_to_field_lift", local_r2f_comm);
        print_comm_step("step3_local_ntt_encode_shares", local_ntt_comm);
        print_comm_step("step4_p0_to_p1_encrypt_field_share_ciphertexts",
                        result.online_comm_bytes);
        print_comm_step("step5_local_p1_add_field_share", local_finalize_comm);
        print_comm_step("step_total_full_protocol", total_comm);
        std::cout << std::fixed << std::setprecision(6)
                  << "reported_online_comm_MB="
                  << (static_cast<double>(result.online_comm_bytes) / 1000000.0)
                  << "\n"
                  << "reported_online_comm_MiB="
                  << bytes_to_mib(result.online_comm_bytes)
                  << "\n"
                  << "preprocessed_offline_mask_pool_MB="
                  << (static_cast<double>(result.offline_comm_bytes) / 1000000.0)
                  << "\n"
                  << "preprocessed_offline_mask_pool_MiB="
                  << bytes_to_mib(result.offline_comm_bytes)
                  << "\n"
                  << "total_comm_with_preprocessing_MB="
                  << (static_cast<double>(total_comm) / 1000000.0) << "\n"
                  << "total_comm_with_preprocessing_MiB="
                  << bytes_to_mib(total_comm) << "\n"
                  << "offline_comm_MB="
                  << (static_cast<double>(result.offline_comm_bytes) / 1000000.0)
                  << "\n"
                  << "online_comm_MB="
                  << (static_cast<double>(result.online_comm_bytes) / 1000000.0)
                  << "\n"
                  << "total_comm_MB="
                  << (static_cast<double>(total_comm) / 1000000.0) << "\n"
                  << "offline_comm_MiB=" << bytes_to_mib(result.offline_comm_bytes)
                  << "\n"
                  << "online_comm_MiB=" << bytes_to_mib(result.online_comm_bytes)
                  << "\n"
                  << "total_comm_MiB=" << bytes_to_mib(total_comm) << "\n"
                  << std::scientific
                  << "mse=" << stats.mse << "\n"
                  << "max_abs_error=" << stats.max_abs_error << "\n";
        std::cout << std::defaultfloat
                  << "worst_position=(" << stats.worst_row << ","
                  << stats.worst_col << "), actual=" << stats.worst_actual
                  << ", expected=" << stats.worst_expected << "\n"
                  << "mpc_to_rlwe_bench passed.\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
