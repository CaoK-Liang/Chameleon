// 该 demo 测试 MLWE 表示下的 C-MT 快速转置原型。
// 输入先用系数编码 RLWE 加密并拆成 MLWE 行表示，随后运行 MLWE C-MT，最终仍输出 MLWE 加密矩阵。
// 它按 Table 1 的 Fst11/Lt12 参数重复 10 次，输出延迟、精度 bit、MSE 和 Galois key 大小。

#include "algorithm2.hpp"
#include "matrix.hpp"
#include "mlwe_transpose.hpp"
#include "rlwe_transpose.hpp"
#include "seal_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <seal/seal.h>

using namespace ckks_matrix;

namespace {

struct ParameterSet {
  std::string name;
  std::size_t log_n;
  int log_q;
  int log_delta;
  int log_qp;
};

ParameterSet parameter_by_name(const std::string &name) {
  if (name == "fst11" || name == "Fst11" || name == "FST11") {
    return {"Fst11", 11, 26, 24, 52};
  }
  if (name == "lt12" || name == "Lt12" || name == "LT12") {
    return {"Lt12", 12, 28, 27, 64};
  }
  throw std::invalid_argument("unknown parameter set: " + name);
}

HostMatrix random_square_matrix(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  HostMatrix matrix(n, std::vector<double>(n));
  for (auto &row : matrix) {
    for (auto &value : row) {
      value = dist(rng);
    }
  }
  return matrix;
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

MlweMatrixCiphertext decompose_rows_to_mlwe(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &rows,
    std::size_t n) {
  if (rows.size() != n) {
    throw std::invalid_argument("expected N RLWE rows for MLWE C-MT input");
  }
  MlweMatrixCiphertext state;
  state.parms_id = rows.front().parms_id();
  state.scale = rows.front().scale();
  state.rows = n;
  state.cols = n;
  mod_decomp_to_matrices(context, rows, state.rows, state.cols, 1,
                         state.a_towers, state.b_towers);
  return state;
}

struct AccuracyResult {
  double max_abs_error = 0.0;
  double mse = 0.0;
  double accuracy_bits = 0.0;
  std::size_t large_error_count = 0;
  std::size_t worst_row = 0;
  std::size_t worst_col = 0;
  double worst_expected = 0.0;
  double worst_actual = 0.0;
};

AccuracyResult compare_transpose(const HostMatrix &expected_source,
                                 const HostMatrix &actual_transposed,
                                 double plaintext_period) {
  const std::size_t n = expected_source.size();
  AccuracyResult result;
  double max_error = 0.0;
  long double squared_sum = 0.0L;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double expected = expected_source[j][i];
      double diff = actual_transposed[i][j] - expected;
      if (plaintext_period > 0.0) {
        diff -= std::round(diff / plaintext_period) * plaintext_period;
      }
      const double error = std::abs(diff);
      if (error > 0.1) {
        ++result.large_error_count;
      }
      if (error > max_error) {
        max_error = error;
        result.worst_row = i;
        result.worst_col = j;
        result.worst_expected = expected;
        result.worst_actual = actual_transposed[i][j];
      }
      squared_sum += static_cast<long double>(error) * error;
    }
  }
  result.max_abs_error = max_error;
  result.mse = static_cast<double>(squared_sum / static_cast<long double>(n * n));
  result.accuracy_bits = max_error > 0.0 ? -std::log2(max_error) : INFINITY;
  return result;
}

void print_usage(const char *argv0) {
  std::cout << "Usage: " << argv0
            << " [--param fst11|lt12|all] [--repeat n] [--seed n]\n";
}

int run_case(const ParameterSet &param, std::size_t repeat, std::uint64_t seed) {
  const std::size_t n = std::size_t{1} << param.log_n;
  const int special_bits = param.log_qp - param.log_q;
  constexpr std::size_t rows_per_ciphertext = 1;

  Options options;
  options.poly_modulus_degree = n;
  options.coeff_modulus_bits = {param.log_q, special_bits};
  options.scale_bits = static_cast<std::uint32_t>(param.log_delta);
  const long double scale = std::ldexp(1.0L, param.log_delta);

  std::cout << "parameter=" << param.name << ", d=" << n
            << ", repeat=" << repeat << "\n";
  std::cout << "log2N=" << param.log_n << ", log2Q=" << param.log_q
            << ", logDelta=" << param.log_delta
            << ", log2QP=" << param.log_qp
            << ", rows_per_ciphertext=" << rows_per_ciphertext << "\n";

  auto context = make_ckks_context(options);
  seal::SecretKey secret_key = make_sparse_secret_key(context, 256, seed + 0xBAD5EED);
  seal::KeyGenerator keygen(context, secret_key);
  seal::PublicKey public_key;
  keygen.create_public_key(public_key);

  std::cout << "Generating " << (n - 1) << " Galois keys...\n";
  seal::GaloisKeys galois_keys;
  const auto galois_elts = rlwe_transpose_galois_elts(n);
  keygen.create_galois_keys(galois_elts, galois_keys);
  const auto key_bytes = galois_keys.save_size(seal::compr_mode_type::none);

  std::cout << "Generating random matrix and MLWE row state...\n";
  const auto matrix = random_square_matrix(n, seed);
  const auto encrypted_rows =
      encrypt_matrix_strips(context, public_key, matrix, rows_per_ciphertext, scale);
  const auto mlwe_input = decompose_rows_to_mlwe(context, encrypted_rows, n);

  MlweMatrixCiphertext transposed;
  MlweTransposeStats stats;
  double total_ms = 0.0;
  for (std::size_t r = 0; r < repeat; ++r) {
    transposed = mlwe_fast_transpose(context, galois_keys, mlwe_input,
                                     rows_per_ciphertext, &stats);
    const auto &rlwe = stats.rlwe;
    const double run_ms = stats.to_rlwe_millis + rlwe.pre_millis +
                          rlwe.tweak1_millis + rlwe.automorphism_millis +
                          rlwe.tweak2_millis + rlwe.finalize_millis +
                          stats.to_mlwe_millis;
    total_ms += run_ms;
    std::cout << "run=" << (r + 1)
              << ", latency_s=" << (run_ms / 1000.0)
              << ", to_rlwe_ms=" << stats.to_rlwe_millis
              << ", pre_ms=" << rlwe.pre_millis
              << ", tweak1_ms=" << rlwe.tweak1_millis
              << ", auto_ms=" << rlwe.automorphism_millis
              << ", tweak2_ms=" << rlwe.tweak2_millis
              << ", finalize_ms=" << rlwe.finalize_millis
              << ", to_mlwe_ms=" << stats.to_mlwe_millis << "\n";
  }

  std::cout << "Decrypting MLWE result...\n";
  const auto decoded =
      decrypt_matrix_mlwe(context, secret_key, transposed, rows_per_ciphertext);
  const auto first_data = context.first_context_data();
  if (!first_data) {
    throw std::invalid_argument("missing first context data");
  }
  const double plaintext_period =
      static_cast<double>(first_data->parms().coeff_modulus().front().value()) /
      static_cast<double>(scale);
  const auto accuracy = compare_transpose(matrix, decoded, plaintext_period);
  const double average_latency_s = (total_ms / static_cast<double>(repeat)) / 1000.0;
  const double key_mb = static_cast<double>(key_bytes) / (1024.0 * 1024.0);

  std::cout << std::setprecision(10);
  std::cout << "mlwe_table2_reproduction,"
            << "parameter=" << param.name << ","
            << "d=" << n << ","
            << "latency_s=" << average_latency_s << ","
            << "accuracy_bit=" << accuracy.accuracy_bits << ","
            << "key_size_mb=" << key_mb << ","
            << "max_abs_error=" << accuracy.max_abs_error << ","
            << "mse=" << accuracy.mse << ","
            << "plaintext_period=" << plaintext_period << ","
            << "large_error_count=" << accuracy.large_error_count << ","
            << "worst_row=" << accuracy.worst_row << ","
            << "worst_col=" << accuracy.worst_col << ","
            << "worst_expected=" << accuracy.worst_expected << ","
            << "worst_actual=" << accuracy.worst_actual << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::string param_name = "fst11";
  std::size_t repeat = 10;
  std::uint64_t seed = 0xC0FFEE;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--param" && i + 1 < argc) {
      param_name = argv[++i];
    } else if (arg == "--repeat" && i + 1 < argc) {
      repeat = static_cast<std::size_t>(std::stoull(argv[++i]));
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::stoull(argv[++i]);
    } else {
      print_usage(argv[0]);
      return 1;
    }
  }

  if (repeat == 0) {
    throw std::invalid_argument("--repeat must be positive");
  }

  if (param_name == "all") {
    run_case(parameter_by_name("fst11"), repeat, seed);
    run_case(parameter_by_name("lt12"), repeat, seed + 1);
    return 0;
  }
  return run_case(parameter_by_name(param_name), repeat, seed);
}
