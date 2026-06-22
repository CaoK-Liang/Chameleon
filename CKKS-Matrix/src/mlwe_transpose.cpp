#include "mlwe_transpose.hpp"

#include "seal_helpers.hpp"
#include "seal_low_level.hpp"
#include "modular_arith.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ckks_matrix {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int kCmtThreadCount = 8;

int cmt_thread_count(std::size_t work_items) {
  if (work_items <= 1) {
    return 1;
  }
#if defined(_OPENMP)
  return std::min(kCmtThreadCount, static_cast<int>(work_items));
#else
  return 1;
#endif
}

double elapsed_millis(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

const seal::SEALContext::ContextData &context_data_for(
    const seal::SEALContext &context, seal::parms_id_type parms_id) {
  const auto data = context.get_context_data(parms_id);
  if (!data) {
    throw std::invalid_argument("invalid MLWE parms_id");
  }
  return *data;
}

void validate_mlwe_cmt_shape(const seal::SEALContext &context,
                             const MlweMatrixCiphertext &state,
                             std::size_t rows_per_ciphertext) {
  if (rows_per_ciphertext != 1) {
    throw std::invalid_argument(
        "current MLWE C-MT prototype supports rows_per_ciphertext=1; "
        "multi-component MLWE automorphism keys are not implemented yet");
  }
  if (state.b_towers.empty()) {
    throw std::invalid_argument("MLWE ciphertext has no B towers");
  }
  const auto &data = context_data_for(context, state.parms_id);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto moduli = coeff_moduli(context, state.parms_id);
  if (state.rows != degree || state.cols != degree) {
    throw std::invalid_argument("MLWE C-MT Table-2 mode expects an N x N MLWE matrix");
  }
  if (state.b_towers.size() != moduli.size()) {
    throw std::invalid_argument("MLWE B tower count does not match modulus count");
  }
  const bool has_a = !state.a_towers.empty() && !state.a_towers.front().empty();
  if (has_a && state.a_towers.size() != moduli.size()) {
    throw std::invalid_argument("MLWE A tower count does not match modulus count");
  }
  for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
    if (state.b_towers[tower].size() != state.rows * state.cols) {
      throw std::invalid_argument("unexpected MLWE B tower size");
    }
    if (has_a && state.a_towers[tower].size() != state.rows * degree) {
      throw std::invalid_argument("unexpected MLWE A tower size");
    }
  }
}

void validate_square_mlwe_cmt_shape(const seal::SEALContext &context,
                                    const MlweMatrixCiphertext &state,
                                    std::size_t rows_per_ciphertext) {
  if (state.rows == 0 || state.rows != state.cols) {
    throw std::invalid_argument("square MLWE C-MT expects a non-empty square logical matrix");
  }
  if (state.b_towers.empty()) {
    throw std::invalid_argument("MLWE ciphertext has no B towers");
  }
  const auto &data = context_data_for(context, state.parms_id);
  const std::size_t degree = data.parms().poly_modulus_degree();
  if (rows_per_ciphertext == 0 || rows_per_ciphertext * state.cols != degree) {
    throw std::invalid_argument("rows_per_ciphertext * logical_dim must equal the ring degree");
  }
  const auto moduli = coeff_moduli(context, state.parms_id);
  if (state.b_towers.size() != moduli.size()) {
    throw std::invalid_argument("MLWE B tower count does not match modulus count");
  }
  const bool has_a = !state.a_towers.empty() && !state.a_towers.front().empty();
  if (!has_a || state.a_towers.size() != moduli.size()) {
    throw std::invalid_argument("square MLWE C-MT expects non-trivial A towers");
  }
  for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
    if (state.b_towers[tower].size() != state.rows * state.cols) {
      throw std::invalid_argument("unexpected MLWE B tower size");
    }
    if (state.a_towers[tower].size() != state.rows * degree) {
      throw std::invalid_argument("unexpected MLWE A tower size");
    }
  }
}

std::vector<seal::Ciphertext> mlwe_rows_to_rlwe(
    const seal::SEALContext &context,
    const MlweMatrixCiphertext &state) {
  const auto &data = context_data_for(context, state.parms_id);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto moduli = coeff_moduli(context, state.parms_id);
  const bool has_a = !state.a_towers.empty() && !state.a_towers.front().empty();

  std::vector<seal::Ciphertext> ciphertexts(state.rows);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(state.rows)) if(state.rows >= 8)
#endif
  for (long long rr = 0; rr < static_cast<long long>(state.rows); ++rr) {
    const std::size_t row = static_cast<std::size_t>(rr);
    std::vector<std::vector<std::uint64_t>> c0(
        moduli.size(), std::vector<std::uint64_t>(degree, 0));
    std::vector<std::vector<std::uint64_t>> c1(
        moduli.size(), std::vector<std::uint64_t>(degree, 0));

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
      const auto &b_tower = state.b_towers[tower];
      for (std::size_t h = 0; h < degree; ++h) {
        c0[tower][h] = b_tower[row * state.cols + h];
      }

      if (has_a) {
        const auto &a_tower = state.a_towers[tower];
        for (std::size_t h = 0; h < degree; ++h) {
          c1[tower][h] = a_tower[row * degree + h];
        }
      }
    }

    ciphertexts[row] =
        make_ciphertext_from_coeff_polys(context, state.parms_id, c0, c1, state.scale);
  }
  return ciphertexts;
}

std::vector<seal::Ciphertext> square_mlwe_rows_to_sparse_rlwe(
    const seal::SEALContext &context,
    const MlweMatrixCiphertext &state,
    std::size_t rows_per_ciphertext) {
  const auto &data = context_data_for(context, state.parms_id);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const std::size_t dim = state.cols;
  const auto moduli = coeff_moduli(context, state.parms_id);

  std::vector<seal::Ciphertext> ciphertexts(dim);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(dim)) if(dim >= 8)
#endif
  for (long long rr = 0; rr < static_cast<long long>(dim); ++rr) {
    const std::size_t row = static_cast<std::size_t>(rr);
    std::vector<std::vector<std::uint64_t>> c0(
        moduli.size(), std::vector<std::uint64_t>(degree, 0));
    std::vector<std::vector<std::uint64_t>> c1(
        moduli.size(), std::vector<std::uint64_t>(degree, 0));

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
      const auto modulus = moduli[tower];
      const auto &b_tower = state.b_towers[tower];
      const auto &a_tower = state.a_towers[tower];
      const std::size_t b_base = row * dim;
      const std::size_t a_base = row * degree;

      for (std::size_t h = 0; h < dim; ++h) {
        c0[tower][h * rows_per_ciphertext] = b_tower[b_base + h];
        c1[tower][h * rows_per_ciphertext] = a_tower[a_base + h];
      }
      for (std::size_t component = 1; component < rows_per_ciphertext; ++component) {
        const std::size_t wrap_index = degree - component;
        c1[tower][wrap_index] =
            negate_mod(a_tower[a_base + component * dim], modulus);
        for (std::size_t h = 1; h < dim; ++h) {
          c1[tower][h * rows_per_ciphertext - component] =
              a_tower[a_base + component * dim + h];
        }
      }
    }

    ciphertexts[row] =
        make_ciphertext_from_coeff_polys(context, state.parms_id, c0, c1, state.scale);
  }
  return ciphertexts;
}

MlweMatrixCiphertext sparse_rlwe_rows_to_square_mlwe(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t rows_per_ciphertext) {
  if (ciphertexts.empty()) {
    throw std::invalid_argument("cannot convert empty sparse RLWE row set to square MLWE");
  }
  const auto &data = context_data_for(context, ciphertexts.front().parms_id());
  const std::size_t degree = data.parms().poly_modulus_degree();
  const std::size_t dim = ciphertexts.size();
  if (rows_per_ciphertext == 0 || rows_per_ciphertext * dim != degree) {
    throw std::invalid_argument("rows_per_ciphertext * logical_dim must equal the ring degree");
  }

  MlweMatrixCiphertext result;
  result.parms_id = ciphertexts.front().parms_id();
  result.scale = ciphertexts.front().scale();
  result.rows = dim;
  result.cols = dim;
  const auto moduli = coeff_moduli(context, result.parms_id);
  result.a_towers.assign(moduli.size(), std::vector<std::uint64_t>(dim * degree, 0));
  result.b_towers.assign(moduli.size(), std::vector<std::uint64_t>(dim * dim, 0));

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(dim)) if(dim >= 8)
#endif
  for (long long rr = 0; rr < static_cast<long long>(dim); ++rr) {
    const std::size_t row = static_cast<std::size_t>(rr);
    if (ciphertexts[row].parms_id() != result.parms_id || ciphertexts[row].size() < 2) {
      throw std::invalid_argument("sparse RLWE rows must have matching parms_id and two components");
    }

    seal::Ciphertext coeff = ciphertexts[row];
    if (coeff.is_ntt_form()) {
      transform_poly_from_ntt_inplace(context, result.parms_id, coeff.data(0));
      transform_poly_from_ntt_inplace(context, result.parms_id, coeff.data(1));
      coeff.is_ntt_form() = false;
    }

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
      const auto modulus = moduli[tower];
      const std::size_t tower_base = tower * degree;
      const auto *c0 = coeff.data(0) + tower_base;
      const auto *c1 = coeff.data(1) + tower_base;
      auto &b_tower = result.b_towers[tower];
      auto &a_tower = result.a_towers[tower];
      const std::size_t b_base = row * dim;
      const std::size_t a_base = row * degree;

      for (std::size_t h = 0; h < dim; ++h) {
        b_tower[b_base + h] = c0[h * rows_per_ciphertext];
        a_tower[a_base + h] = c1[h * rows_per_ciphertext];
      }
      for (std::size_t component = 1; component < rows_per_ciphertext; ++component) {
        a_tower[a_base + component * dim] =
            negate_mod(c1[degree - component], modulus);
        for (std::size_t h = 1; h < dim; ++h) {
          a_tower[a_base + component * dim + h] =
              c1[h * rows_per_ciphertext - component];
        }
      }
    }
  }
  return result;
}

MlweMatrixCiphertext rlwe_rows_to_mlwe(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &ciphertexts) {
  if (ciphertexts.empty()) {
    throw std::invalid_argument("cannot convert empty RLWE row set to MLWE");
  }
  const auto &data = context_data_for(context, ciphertexts.front().parms_id());
  const std::size_t degree = data.parms().poly_modulus_degree();
  if (ciphertexts.size() != degree) {
    throw std::invalid_argument("RLWE row set must contain exactly N ciphertexts");
  }

  MlweMatrixCiphertext result;
  result.parms_id = ciphertexts.front().parms_id();
  result.scale = ciphertexts.front().scale();
  result.rows = degree;
  result.cols = degree;
  const auto moduli = coeff_moduli(context, result.parms_id);
  result.a_towers.assign(moduli.size(), std::vector<std::uint64_t>(degree * degree, 0));
  result.b_towers.assign(moduli.size(), std::vector<std::uint64_t>(degree * degree, 0));

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(degree)) if(degree >= 8)
#endif
  for (long long rr = 0; rr < static_cast<long long>(degree); ++rr) {
    const std::size_t row = static_cast<std::size_t>(rr);
    if (ciphertexts[row].parms_id() != result.parms_id || ciphertexts[row].size() < 2) {
      throw std::invalid_argument("RLWE rows must have matching parms_id and two components");
    }

    seal::Ciphertext coeff = ciphertexts[row];
    if (coeff.is_ntt_form()) {
      transform_poly_from_ntt_inplace(context, result.parms_id, coeff.data(0));
      transform_poly_from_ntt_inplace(context, result.parms_id, coeff.data(1));
      coeff.is_ntt_form() = false;
    }

    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
      const std::size_t tower_base = tower * degree;
      const auto *c0 = coeff.data(0) + tower_base;
      const auto *c1 = coeff.data(1) + tower_base;
      std::copy(c0, c0 + degree, result.b_towers[tower].begin() +
                                     static_cast<std::ptrdiff_t>(row * degree));
      std::copy(c1, c1 + degree, result.a_towers[tower].begin() +
                                     static_cast<std::ptrdiff_t>(row * degree));
    }
  }
  return result;
}

} // namespace

MlweMatrixCiphertext mlwe_fast_transpose(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const MlweMatrixCiphertext &state,
    std::size_t rows_per_ciphertext,
    MlweTransposeStats *stats) {
  validate_mlwe_cmt_shape(context, state, rows_per_ciphertext);
  MlweTransposeStats local_stats;

  const auto to_rlwe_start = Clock::now();
  auto rlwe_rows = mlwe_rows_to_rlwe(context, state);
  const auto to_rlwe_end = Clock::now();

  RlweTransposeStats rlwe_stats;
  auto transposed_rows = rlwe_fast_transpose(context, galois_keys, rlwe_rows, &rlwe_stats);

  const auto to_mlwe_start = Clock::now();
  MlweMatrixCiphertext result = rlwe_rows_to_mlwe(context, transposed_rows);
  const auto to_mlwe_end = Clock::now();

  local_stats.to_rlwe_millis = elapsed_millis(to_rlwe_start, to_rlwe_end);
  local_stats.rlwe = rlwe_stats;
  local_stats.to_mlwe_millis = elapsed_millis(to_mlwe_start, to_mlwe_end);
  if (stats) {
    *stats = local_stats;
  }
  return result;
}

MlweMatrixCiphertext mlwe_fast_transpose_square(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const MlweMatrixCiphertext &state,
    std::size_t rows_per_ciphertext,
    MlweTransposeStats *stats) {
  validate_square_mlwe_cmt_shape(context, state, rows_per_ciphertext);
  MlweTransposeStats local_stats;

  const auto to_rlwe_start = Clock::now();
  auto rlwe_rows = square_mlwe_rows_to_sparse_rlwe(context, state, rows_per_ciphertext);
  const auto to_rlwe_end = Clock::now();

  RlweTransposeStats rlwe_stats;
  auto transposed_rows =
      rlwe_fast_transpose_dim(context, galois_keys, rlwe_rows, state.cols, &rlwe_stats);

  const auto to_mlwe_start = Clock::now();
  MlweMatrixCiphertext result =
      sparse_rlwe_rows_to_square_mlwe(context, transposed_rows, rows_per_ciphertext);
  const auto to_mlwe_end = Clock::now();

  local_stats.to_rlwe_millis = elapsed_millis(to_rlwe_start, to_rlwe_end);
  local_stats.rlwe = rlwe_stats;
  local_stats.to_mlwe_millis = elapsed_millis(to_mlwe_start, to_mlwe_end);
  if (stats) {
    *stats = local_stats;
  }
  return result;
}

} // namespace ckks_matrix
