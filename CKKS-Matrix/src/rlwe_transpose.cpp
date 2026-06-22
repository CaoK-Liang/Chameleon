#include "rlwe_transpose.hpp"

#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include "seal_low_level.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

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

bool is_power_of_two(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::size_t log2_power_of_two(std::size_t value) {
  std::size_t result = 0;
  while ((std::size_t{1} << result) < value) {
    ++result;
  }
  return result;
}

std::uint64_t inverse_mod(std::uint64_t value, std::uint64_t modulus) {
  std::int64_t t = 0;
  std::int64_t new_t = 1;
  std::int64_t r = static_cast<std::int64_t>(modulus);
  std::int64_t new_r = static_cast<std::int64_t>(value % modulus);

  while (new_r != 0) {
    const std::int64_t quotient = r / new_r;
    const std::int64_t next_t = t - quotient * new_t;
    t = new_t;
    new_t = next_t;
    const std::int64_t next_r = r - quotient * new_r;
    r = new_r;
    new_r = next_r;
  }

  if (r != 1) {
    throw std::invalid_argument("value is not invertible modulo modulus");
  }
  if (t < 0) {
    t += static_cast<std::int64_t>(modulus);
  }
  return static_cast<std::uint64_t>(t);
}

const seal::SEALContext::ContextData &context_data_for(
    const seal::SEALContext &context, const seal::Ciphertext &ct) {
  const auto data = context.get_context_data(ct.parms_id());
  if (!data) {
    throw std::invalid_argument("ciphertext parms_id is not valid for context");
  }
  return *data;
}

void ensure_coeff_form(const seal::SEALContext &context, seal::Ciphertext &ct) {
  if (!ct.is_ntt_form()) {
    return;
  }
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    transform_poly_from_ntt_inplace(context, ct.parms_id(), ct.data(poly));
  }
  ct.is_ntt_form() = false;
}

void ensure_ntt_form(const seal::SEALContext &context, seal::Ciphertext &ct) {
  if (ct.is_ntt_form()) {
    return;
  }
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    transform_poly_to_ntt_inplace(context, ct.parms_id(), ct.data(poly));
  }
  ct.is_ntt_form() = true;
}

void add_inplace_coeff(const seal::SEALContext &context, seal::Ciphertext &lhs,
                       const seal::Ciphertext &rhs) {
  if (lhs.parms_id() != rhs.parms_id() || lhs.size() != rhs.size() ||
      lhs.is_ntt_form() || rhs.is_ntt_form()) {
    throw std::invalid_argument("add_inplace_coeff expects matching coefficient-form ciphertexts");
  }
  const auto &data = context_data_for(context, lhs);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  for (std::size_t poly = 0; poly < lhs.size(); ++poly) {
    auto *dst_poly = lhs.data(poly);
    const auto *src_poly = rhs.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      auto *dst = dst_poly + mod * degree;
      const auto *src = src_poly + mod * degree;
      for (std::size_t i = 0; i < degree; ++i) {
        dst[i] = add_mod(dst[i], src[i], modulus);
      }
    }
  }
}

void sub_inplace_coeff(const seal::SEALContext &context, seal::Ciphertext &lhs,
                       const seal::Ciphertext &rhs) {
  if (lhs.parms_id() != rhs.parms_id() || lhs.size() != rhs.size() ||
      lhs.is_ntt_form() || rhs.is_ntt_form()) {
    throw std::invalid_argument("sub_inplace_coeff expects matching coefficient-form ciphertexts");
  }
  const auto &data = context_data_for(context, lhs);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  for (std::size_t poly = 0; poly < lhs.size(); ++poly) {
    auto *dst_poly = lhs.data(poly);
    const auto *src_poly = rhs.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      auto *dst = dst_poly + mod * degree;
      const auto *src = src_poly + mod * degree;
      for (std::size_t i = 0; i < degree; ++i) {
        dst[i] = sub_mod(dst[i], src[i], modulus);
      }
    }
  }
}

void negate_inplace_coeff(const seal::SEALContext &context, seal::Ciphertext &ct) {
  if (ct.is_ntt_form()) {
    throw std::invalid_argument("negate_inplace_coeff expects coefficient-form ciphertext");
  }
  const auto &data = context_data_for(context, ct);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    auto *dst_poly = ct.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      auto *dst = dst_poly + mod * degree;
      for (std::size_t i = 0; i < degree; ++i) {
        dst[i] = dst[i] == 0 ? 0 : modulus - dst[i];
      }
    }
  }
}

void multiply_scalar_inplace_coeff(const seal::SEALContext &context,
                                   seal::Ciphertext &ct,
                                   std::uint64_t scalar) {
  if (ct.is_ntt_form()) {
    throw std::invalid_argument("multiply_scalar_inplace_coeff expects coefficient-form ciphertext");
  }
  const auto &data = context_data_for(context, ct);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    auto *dst_poly = ct.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      const std::uint64_t factor = scalar % modulus;
      auto *dst = dst_poly + mod * degree;
      for (std::size_t i = 0; i < degree; ++i) {
        dst[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(dst[i]) * factor) % modulus);
      }
    }
  }
}

void multiply_inverse_inplace_coeff(const seal::SEALContext &context,
                                    seal::Ciphertext &ct,
                                    std::uint64_t denominator) {
  if (ct.is_ntt_form()) {
    throw std::invalid_argument("multiply_inverse_inplace_coeff expects coefficient-form ciphertext");
  }
  const auto &data = context_data_for(context, ct);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    auto *dst_poly = ct.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      const std::uint64_t factor = inverse_mod(denominator, modulus);
      auto *dst = dst_poly + mod * degree;
      for (std::size_t i = 0; i < degree; ++i) {
        dst[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(dst[i]) * factor) % modulus);
      }
    }
  }
}

void multiply_monomial_inplace_coeff(const seal::SEALContext &context,
                                     seal::Ciphertext &ct,
                                     std::size_t exponent) {
  if (ct.is_ntt_form()) {
    throw std::invalid_argument("multiply_monomial_inplace_coeff expects coefficient-form ciphertext");
  }
  const auto &data = context_data_for(context, ct);
  const std::size_t degree = data.parms().poly_modulus_degree();
  const auto &moduli = data.parms().coeff_modulus();
  const std::size_t exp_mod = exponent % (2 * degree);
  const bool exponent_negates = exp_mod >= degree;
  const std::size_t shift = exp_mod % degree;
  if (shift == 0 && !exponent_negates) {
    return;
  }

  std::vector<std::uint64_t> temp(degree);
  for (std::size_t poly = 0; poly < ct.size(); ++poly) {
    auto *poly_data = ct.data(poly);
    for (std::size_t mod = 0; mod < moduli.size(); ++mod) {
      const std::uint64_t modulus = moduli[mod].value();
      auto *coeffs = poly_data + mod * degree;
      std::fill(temp.begin(), temp.end(), 0);
      for (std::size_t i = 0; i < degree; ++i) {
        const std::size_t raw = i + shift;
        const std::size_t dst = raw >= degree ? raw - degree : raw;
        const bool negates = exponent_negates ^ (raw >= degree);
        const std::uint64_t value = coeffs[i];
        temp[dst] = negates && value != 0 ? modulus - value : value;
      }
      std::copy(temp.begin(), temp.end(), coeffs);
    }
  }
}

void validate_tweak_input(const seal::SEALContext &context,
                          const std::vector<seal::Ciphertext> &ciphertexts) {
  if (!is_power_of_two(ciphertexts.size())) {
    throw std::invalid_argument("Tweak expects a non-zero power-of-two number of ciphertexts");
  }
  const auto &first_data = context_data_for(context, ciphertexts.front());
  const std::size_t ring_degree = first_data.parms().poly_modulus_degree();
  if (ciphertexts.size() > ring_degree) {
    throw std::invalid_argument("Tweak input count cannot exceed the ring degree");
  }
  for (const auto &ct : ciphertexts) {
    if (ct.parms_id() != ciphertexts.front().parms_id() ||
        ct.size() != ciphertexts.front().size() || ct.is_ntt_form()) {
      throw std::invalid_argument("Tweak expects matching coefficient-form ciphertexts");
    }
  }
}

std::vector<seal::Ciphertext> rlwe_tweak_coeff(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &ciphertexts) {
  validate_tweak_input(context, ciphertexts);
  const std::size_t count = ciphertexts.size();
  if (count == 1) {
    return {ciphertexts.front()};
  }

  const auto &data = context_data_for(context, ciphertexts.front());
  const std::size_t ring_degree = data.parms().poly_modulus_degree();
  const std::size_t log_count = log2_power_of_two(count);

  std::vector<seal::Ciphertext> output(count);
  output[0] = ciphertexts[0];

  for (std::size_t ell = 0; ell < log_count; ++ell) {
    const std::size_t block = std::size_t{1} << ell;
    const std::size_t stride = count / (std::size_t{1} << (ell + 1));
    std::vector<seal::Ciphertext> odd_inputs(block);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(block)) if(block >= 8)
#endif
    for (long long jj = 0; jj < static_cast<long long>(block); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
      odd_inputs[j] = ciphertexts[(2 * j + 1) * stride];
    }

    auto aux = rlwe_tweak_coeff(context, odd_inputs);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(block)) if(block >= 8)
#endif
    for (long long jj = 0; jj < static_cast<long long>(block); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
      multiply_monomial_inplace_coeff(context, aux[j], (ring_degree / block) * j);
      output[j + block] = output[j];
      sub_inplace_coeff(context, output[j + block], aux[j]);
      add_inplace_coeff(context, output[j], aux[j]);
    }
  }

  return output;
}

} // namespace

std::vector<std::uint32_t> rlwe_transpose_galois_elts(std::size_t ring_degree) {
  if (!is_power_of_two(ring_degree)) {
    throw std::invalid_argument("ring degree must be a power of two");
  }
  std::vector<std::uint32_t> elts;
  elts.reserve(ring_degree - 1);
  for (std::size_t j = 1; j < ring_degree; ++j) {
    elts.push_back(static_cast<std::uint32_t>(2 * j + 1));
  }
  return elts;
}

std::vector<seal::Ciphertext> rlwe_tweak(
    const seal::SEALContext &context,
    const std::vector<seal::Ciphertext> &ciphertexts) {
  std::vector<seal::Ciphertext> coeffs = ciphertexts;
  for (auto &ct : coeffs) {
    ensure_coeff_form(context, ct);
  }
  auto tweaked = rlwe_tweak_coeff(context, coeffs);
  for (auto &ct : tweaked) {
    ensure_ntt_form(context, ct);
  }
  return tweaked;
}

std::vector<seal::Ciphertext> rlwe_fast_transpose(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const std::vector<seal::Ciphertext> &ciphertexts,
    RlweTransposeStats *stats) {
  if (ciphertexts.empty()) {
    return {};
  }
  const auto &data = context_data_for(context, ciphertexts.front());
  return rlwe_fast_transpose_dim(context, galois_keys, ciphertexts,
                                 data.parms().poly_modulus_degree(), stats);
}

std::vector<seal::Ciphertext> rlwe_fast_transpose_dim(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t logical_dim,
    RlweTransposeStats *stats) {
  if (ciphertexts.empty()) {
    return {};
  }
  const auto &data = context_data_for(context, ciphertexts.front());
  const std::size_t ring_degree = data.parms().poly_modulus_degree();
  if (!is_power_of_two(logical_dim) || logical_dim == 0 || logical_dim > ring_degree ||
      ring_degree % logical_dim != 0) {
    throw std::invalid_argument("logical transpose dimension must be a power-of-two divisor of the ring degree");
  }
  if (ciphertexts.size() != logical_dim) {
    throw std::invalid_argument("Algorithm 2 expects exactly logical_dim ciphertexts");
  }
  if (!is_power_of_two(ring_degree)) {
    throw std::invalid_argument("ring degree must be a power of two");
  }
  for (const auto &ct : ciphertexts) {
    if (ct.parms_id() != ciphertexts.front().parms_id() ||
        ct.size() != ciphertexts.front().size()) {
      throw std::invalid_argument("transpose expects matching ciphertexts");
    }
  }

  auto evaluator_handle = make_evaluator(context);
  seal::Evaluator& evaluator = evaluator_handle.get();
  RlweTransposeStats local_stats;
  const std::size_t spacing = ring_degree / logical_dim;

  auto start = Clock::now();
  std::vector<seal::Ciphertext> prepared = ciphertexts;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(logical_dim)) if(logical_dim >= 8)
#endif
  for (long long ii = 0; ii < static_cast<long long>(logical_dim); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    ensure_coeff_form(context, prepared[i]);
    multiply_monomial_inplace_coeff(context, prepared[i], i * spacing);
  }
  auto after_pre = Clock::now();

  auto aux = rlwe_tweak_coeff(context, prepared);
  auto after_tweak1 = Clock::now();

  const std::uint64_t twice_dim = static_cast<std::uint64_t>(2 * logical_dim);
  std::vector<seal::Ciphertext> aux_prime(logical_dim);
#if defined(_OPENMP)
#pragma omp parallel num_threads(cmt_thread_count(logical_dim)) if(logical_dim >= 8)
  {
    auto local_evaluator_handle = make_evaluator(context);
    seal::Evaluator& local_evaluator = local_evaluator_handle.get();
#pragma omp for schedule(static)
    for (long long jj = 0; jj < static_cast<long long>(logical_dim); ++jj) {
      const std::size_t j = static_cast<std::size_t>(jj);
#else
    for (std::size_t j = 0; j < logical_dim; ++j) {
      seal::Evaluator &local_evaluator = evaluator;
#endif
    const auto galois_elt = static_cast<std::uint32_t>(2 * j + 1);
    const std::uint64_t inv = inverse_mod(galois_elt, twice_dim);
    const std::size_t source_index = static_cast<std::size_t>((inv - 1) / 2);
    aux_prime[j] = aux[source_index];

    multiply_inverse_inplace_coeff(context, aux_prime[j],
                                   static_cast<std::uint64_t>(logical_dim));
    ensure_ntt_form(context, aux_prime[j]);
    if (galois_elt != 1) {
      local_evaluator.apply_galois_inplace(aux_prime[j], galois_elt, galois_keys);
    }
    ensure_coeff_form(context, aux_prime[j]);
  }
#if defined(_OPENMP)
  }
#endif
  auto after_auto = Clock::now();

  auto double_tweaked = rlwe_tweak_coeff(context, aux_prime);
  auto after_tweak2 = Clock::now();

  std::vector<seal::Ciphertext> output(logical_dim);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(cmt_thread_count(logical_dim)) if(logical_dim >= 8)
#endif
  for (long long jj = 1; jj <= static_cast<long long>(logical_dim); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    const std::size_t dst = j % logical_dim;
    const std::size_t src = (logical_dim - j) % logical_dim;
    output[dst] = double_tweaked[src];
    multiply_monomial_inplace_coeff(context, output[dst], (logical_dim - j) * spacing);
    if (j != logical_dim) {
      negate_inplace_coeff(context, output[dst]);
    }
    ensure_ntt_form(context, output[dst]);
  }
  auto after_finalize = Clock::now();

  local_stats.pre_millis = elapsed_millis(start, after_pre);
  local_stats.tweak1_millis = elapsed_millis(after_pre, after_tweak1);
  local_stats.automorphism_millis = elapsed_millis(after_tweak1, after_auto);
  local_stats.tweak2_millis = elapsed_millis(after_auto, after_tweak2);
  local_stats.finalize_millis = elapsed_millis(after_tweak2, after_finalize);
  if (stats) {
    *stats = local_stats;
  }

  return output;
}

} // namespace ckks_matrix
