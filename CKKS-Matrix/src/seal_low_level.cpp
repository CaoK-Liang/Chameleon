#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define private public
#include <seal/evaluator.h>
#include <seal/keygenerator.h>
#undef private

#include "seal_low_level.hpp"

#include "seal_compat.hpp"

#include <seal/util/iterator.h>
#include <seal/util/ntt.h>
#include <seal/util/polycore.h>

namespace ckks_matrix {
namespace {

const seal::SEALContext::ContextData& require_context_data(const seal::SEALContext& context,
                                                         seal::parms_id_type parms_id) {
    auto data = context.get_context_data(parms_id);
    if (!data)
        throw std::invalid_argument("parms_id is not valid for this SEALContext");
    return *data;
}

}  // namespace

std::vector<uint64_t> coeff_moduli(const seal::SEALContext& context, seal::parms_id_type parms_id) {
    const auto& context_data = require_context_data(context, parms_id);
    std::vector<uint64_t> moduli;
    for (const auto& modulus : context_data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    return moduli;
}

void transform_poly_to_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
    seal::util::ntt_negacyclic_harvey(seal::util::RNSIter(poly, n), k, context_data.small_ntt_tables());
}

void transform_poly_from_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
    seal::util::inverse_ntt_negacyclic_harvey(seal::util::RNSIter(poly, n), k, context_data.small_ntt_tables());
}

std::vector<uint64_t> rescale_ntt_poly_to_next(
    const seal::SEALContext& context, seal::parms_id_type parms_id, const std::vector<uint64_t>& poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const auto next_context_data = context_data.next_context_data();
    if (!next_context_data)
        throw std::invalid_argument("end of modulus switching chain reached");

    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
    const size_t next_k = next_context_data->parms().coeff_modulus().size();
    if (poly.size() != n * k)
        throw std::invalid_argument("unexpected NTT poly size for rescale");

    std::vector<uint64_t> scratch(poly);
    context_data.rns_tool()->divide_and_round_q_last_ntt_inplace(
        seal::util::RNSIter(scratch.data(), n), context_data.small_ntt_tables(), seal::MemoryManager::GetPool());
    return std::vector<uint64_t>(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n * next_k));
}

std::vector<ModPackSwitchingKey> create_mod_pack_switching_keys(
    const seal::SEALContext& context, const seal::SecretKey& secret_key, size_t rows_per_ciphertext) {
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");

    const auto& key_context_data = *context.key_context_data();
    const size_t n = key_context_data.parms().poly_modulus_degree();
    const size_t k = key_context_data.parms().coeff_modulus().size();
    if (n % rows_per_ciphertext != 0)
        throw std::invalid_argument("rows_per_ciphertext must divide the ring dimension");

    std::vector<uint64_t> secret_coeff(secret_key.data().data(), secret_key.data().data() + n * k);
    seal::util::inverse_ntt_negacyclic_harvey(
        seal::util::RNSIter(secret_coeff.data(), n), k, key_context_data.small_ntt_tables());

    seal::KeyGenerator keygen(context, secret_key);
    std::vector<ModPackSwitchingKey> keys;
    keys.reserve(rows_per_ciphertext);

    const size_t small_dim = n / rows_per_ciphertext;
    for (size_t component = 0; component < rows_per_ciphertext; ++component) {
        std::vector<uint64_t> component_key(n * k, 0);
        for (size_t tower = 0; tower < k; ++tower) {
            const size_t tower_base = tower * n;
            for (size_t h = 0; h < small_dim; ++h)
                component_key[tower_base + h * rows_per_ciphertext] =
                    secret_coeff[tower_base + h * rows_per_ciphertext + component];
        }

        seal::util::ntt_negacyclic_harvey(
            seal::util::RNSIter(component_key.data(), n), k, key_context_data.small_ntt_tables());

        ModPackSwitchingKey key;
        key.data().resize(1);
        keygen.generate_one_kswitch_key(seal::util::ConstRNSIter(component_key.data(), n), key.data()[0], false);
        key.parms_id() = context.key_parms_id();
        keys.push_back(std::move(key));
    }

    return keys;
}

void switch_key_component_inplace(const seal::SEALContext& context,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key) {
    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    switch_key_component_inplace(evaluator, accumulator, component_ciphertext, switching_key);
}

void switch_key_component_inplace(const seal::Evaluator& evaluator,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key) {
    if (component_ciphertext.size() < 2)
        throw std::invalid_argument("component ciphertext must contain c1");
    if (component_ciphertext.parms_id() != accumulator.parms_id())
        throw std::invalid_argument("component and accumulator levels do not match");

    const size_t n = component_ciphertext.poly_modulus_degree();
    evaluator.switch_key_inplace(
        accumulator, seal::util::ConstRNSIter(component_ciphertext.data(1), n), switching_key, 0);
}

void switch_key_component_ntt_inplace(const seal::Evaluator& evaluator,
                                   seal::Ciphertext& accumulator,
                                   const uint64_t* component_ntt,
                                   const ModPackSwitchingKey& switching_key) {
    if (component_ntt == nullptr)
        throw std::invalid_argument("component NTT pointer must not be null");

    const size_t n = accumulator.poly_modulus_degree();
    evaluator.switch_key_inplace(accumulator, seal::util::ConstRNSIter(component_ntt, n), switching_key, 0);
}

}  // namespace ckks_matrix
