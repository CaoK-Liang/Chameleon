#include "seal_helpers.hpp"

#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include "timing.hpp"

#include <hexl/eltwise/eltwise-add-mod.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace ckks_matrix {
namespace {

std::vector<int> create_coeff_modulus_bits(const Options& options) {
    if (!options.coeff_modulus_bits.empty())
        return options.coeff_modulus_bits;

    std::vector<int> bits;
    bits.push_back(static_cast<int>(options.first_modulus_bits));
    const uint32_t middleBits = options.modulus_bits == 0 ? options.scale_bits : options.modulus_bits;
    const size_t middleCount = std::max<uint32_t>(1, options.multiplicative_depth);
    for (size_t i = 0; i < middleCount; ++i)
        bits.push_back(static_cast<int>(middleBits));
    bits.push_back(60);
    return bits;
}

const seal::SEALContext::ContextData& require_context_data(const seal::SEALContext& context,
                                                         seal::parms_id_type parms_id) {
    auto data = context.get_context_data(parms_id);
    if (!data)
        throw std::invalid_argument("invalid parms_id");
    return *data;
}

std::vector<std::vector<uint64_t>> zero_tower_coeffs(size_t coeff_modulus_size, size_t poly_modulus_degree) {
    return std::vector<std::vector<uint64_t>>(coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
}

void validate_tower_shape(const seal::SEALContext& context, seal::parms_id_type parms_id,
                        const std::vector<std::vector<uint64_t>>& coeffs) {
    const auto& context_data = require_context_data(context, parms_id);
    const size_t poly_modulus_degree = context_data.parms().poly_modulus_degree();
    const size_t coeff_modulus_size = context_data.parms().coeff_modulus().size();
    if (coeffs.size() != coeff_modulus_size)
        throw std::invalid_argument("unexpected tower count");
    for (const auto& tower : coeffs) {
        if (tower.size() != poly_modulus_degree)
            throw std::invalid_argument("unexpected tower coefficient count");
    }
}

}  // namespace

seal::SEALContext make_ckks_context(const Options& options) {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(options.poly_modulus_degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(options.poly_modulus_degree, create_coeff_modulus_bits(options)));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

std::vector<seal::Ciphertext> encrypt_matrix_strips(
    const seal::SEALContext& context, const seal::PublicKey& public_key, const HostMatrix& matrix,
    size_t rows_per_ciphertext, long double scale) {
    Timer timer("Encrypt matrix strips");
    const auto parms_id = context.first_parms_id();
    const auto& context_data = require_context_data(context, parms_id);
    const size_t poly_modulus_degree = context_data.parms().poly_modulus_degree();
    const auto moduli = coeff_moduli(context, parms_id);
    const size_t rows = row_count(matrix);
    const size_t cols = col_count(matrix);
    if (rows_per_ciphertext == 0 || rows_per_ciphertext * cols > poly_modulus_degree)
        throw std::invalid_argument("invalid rows_per_ciphertext for coefficient packing");

    seal::Encryptor encryptor(context, public_key);
    const size_t strip_count = (rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    std::vector<seal::Ciphertext> result;
    result.reserve(strip_count);

    for (size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<uint64_t> plain_ntt(moduli.size() * poly_modulus_degree, 0);
        for (size_t tower = 0; tower < moduli.size(); ++tower) {
            const uint64_t modulus = moduli[tower];
            const size_t tower_base = tower * poly_modulus_degree;
            for (size_t r = 0; r < rows_per_ciphertext; ++r) {
                const size_t row = strip * rows_per_ciphertext + r;
                if (row >= rows)
                    break;
                for (size_t h = 0; h < cols; ++h) {
                    const size_t coeff_index = h * rows_per_ciphertext + r;
                    plain_ntt[tower_base + coeff_index] = encode_scaled_to_mod(matrix[row][h], scale, modulus);
                }
            }
        }
        transform_poly_to_ntt_inplace(context, parms_id, plain_ntt.data());

        seal::Ciphertext encrypted;
        encryptor.encrypt_zero(parms_id, encrypted);
        encrypted.scale() = static_cast<double>(scale);

        uint64_t* c0 = encrypted.data(0);
        for (size_t tower = 0; tower < moduli.size(); ++tower) {
            intel::hexl::EltwiseAddMod(c0 + tower * poly_modulus_degree, c0 + tower * poly_modulus_degree,
                                       plain_ntt.data() + tower * poly_modulus_degree, poly_modulus_degree, moduli[tower]);
        }
        result.push_back(std::move(encrypted));
    }

    return result;
}

void mod_decomp_to_matrices(const seal::SEALContext& context, const std::vector<seal::Ciphertext>& ciphertexts,
                           size_t rows, size_t cols, size_t rows_per_ciphertext,
                           std::vector<std::vector<uint64_t>>& a_matrix,
                           std::vector<std::vector<uint64_t>>& b_matrix) {
    Timer timer("ModDecomp and build A/B");
    if (ciphertexts.empty())
        throw std::invalid_argument("No ciphertexts to decompose");

    const auto parms_id = ciphertexts.front().parms_id();
    const auto& context_data = require_context_data(context, parms_id);
    const size_t poly_modulus_degree = context_data.parms().poly_modulus_degree();
    const auto moduli = coeff_moduli(context, parms_id);

    a_matrix.assign(moduli.size(), std::vector<uint64_t>(rows * poly_modulus_degree, 0));
    b_matrix.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));

    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    for (size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        seal::Ciphertext coeff = ciphertexts[strip];
        if (coeff.is_ntt_form())
            evaluator.transform_from_ntt_inplace(coeff);

        const uint64_t* b = coeff.data(0);
        const uint64_t* a = coeff.data(1);

        for (size_t tower = 0; tower < moduli.size(); ++tower) {
            const uint64_t modulus = moduli[tower];
            const size_t tower_base = tower * poly_modulus_degree;
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t global_row = strip * rows_per_ciphertext + row_in_strip;
                if (global_row >= rows)
                    break;

                for (size_t h = 0; h < cols; ++h)
                    b_matrix[tower][global_row * cols + h] = b[tower_base + h * rows_per_ciphertext + row_in_strip];

                for (size_t component = 0; component < rows_per_ciphertext; ++component) {
                    for (size_t h = 0; h < cols; ++h) {
                        uint64_t value = 0;
                        if (row_in_strip >= component) {
                            const size_t src_residue = row_in_strip - component;
                            value = a[tower_base + h * rows_per_ciphertext + src_residue];
                        }
                        else {
                            const size_t src_residue = rows_per_ciphertext + row_in_strip - component;
                            if (h == 0)
                                value = negate_mod(a[tower_base + (cols - 1) * rows_per_ciphertext + src_residue], modulus);
                            else
                                value = a[tower_base + (h - 1) * rows_per_ciphertext + src_residue];
                        }
                        a_matrix[tower][global_row * poly_modulus_degree + component * cols + h] = value;
                    }
                }
            }
        }
    }
}

seal::Ciphertext make_ciphertext_from_coeff_polys(const seal::SEALContext& context, seal::parms_id_type parms_id,
                                              const std::vector<std::vector<uint64_t>>& c0_coeffs,
                                              const std::vector<std::vector<uint64_t>>& c1_coeffs,
                                              double scale) {
    validate_tower_shape(context, parms_id, c0_coeffs);
    validate_tower_shape(context, parms_id, c1_coeffs);

    const auto& context_data = require_context_data(context, parms_id);
    const size_t poly_modulus_degree = context_data.parms().poly_modulus_degree();
    const size_t coeff_modulus_size = context_data.parms().coeff_modulus().size();
    const auto moduli = coeff_moduli(context, parms_id);

    seal::Ciphertext result(context, parms_id, 2);
    result.resize(context, parms_id, 2);
    result.is_ntt_form() = false;
    result.scale() = scale;

    for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
        const size_t tower_base = tower * poly_modulus_degree;
        const uint64_t modulus = moduli[tower];
        for (size_t i = 0; i < poly_modulus_degree; ++i) {
            result.data(0)[tower_base + i] = c0_coeffs[tower][i] % modulus;
            result.data(1)[tower_base + i] = c1_coeffs[tower][i] % modulus;
        }
    }

    transform_poly_to_ntt_inplace(context, parms_id, result.data(0));
    transform_poly_to_ntt_inplace(context, parms_id, result.data(1));
    result.is_ntt_form() = true;
    return result;
}

HostMatrix decrypt_coefficient_packed_matrix(const seal::SEALContext& context, const seal::SecretKey& secret_key,
                                           const std::vector<seal::Ciphertext>& ciphertexts,
                                           size_t rows, size_t cols, size_t rows_per_ciphertext) {
    Timer timer("Decrypt output matrix");
    HostMatrix decoded(rows, std::vector<double>(cols, 0.0));
    seal::Decryptor decryptor(context, secret_key);

    for (size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        seal::Plaintext plain;
        decryptor.decrypt(ciphertexts[strip], plain);
        const auto parms_id = plain.parms_id();
        const auto& context_data = require_context_data(context, parms_id);
        const size_t poly_modulus_degree = context_data.parms().poly_modulus_degree();
        const auto moduli = coeff_moduli(context, parms_id);
        std::vector<uint64_t> coeffs(plain.data(), plain.data() + plain.coeff_count());
        transform_poly_from_ntt_inplace(context, parms_id, coeffs.data());

        const uint64_t modulus = moduli.front();
        const double scale = ciphertexts[strip].scale();
        for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
            const size_t row = strip * rows_per_ciphertext + row_in_strip;
            if (row >= rows)
                break;
            for (size_t h = 0; h < cols; ++h) {
                const size_t coeff_index = h * rows_per_ciphertext + row_in_strip;
                if (coeff_index >= poly_modulus_degree)
                    throw std::logic_error("coefficient packing index exceeds ring dimension");
                decoded[row][h] = static_cast<double>(centered_from_mod(coeffs[coeff_index], modulus)) / scale;
            }
        }
    }

    return decoded;
}

std::vector<uint32_t> ciphertext_modulus_bits(const seal::SEALContext& context, const seal::Ciphertext& ciphertext) {
    const auto& context_data = require_context_data(context, ciphertext.parms_id());
    std::vector<uint32_t> bits;
    for (const auto& modulus : context_data.parms().coeff_modulus())
        bits.push_back(modulus.bit_count());
    return bits;
}

uint32_t sum_bits(const std::vector<uint32_t>& bits) {
    uint32_t total = 0;
    for (uint32_t bit : bits)
        total += bit;
    return total;
}

double ciphertext_modulus_log2(const seal::SEALContext& context, const seal::Ciphertext& ciphertext) {
    const auto& context_data = require_context_data(context, ciphertext.parms_id());
    double total = 0.0;
    for (const auto& modulus : context_data.parms().coeff_modulus())
        total += std::log2(static_cast<double>(modulus.value()));
    return total;
}

long double last_ciphertext_modulus(const seal::SEALContext& context, const seal::Ciphertext& ciphertext) {
    const auto& context_data = require_context_data(context, ciphertext.parms_id());
    return static_cast<long double>(context_data.parms().coeff_modulus().back().value());
}

void print_ciphertext_chain(const seal::SEALContext& context, const std::string& label,
                          const seal::Ciphertext& ciphertext) {
    std::cout << label << ": size=" << ciphertext.size()
              << ", N=" << ciphertext.poly_modulus_degree()
              << ", towers=" << ciphertext.coeff_modulus_size()
              << ", log2(scale)=" << std::fixed << std::setprecision(2) << std::log2(ciphertext.scale())
              << ", bitSizeSum(Q)=" << sum_bits(ciphertext_modulus_bits(context, ciphertext))
              << ", log2(Q)=" << ciphertext_modulus_log2(context, ciphertext)
              << std::defaultfloat << std::endl;
}

}  // namespace ckks_matrix
