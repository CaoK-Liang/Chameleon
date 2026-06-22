#pragma once

#include <cstdint>
#include <vector>

namespace ckks_matrix {

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t modulus);
uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t modulus);
uint64_t signed_to_mod(int64_t value, uint64_t modulus);
uint64_t negate_mod(uint64_t value, uint64_t modulus);
int64_t encode_scaled_integer(double value, long double scale);
uint64_t encode_scaled_to_mod(double value, long double scale, uint64_t modulus);
int64_t centered_from_mod(uint64_t value, uint64_t modulus);

struct MontgomeryReducer {
    explicit MontgomeryReducer(uint64_t q = 0);

    uint64_t convert_scalar(uint64_t value) const;
    uint64_t multiply_by_converted_scalar(uint64_t converted_scalar, uint64_t value) const;
    uint64_t multiply(uint64_t a, uint64_t b) const;
    uint64_t reduce(unsigned __int128 value) const;

    uint64_t modulus = 0;
    uint64_t neg_inverse = 0;
    uint64_t r2_mod = 0;
    bool montgomery = false;
};

std::vector<MontgomeryReducer> build_reducers(const std::vector<uint64_t>& moduli);

}  // namespace ckks_matrix
