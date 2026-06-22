#include "modular_arith.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ckks_matrix {

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t modulus) {
    const uint64_t sum = a + b;
    return (sum >= modulus || sum < a) ? sum - modulus : sum;
}

uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t modulus) {
    return a >= b ? a - b : modulus - (b - a);
}

MontgomeryReducer::MontgomeryReducer(uint64_t q) : modulus(q) {
    if (modulus > 1 && (modulus & 1U) != 0) {
        montgomery = true;
        uint64_t inv = 1;
        for (int i = 0; i < 6; ++i)
            inv *= 2 - modulus * inv;
        neg_inverse = 0 - inv;

        const auto r = static_cast<unsigned __int128>(1) << 64;
        const uint64_t r_mod = static_cast<uint64_t>(r % modulus);
        r2_mod = static_cast<uint64_t>((static_cast<unsigned __int128>(r_mod) * r_mod) % modulus);
    }
}

uint64_t MontgomeryReducer::convert_scalar(uint64_t value) const {
    if (!montgomery)
        return value % modulus;
    return reduce(static_cast<unsigned __int128>(value) * r2_mod);
}

uint64_t MontgomeryReducer::multiply_by_converted_scalar(uint64_t converted_scalar, uint64_t value) const {
    if (!montgomery)
        return static_cast<uint64_t>((static_cast<unsigned __int128>(converted_scalar) * value) % modulus);
    return reduce(static_cast<unsigned __int128>(converted_scalar) * value);
}

uint64_t MontgomeryReducer::multiply(uint64_t a, uint64_t b) const {
    return multiply_by_converted_scalar(convert_scalar(a), b);
}

uint64_t MontgomeryReducer::reduce(unsigned __int128 value) const {
    const uint64_t m = static_cast<uint64_t>(value) * neg_inverse;
    const auto t = (value + static_cast<unsigned __int128>(m) * modulus) >> 64;
    uint64_t reduced = static_cast<uint64_t>(t);
    if (reduced >= modulus)
        reduced -= modulus;
    return reduced;
}

std::vector<MontgomeryReducer> build_reducers(const std::vector<uint64_t>& moduli) {
    std::vector<MontgomeryReducer> reducers;
    reducers.reserve(moduli.size());
    for (uint64_t modulus : moduli)
        reducers.emplace_back(modulus);
    return reducers;
}

uint64_t signed_to_mod(int64_t value, uint64_t modulus) {
    if (value >= 0)
        return static_cast<uint64_t>(value) % modulus;

    const uint64_t magnitude = static_cast<uint64_t>(-(value + 1)) + 1;
    const uint64_t reduced = magnitude % modulus;
    return reduced == 0 ? 0 : modulus - reduced;
}

uint64_t negate_mod(uint64_t value, uint64_t modulus) {
    return value == 0 ? 0 : modulus - value;
}

int64_t encode_scaled_integer(double value, long double scale) {
    const long double scaled = static_cast<long double>(value) * scale;
    const long double min_int = static_cast<long double>(std::numeric_limits<int64_t>::min());
    const long double max_int = static_cast<long double>(std::numeric_limits<int64_t>::max());
    if (scaled < min_int || scaled > max_int)
        throw std::overflow_error("Scaled plaintext value does not fit in int64_t");
    return static_cast<int64_t>(std::llround(scaled));
}

uint64_t encode_scaled_to_mod(double value, long double scale, uint64_t modulus) {
    return signed_to_mod(encode_scaled_integer(value, scale), modulus);
}

int64_t centered_from_mod(uint64_t value, uint64_t modulus) {
    const uint64_t half = modulus >> 1;
    if (value <= half)
        return static_cast<int64_t>(value);
    return -static_cast<int64_t>(modulus - value);
}

}  // namespace ckks_matrix
