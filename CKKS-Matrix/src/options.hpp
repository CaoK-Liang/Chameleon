#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix {

struct Options {
    size_t dim = 256;
    size_t poly_modulus_degree = 8192;
    uint32_t scale_bits = 38;
    uint32_t first_modulus_bits = 58;
    uint32_t modulus_bits = 17;
    uint32_t multiplicative_depth = 1;
    uint32_t repeat_count = 4;
    double tolerance = 0.1;
    bool use_bv_key_switch = false;
    uint32_t digit_size = 0;
    std::vector<int> coeff_modulus_bits;
};

Options parse_args(int argc, char** argv);

}  // namespace ckks_matrix
