#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <vector>

namespace ckks_matrix {

struct DemoParameters {
    size_t poly_modulus_degree = 8192;
    int input_scale_bits = 38;
    std::vector<int> coeff_modulus_bits;
    double tolerance = 0.1;
};

struct ChainStep {
    const char* u_name;
    const char* in_name;
    const char* out_name;
    MatmulShape shape;
};

void run_pt_ct_case(const char* demo_name, const MatmulShape& shape, const DemoParameters& parameters,
                    bool open_mp);

void run_pt_ct_chain(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                     size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp);

void run_pt_ct_chain_fused_mlwe(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                                size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp);

void run_pt_ct_chain_pure_mlwe(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                               size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp);

void run_mlwe_pt_ct_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims);

void run_mlwe_ct_pt_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims);

void run_mlwe_ct_ct_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims);

}  // namespace ckks_matrix
