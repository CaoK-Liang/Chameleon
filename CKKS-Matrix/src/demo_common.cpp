#include "demo_common.hpp"

#include "algorithm2.hpp"
#include "matrix.hpp"
#include "modular_arith.hpp"
#include "options.hpp"
#include "seal_helpers.hpp"
#include "timing.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ckks_matrix {
namespace {

Options make_options(const DemoParameters& parameters, size_t dim) {
    Options options;
    options.poly_modulus_degree = parameters.poly_modulus_degree;
    options.dim = dim;
    options.scale_bits = static_cast<uint32_t>(parameters.input_scale_bits);
    options.tolerance = parameters.tolerance;
    options.coeff_modulus_bits = parameters.coeff_modulus_bits;
    return options;
}

void print_coeff_modulus_bits(const std::vector<int>& bits) {
    std::cout << "{";
    for (size_t i = 0; i < bits.size(); ++i) {
        if (i != 0)
            std::cout << ",";
        std::cout << bits[i];
    }
    std::cout << "}";
}

void print_shape(const MatmulShape& shape, const DemoParameters& parameters, size_t rows_per_ciphertext) {
    std::cout << "plain_matrix=" << shape.plaintext_rows << "x" << shape.shared_dim
              << ", cipher_matrix=" << shape.shared_dim << "x" << shape.ciphertext_cols
              << ", output_matrix=" << shape.plaintext_rows << "x" << shape.ciphertext_cols
              << ", poly_modulus_degree(N)=" << parameters.poly_modulus_degree
              << ", rows_per_ciphertext=" << rows_per_ciphertext
              << ", input_scale=2^" << parameters.input_scale_bits
              << ", plain_scale=current last RNS prime"
              << ", SEAL coeff_modulus_bits=";
    print_coeff_modulus_bits(parameters.coeff_modulus_bits);
    std::cout << std::endl;
}

void print_context_moduli(const seal::SEALContext& context) {
    const auto data = context.get_context_data(context.first_parms_id());
    if (!data)
        return;
    std::cout << "Actual SEAL coeff modulus bit sizes:";
    uint32_t total = 0;
    double log_q = 0.0;
    for (const auto& modulus : data->parms().coeff_modulus()) {
        std::cout << ' ' << modulus.bit_count();
        total += modulus.bit_count();
        log_q += std::log2(static_cast<double>(modulus.value()));
    }
    std::cout << " (bitSizeSum(Q)=" << total << ", log2(Q)=" << std::fixed << std::setprecision(2)
              << log_q << std::defaultfloat << ')' << std::endl;
}

HostMatrix add_plain_matrices(const HostMatrix& lhs, const HostMatrix& rhs) {
    const size_t rows = row_count(lhs);
    const size_t cols = col_count(lhs);
    if (rows != row_count(rhs) || cols != col_count(rhs))
        throw std::invalid_argument("add_plain_matrices dimension mismatch");

    HostMatrix result(rows, std::vector<double>(cols, 0.0));
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col)
            result[row][col] = lhs[row][col] + rhs[row][col];
    }
    return result;
}

MlweMatrixCiphertext encode_trivial_mlwe_matrix(
    const seal::SEALContext& context, const HostMatrix& matrix, size_t rows_per_ciphertext, long double scale) {
    const auto context_data = context.get_context_data(context.first_parms_id());
    if (!context_data)
        throw std::invalid_argument("invalid first parms_id for trivial MLWE encoding");

    const size_t rows = row_count(matrix);
    const size_t cols = col_count(matrix);
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    validate_matrix_for_packing(rows, cols, poly_modulus_degree, "trivial MLWE matrix");
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext does not match trivial MLWE column count");

    MlweMatrixCiphertext state;
    state.parms_id = context.first_parms_id();
    state.scale = static_cast<double>(scale);
    state.rows = rows;
    state.cols = cols;
    const auto moduli = coeff_moduli(context, state.parms_id);
    state.b_towers.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));

    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        const uint64_t modulus = moduli[tower];
        auto& b_tower = state.b_towers[tower];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col)
                b_tower[row * cols + col] = encode_scaled_to_mod(matrix[row][col], scale, modulus);
        }
    }
    return state;
}

}  // namespace

void run_pt_ct_case(const char* demo_name, const MatmulShape& shape, const DemoParameters& parameters,
                    bool open_mp) {
    validate_matmul_shape(shape, parameters.poly_modulus_degree);
    const size_t rows_per_ciphertext = parameters.poly_modulus_degree / shape.ciphertext_cols;
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);

    std::cout << "===== " << demo_name << ": " << shape.plaintext_rows << "x" << shape.shared_dim
              << " PT * " << shape.shared_dim << "x" << shape.ciphertext_cols << " CT =====" << std::endl;
    print_shape(shape, parameters, rows_per_ciphertext);

    const size_t dim = std::max({shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols});
    auto context = make_ckks_context(make_options(parameters, dim));
    print_context_moduli(context);
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);

    auto switching_keys = create_mod_pack_switching_keys(context, secret_key, rows_per_ciphertext);

    const HostMatrix cipher_matrix = make_cipher_matrix(shape.shared_dim, shape.ciphertext_cols);
    const HostMatrix plain_matrix = make_plain_matrix(shape.plaintext_rows, shape.shared_dim);
    const HostMatrix expected = multiply_plain_matrices(plain_matrix, cipher_matrix);

    auto encrypted = encrypt_matrix_strips(context, public_key, cipher_matrix, rows_per_ciphertext, input_scale);
    print_ciphertext_chain(context, "Encrypted input strip[0]", encrypted.front());
    const long double plain_scale = last_ciphertext_modulus(context, encrypted.front());

    auto product = open_mp
        ? multiply_plain_matrix_cipher_matrix_parallel(context, encrypted, plain_matrix, switching_keys,
                                                       shape, rows_per_ciphertext, plain_scale)
        : multiply_plain_matrix_cipher_matrix(context, encrypted, plain_matrix, switching_keys,
                                              shape, rows_per_ciphertext, plain_scale);
    const HostMatrix actual =
        decrypt_coefficient_packed_matrix(context, secret_key, product, shape.plaintext_rows,
                                       shape.ciphertext_cols, rows_per_ciphertext);
    check_close(actual, expected, parameters.tolerance);
}

void run_pt_ct_chain(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                     size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp) {
    const size_t rows_per_ciphertext = parameters.poly_modulus_degree / ciphertext_cols;
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);

    std::cout << "===== " << demo_name << ": chained rectangular PT-CT =====" << std::endl;
    std::cout << "poly_modulus_degree(N)=" << parameters.poly_modulus_degree << ", ciphertext_cols=" << ciphertext_cols
              << ", rows_per_ciphertext=" << rows_per_ciphertext
              << ", input_scale=2^" << parameters.input_scale_bits
              << ", plain_scale=current last RNS prime"
              << ", SEAL coeff_modulus_bits=";
    print_coeff_modulus_bits(parameters.coeff_modulus_bits);
    std::cout << std::endl;

    for (const auto& step : steps)
        validate_matmul_shape(step.shape, parameters.poly_modulus_degree);

    const size_t dim = std::max(initial_rows, [&]() {
        size_t result = ciphertext_cols;
        for (const auto& step : steps)
            result = std::max({result, step.shape.plaintext_rows, step.shape.shared_dim, step.shape.ciphertext_cols});
        return result;
    }());
    auto context = make_ckks_context(make_options(parameters, dim));
    print_context_moduli(context);
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);
    auto switching_keys = create_mod_pack_switching_keys(context, secret_key, rows_per_ciphertext);

    HostMatrix current_plain = make_cipher_matrix(initial_rows, ciphertext_cols);
    validate_matrix_for_packing(row_count(current_plain), col_count(current_plain),
                                parameters.poly_modulus_degree, "initial ciphertext matrix");
    auto current_encrypted = encrypt_matrix_strips(context, public_key, current_plain, rows_per_ciphertext, input_scale);

    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        if (row_count(current_plain) != step.shape.shared_dim || col_count(current_plain) != step.shape.ciphertext_cols)
            throw std::logic_error("chain shape mismatch");

        std::cout << "----- PT-CT #" << (i + 1) << ": " << step.u_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.shared_dim
                  << " * " << step.in_name << " " << step.shape.shared_dim << "x"
                  << step.shape.ciphertext_cols << " -> " << step.out_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.ciphertext_cols << " -----" << std::endl;

        const HostMatrix plain_matrix = make_plain_matrix(step.shape.plaintext_rows, step.shape.shared_dim);
        HostMatrix expected = multiply_plain_matrices(plain_matrix, current_plain);
        const long double plain_scale = last_ciphertext_modulus(context, current_encrypted.front());

        auto product = open_mp
            ? multiply_plain_matrix_cipher_matrix_parallel(context, current_encrypted, plain_matrix,
                                                           switching_keys, step.shape,
                                                           rows_per_ciphertext, plain_scale)
            : multiply_plain_matrix_cipher_matrix(context, current_encrypted, plain_matrix,
                                                  switching_keys, step.shape,
                                                  rows_per_ciphertext, plain_scale);

        const HostMatrix actual =
            decrypt_coefficient_packed_matrix(context, secret_key, product, step.shape.plaintext_rows,
                                           step.shape.ciphertext_cols, rows_per_ciphertext);
        check_close(actual, expected, parameters.tolerance);

        current_plain = std::move(expected);
        current_encrypted = std::move(product);
    }
}

void run_pt_ct_chain_fused_mlwe(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                                size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp) {
    const size_t rows_per_ciphertext = parameters.poly_modulus_degree / ciphertext_cols;
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);

    std::cout << "===== " << demo_name << ": fused MLWE-domain chained PT-CT =====" << std::endl;
    std::cout << "poly_modulus_degree(N)=" << parameters.poly_modulus_degree << ", ciphertext_cols=" << ciphertext_cols
              << ", rows_per_ciphertext=" << rows_per_ciphertext
              << ", input_scale=2^" << parameters.input_scale_bits
              << ", plain_scale=current last RNS prime"
              << ", SEAL coeff_modulus_bits=";
    print_coeff_modulus_bits(parameters.coeff_modulus_bits);
    std::cout << std::endl;

    for (const auto& step : steps)
        validate_matmul_shape(step.shape, parameters.poly_modulus_degree);

    const size_t dim = std::max(initial_rows, [&]() {
        size_t result = ciphertext_cols;
        for (const auto& step : steps)
            result = std::max({result, step.shape.plaintext_rows, step.shape.shared_dim, step.shape.ciphertext_cols});
        return result;
    }());
    auto context = make_ckks_context(make_options(parameters, dim));
    print_context_moduli(context);
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);
    auto switching_keys = create_mod_pack_switching_keys(context, secret_key, rows_per_ciphertext);

    HostMatrix current_plain = make_cipher_matrix(initial_rows, ciphertext_cols);
    validate_matrix_for_packing(row_count(current_plain), col_count(current_plain),
                                parameters.poly_modulus_degree, "initial ciphertext matrix");
    auto current_encrypted = encrypt_matrix_strips(context, public_key, current_plain, rows_per_ciphertext, input_scale);

    std::vector<HostMatrix> plain_matrices;
    std::vector<MatmulShape> shapes;
    plain_matrices.reserve(steps.size());
    shapes.reserve(steps.size());

    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        if (row_count(current_plain) != step.shape.shared_dim || col_count(current_plain) != step.shape.ciphertext_cols)
            throw std::logic_error("chain shape mismatch");

        std::cout << "----- fused PT-CT #" << (i + 1) << ": " << step.u_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.shared_dim
                  << " * " << step.in_name << " " << step.shape.shared_dim << "x"
                  << step.shape.ciphertext_cols << " -> " << step.out_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.ciphertext_cols << " -----" << std::endl;

        HostMatrix plain_matrix = make_plain_matrix(step.shape.plaintext_rows, step.shape.shared_dim);
        current_plain = multiply_plain_matrices(plain_matrix, current_plain);
        plain_matrices.push_back(std::move(plain_matrix));
        shapes.push_back(step.shape);
    }

    auto product = multiply_plain_matrix_cipher_matrix_chain_fused(
        context, current_encrypted, plain_matrices, switching_keys, shapes, rows_per_ciphertext, open_mp);

    const MatmulShape& final_shape = steps.back().shape;
    const HostMatrix actual =
        decrypt_coefficient_packed_matrix(context, secret_key, product, final_shape.plaintext_rows,
                                       final_shape.ciphertext_cols, rows_per_ciphertext);
    check_close(actual, current_plain, parameters.tolerance);
}

void run_pt_ct_chain_pure_mlwe(const char* demo_name, const DemoParameters& parameters, size_t ciphertext_cols,
                               size_t initial_rows, const std::vector<ChainStep>& steps, bool open_mp) {
    const size_t rows_per_ciphertext = parameters.poly_modulus_degree / ciphertext_cols;
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);

    std::cout << "===== " << demo_name << ": pure MLWE-domain chained PT-CT =====" << std::endl;
    std::cout << "poly_modulus_degree(N)=" << parameters.poly_modulus_degree << ", ciphertext_cols=" << ciphertext_cols
              << ", rows_per_ciphertext=" << rows_per_ciphertext
              << ", input_scale=2^" << parameters.input_scale_bits
              << ", plain_scale=current last RNS prime"
              << ", SEAL coeff_modulus_bits=";
    print_coeff_modulus_bits(parameters.coeff_modulus_bits);
    std::cout << std::endl;

    for (const auto& step : steps)
        validate_matmul_shape(step.shape, parameters.poly_modulus_degree);

    const size_t dim = std::max(initial_rows, [&]() {
        size_t result = ciphertext_cols;
        for (const auto& step : steps)
            result = std::max({result, step.shape.plaintext_rows, step.shape.shared_dim, step.shape.ciphertext_cols});
        return result;
    }());
    auto context = make_ckks_context(make_options(parameters, dim));
    print_context_moduli(context);
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();

    HostMatrix current_plain = make_cipher_matrix(initial_rows, ciphertext_cols);
    validate_matrix_for_packing(row_count(current_plain), col_count(current_plain),
                                parameters.poly_modulus_degree, "initial MLWE plaintext matrix");
    MlweMatrixCiphertext current_encrypted =
        encrypt_matrix_mlwe(context, secret_key, current_plain, rows_per_ciphertext, input_scale, open_mp);

    std::vector<HostMatrix> plain_matrices;
    std::vector<MatmulShape> shapes;
    plain_matrices.reserve(steps.size());
    shapes.reserve(steps.size());

    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        if (row_count(current_plain) != step.shape.shared_dim || col_count(current_plain) != step.shape.ciphertext_cols)
            throw std::logic_error("chain shape mismatch");

        std::cout << "----- pure MLWE PT-CT #" << (i + 1) << ": " << step.u_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.shared_dim
                  << " * " << step.in_name << " " << step.shape.shared_dim << "x"
                  << step.shape.ciphertext_cols << " -> " << step.out_name << " "
                  << step.shape.plaintext_rows << "x" << step.shape.ciphertext_cols << " -----" << std::endl;

        HostMatrix plain_matrix = make_plain_matrix(step.shape.plaintext_rows, step.shape.shared_dim);
        current_plain = multiply_plain_matrices(plain_matrix, current_plain);
        plain_matrices.push_back(std::move(plain_matrix));
        shapes.push_back(step.shape);
    }

    current_encrypted = multiply_plain_matrix_mlwe_chain(
        context, current_encrypted, plain_matrices, shapes, rows_per_ciphertext, open_mp);

    const HostMatrix actual = decrypt_matrix_mlwe(context, secret_key, current_encrypted, rows_per_ciphertext);
    check_close(actual, current_plain, parameters.tolerance);
}

void run_mlwe_pt_ct_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims) {
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);
    std::cout << "===== " << demo_name << ": MLWE PT-CT matrix add =====" << std::endl;

    for (size_t dim : dims) {
        const size_t rows_per_ciphertext = parameters.poly_modulus_degree / dim;
        std::cout << "----- dim=" << dim << "x" << dim
                  << ", rows_per_ciphertext=" << rows_per_ciphertext << " -----" << std::endl;

        auto context = make_ckks_context(make_options(parameters, dim));
        print_context_moduli(context);
        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();

        const HostMatrix plain = make_plain_matrix(dim, dim);
        const HostMatrix ct_plain = make_cipher_matrix(dim, dim);
        const HostMatrix expected = add_plain_matrices(plain, ct_plain);
        MlweMatrixCiphertext ct =
            encode_trivial_mlwe_matrix(context, ct_plain, rows_per_ciphertext, input_scale);
        MlweMatrixCiphertext sum = add_plain_matrix_to_mlwe(context, plain, ct);
        const HostMatrix actual = decrypt_matrix_mlwe(context, secret_key, sum, rows_per_ciphertext);
        check_close(actual, expected, parameters.tolerance);
    }
}

void run_mlwe_ct_pt_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims) {
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);
    std::cout << "===== " << demo_name << ": MLWE CT-PT matrix add =====" << std::endl;

    for (size_t dim : dims) {
        const size_t rows_per_ciphertext = parameters.poly_modulus_degree / dim;
        std::cout << "----- dim=" << dim << "x" << dim
                  << ", rows_per_ciphertext=" << rows_per_ciphertext << " -----" << std::endl;

        auto context = make_ckks_context(make_options(parameters, dim));
        print_context_moduli(context);
        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();

        const HostMatrix ct_plain = make_cipher_matrix(dim, dim);
        const HostMatrix plain = make_plain_matrix(dim, dim);
        const HostMatrix expected = add_plain_matrices(ct_plain, plain);
        MlweMatrixCiphertext ct =
            encode_trivial_mlwe_matrix(context, ct_plain, rows_per_ciphertext, input_scale);
        MlweMatrixCiphertext sum = add_mlwe_to_plain_matrix(context, ct, plain);
        const HostMatrix actual = decrypt_matrix_mlwe(context, secret_key, sum, rows_per_ciphertext);
        check_close(actual, expected, parameters.tolerance);
    }
}

void run_mlwe_ct_ct_add_demo(const char* demo_name, const DemoParameters& parameters,
                             const std::vector<size_t>& dims) {
    const long double input_scale = std::ldexp(1.0L, parameters.input_scale_bits);
    std::cout << "===== " << demo_name << ": MLWE CT-CT matrix add =====" << std::endl;

    for (size_t dim : dims) {
        const size_t rows_per_ciphertext = parameters.poly_modulus_degree / dim;
        std::cout << "----- dim=" << dim << "x" << dim
                  << ", rows_per_ciphertext=" << rows_per_ciphertext << " -----" << std::endl;

        auto context = make_ckks_context(make_options(parameters, dim));
        print_context_moduli(context);
        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();

        const HostMatrix left_plain = make_cipher_matrix(dim, dim);
        const HostMatrix right_plain = make_plain_matrix(dim, dim);
        const HostMatrix expected = add_plain_matrices(left_plain, right_plain);
        MlweMatrixCiphertext left =
            encode_trivial_mlwe_matrix(context, left_plain, rows_per_ciphertext, input_scale);
        MlweMatrixCiphertext right =
            encode_trivial_mlwe_matrix(context, right_plain, rows_per_ciphertext, input_scale);
        MlweMatrixCiphertext sum = add_mlwe_ciphertexts(context, left, right);
        const HostMatrix actual = decrypt_matrix_mlwe(context, secret_key, sum, rows_per_ciphertext);
        check_close(actual, expected, parameters.tolerance);
    }
}

}  // namespace ckks_matrix
