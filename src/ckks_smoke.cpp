#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include <hexl/eltwise/eltwise-add-mod.hpp>
#include <seal/seal.h>
#include <seal/util/config.h>

#ifndef SEAL_USE_INTEL_HEXL
#error "Microsoft SEAL was not built with Intel HEXL support"
#endif

int main()
{
    std::uint64_t lhs[] = { 1, 2, 3, 4 };
    std::uint64_t rhs[] = { 5, 6, 7, 8 };
    std::uint64_t sum[] = { 0, 0, 0, 0 };
    intel::hexl::EltwiseAddMod(sum, lhs, rhs, 4, 17);

    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    const std::size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(poly_modulus_degree, { 60, 40, 40, 60 }));

    seal::SEALContext context(parms);
    if (!context.parameters_set()) {
        std::cerr << "SEAL parameters are invalid\n";
        return 1;
    }

    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);
    seal::RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);

    seal::CKKSEncoder encoder(context);
    seal::Encryptor encryptor(context, public_key);
    seal::Evaluator evaluator(context);
    seal::Decryptor decryptor(context, secret_key);

    const double scale = std::pow(2.0, 40);
    std::vector<double> input = { 1.0, 2.0, 3.0, 4.0 };
    seal::Plaintext plain;
    encoder.encode(input, scale, plain);

    seal::Ciphertext encrypted;
    encryptor.encrypt(plain, encrypted);
    evaluator.square_inplace(encrypted);
    evaluator.relinearize_inplace(encrypted, relin_keys);
    evaluator.rescale_to_next_inplace(encrypted);

    seal::Plaintext decrypted_plain;
    decryptor.decrypt(encrypted, decrypted_plain);

    std::vector<double> decoded;
    encoder.decode(decrypted_plain, decoded);

    std::cout << "HEXL add mod result: ";
    for (std::uint64_t value : sum) {
        std::cout << value << ' ';
    }
    std::cout << "\nCKKS square result: ";
    for (std::size_t i = 0; i < input.size(); ++i) {
        std::cout << decoded[i] << ' ';
    }
    std::cout << "\nSEAL " << SEAL_VERSION << " built with Intel HEXL\n";

    return 0;
}
