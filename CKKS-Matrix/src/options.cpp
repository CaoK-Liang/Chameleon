#include "options.hpp"

#include <stdexcept>
#include <string>

namespace ckks_matrix {

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " + name);
            return std::string(argv[++i]);
        };

        if (arg == "--dim")
            options.dim = static_cast<size_t>(std::stoull(need_value(arg)));
        else if (arg == "--poly-modulus-degree" || arg == "--ring-dim")
            options.poly_modulus_degree = static_cast<size_t>(std::stoull(need_value(arg)));
        else if (arg == "--scale-bits")
            options.scale_bits = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--first-modulus-bits")
            options.first_modulus_bits = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--modulus-bits")
            options.modulus_bits = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--multiplicative-depth")
            options.multiplicative_depth = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--repeat-count")
            options.repeat_count = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--tolerance")
            options.tolerance = std::stod(need_value(arg));
        else if (arg == "--bv-key-switch")
            options.use_bv_key_switch = true;
        else if (arg == "--digit-size")
            options.digit_size = static_cast<uint32_t>(std::stoul(need_value(arg)));
        else if (arg == "--full-256") {
            options.dim = 256;
            options.poly_modulus_degree = 8192;
            options.first_modulus_bits = 58;
            options.modulus_bits = 17;
            options.multiplicative_depth = 1;
        }
        else if (arg == "--full-512") {
            options.dim = 512;
            options.poly_modulus_degree = 8192;
            options.first_modulus_bits = 58;
            options.modulus_bits = 17;
            options.multiplicative_depth = 1;
        }
        else if (arg == "--full-1024") {
            options.dim = 1024;
            options.poly_modulus_degree = 8192;
            options.first_modulus_bits = 58;
            options.modulus_bits = 17;
            options.multiplicative_depth = 1;
        }
        else if (arg == "--full-2048") {
            options.dim = 2048;
            options.poly_modulus_degree = 8192;
            options.first_modulus_bits = 58;
            options.modulus_bits = 17;
            options.multiplicative_depth = 1;
        }
        else if (arg == "--long-chain-256") {
            options.dim = 256;
            options.poly_modulus_degree = 16384;
            options.scale_bits = 38;
            options.first_modulus_bits = 60;
            options.modulus_bits = 60;
            options.multiplicative_depth = 4;
        }
        else if (arg == "--long-chain-512") {
            options.dim = 512;
            options.poly_modulus_degree = 16384;
            options.scale_bits = 38;
            options.first_modulus_bits = 60;
            options.modulus_bits = 60;
            options.multiplicative_depth = 4;
        }
        else if (arg == "--long-chain-1024") {
            options.dim = 1024;
            options.poly_modulus_degree = 16384;
            options.scale_bits = 38;
            options.first_modulus_bits = 60;
            options.modulus_bits = 60;
            options.multiplicative_depth = 4;
        }
        else if (arg == "--long-chain-2048") {
            options.dim = 2048;
            options.poly_modulus_degree = 16384;
            options.scale_bits = 38;
            options.first_modulus_bits = 60;
            options.modulus_bits = 60;
            options.multiplicative_depth = 4;
        }
        else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return options;
}

}  // namespace ckks_matrix
