#include <iostream>
#include <string>
#include <vector>

#define TRANSFORMER_CKKS_ENTRYPOINT transformer_main_ckks_pipeline_main
#include "bert_qk_attention_scores.cpp"
#undef TRANSFORMER_CKKS_ENTRYPOINT

int main(int argc, char** argv) {
    std::vector<std::string> owned_args;
    owned_args.reserve(static_cast<std::size_t>(argc) + 4);
    owned_args.emplace_back(argv[0]);
    owned_args.emplace_back("--softmax-spu-openbumblebee");
    owned_args.emplace_back("--softmax-no-causal-mask");
    owned_args.emplace_back("--ffn-down-projection");
    for (int i = 1; i < argc; ++i) {
        owned_args.emplace_back(argv[i]);
    }

    std::vector<char*> forwarded_args;
    forwarded_args.reserve(owned_args.size());
    for (std::string& arg : owned_args) {
        forwarded_args.push_back(arg.data());
    }

    std::cout << "===== transformer_main_ckks: full encoder block default run =====\n"
              << "Default flags: --softmax-spu-openbumblebee "
              << "--softmax-no-causal-mask --ffn-down-projection\n"
              << "Additional command-line flags are appended after these defaults.\n";
    return transformer_main_ckks_pipeline_main(
        static_cast<int>(forwarded_args.size()), forwarded_args.data());
}
