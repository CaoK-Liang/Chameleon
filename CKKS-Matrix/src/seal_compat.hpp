#pragma once

#include <seal/seal.h>

#include <memory>

namespace ckks_matrix {

class EvaluatorHandle {
public:
    explicit EvaluatorHandle(const seal::SEALContext& context)
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
        : encoder_(make_context_encoder(context)),
          evaluator_(context, encoder_ ? *encoder_ : dummy_encoder())
#else
        : evaluator_(context)
#endif
    {}

    seal::Evaluator& get() {
        return evaluator_;
    }

    const seal::Evaluator& get() const {
        return evaluator_;
    }

    operator seal::Evaluator&() {
        return evaluator_;
    }

    operator const seal::Evaluator&() const {
        return evaluator_;
    }

private:
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
    static std::unique_ptr<seal::CKKSEncoder> make_context_encoder(
        const seal::SEALContext& context) {
        const auto context_data = context.first_context_data();
        if (context_data &&
            context_data->parms().scheme() == seal::scheme_type::ckks) {
            return std::make_unique<seal::CKKSEncoder>(context);
        }
        return nullptr;
    }

    static seal::SEALContext& dummy_context() {
        static seal::SEALContext context = [] {
            seal::EncryptionParameters parms(seal::scheme_type::ckks);
            parms.set_poly_modulus_degree(8192);
            parms.set_coeff_modulus(
                seal::CoeffModulus::Create(8192, {60, 40, 60}));
            return seal::SEALContext(
                parms, true, seal::sec_level_type::none);
        }();
        return context;
    }

    static seal::CKKSEncoder& dummy_encoder() {
        static seal::CKKSEncoder encoder(dummy_context());
        return encoder;
    }

    std::unique_ptr<seal::CKKSEncoder> encoder_;
#endif
    seal::Evaluator evaluator_;
};

inline EvaluatorHandle make_evaluator(const seal::SEALContext& context) {
    return EvaluatorHandle(context);
}

}  // namespace ckks_matrix
