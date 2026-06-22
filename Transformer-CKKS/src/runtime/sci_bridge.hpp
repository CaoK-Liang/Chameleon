#pragma once

#include "runtime/two_party_runtime.hpp"

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
#include "BuildingBlocks/value-extension.h"
#include "OT/ot_pack.h"
#include "utils/io_pack.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace transformer_ckks::runtime {

struct FieldToRingResult {
    std::vector<std::int64_t> ring_share;
    std::uint64_t comm_bytes = 0;
    std::uint64_t rounds = 0;
    double wall_ms = 0.0;
};

struct SciBridgeStats {
    std::uint64_t setup_comm_bytes = 0;
    std::uint64_t setup_rounds = 0;
    double setup_ms = 0.0;
    std::uint64_t f2r_comm_bytes = 0;
    std::uint64_t f2r_rounds = 0;
    std::uint64_t f2r_calls = 0;
};

inline int modulus_bit_length(std::uint64_t modulus) {
    if (modulus <= 1) {
        throw std::invalid_argument("field-to-ring modulus must be > 1");
    }
    int bits = 0;
    std::uint64_t value = modulus - 1;
    while (value != 0) {
        ++bits;
        value >>= 1;
    }
    return bits;
}

inline std::int64_t center_ring_word(std::uint64_t value, int bitwidth) {
    if (bitwidth <= 0 || bitwidth > 63) {
        throw std::invalid_argument("center_ring_word expects 1..63 bits");
    }
    const std::uint64_t mask = (1ULL << bitwidth) - 1;
    const std::uint64_t sign_bit = 1ULL << (bitwidth - 1);
    value &= mask;
    if ((value & sign_bit) == 0) {
        return static_cast<std::int64_t>(value);
    }
    const __int128 centered =
        static_cast<__int128>(value) - (static_cast<__int128>(1) << bitwidth);
    return static_cast<std::int64_t>(centered);
}

inline int sci_bridge_port(const TwoPartyRuntime& runtime) {
    const int base = runtime.port();
    if (base <= 0) {
        return 18000;
    }
    if (base <= 55535) {
        return base + 10000;
    }
    return base - 10000;
}

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI

class SciBridgeRuntime {
public:
    explicit SciBridgeRuntime(const TwoPartyRuntime& runtime)
        : party_(runtime.sci_party()),
          port_(sci_bridge_port(runtime)),
          address_(runtime.address()) {
        if (party_ != sci::ALICE && party_ != sci::BOB) {
            throw std::runtime_error("SCI bridge needs an active ALICE/BOB runtime");
        }
        const auto setup_start = std::chrono::steady_clock::now();
        iopack_ = std::make_unique<sci::IOPack>(party_, port_, address_);
        otpack_ = std::make_unique<sci::OTPack>(iopack_.get(), party_);
        const auto setup_end = std::chrono::steady_clock::now();
        stats_.setup_comm_bytes = iopack_->get_comm();
        stats_.setup_rounds = iopack_->get_rounds();
        stats_.setup_ms =
            std::chrono::duration<double, std::milli>(
                setup_end - setup_start).count();
    }

    FieldToRingResult field_to_ring(const std::vector<std::uint64_t>& q_share,
                                    std::uint64_t modulus,
                                    int bit_out) {
        if (bit_out <= 0 || bit_out > 63) {
            throw std::invalid_argument("SCI field-to-ring expects 1..63 output bits");
        }
        FieldToRingResult result;
        result.ring_share.assign(q_share.size(), 0);
        if (q_share.empty()) {
            return result;
        }
        if (q_share.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("SCI field-to-ring batch is too large");
        }

        const int bit_in = modulus_bit_length(modulus);
        if (bit_in > 63 || bit_out > bit_in) {
            throw std::invalid_argument(
                "SCI field-to-ring expects output bits <= input modulus bits <= 63");
        }

        std::vector<std::uint64_t> mutable_share(q_share);
        for (auto& value : mutable_share) {
            value %= modulus;
        }
        const std::uint64_t comm_start = iopack_->get_comm();
        const std::uint64_t rounds_start = iopack_->get_rounds();
        const auto start = std::chrono::steady_clock::now();
        XTProtocol xt(party_, iopack_.get(), otpack_.get());
        std::vector<std::uint8_t> msb_share(mutable_share.size(), 0);
        std::vector<std::uint8_t> wrap_share(mutable_share.size(), 0);
        xt.aux->MSB_to_Wrap(
            mutable_share.data(), msb_share.data(), wrap_share.data(),
            static_cast<int32_t>(mutable_share.size()), bit_in);
        const std::uint64_t ring_mask = (1ULL << bit_out) - 1;
        for (std::size_t i = 0; i < mutable_share.size(); ++i) {
            const std::uint64_t converted =
                (mutable_share[i] -
                 (static_cast<std::uint64_t>(wrap_share[i] & 1U) * modulus)) &
                ring_mask;
            result.ring_share[i] = center_ring_word(converted, bit_out);
        }
        const auto end = std::chrono::steady_clock::now();
        result.comm_bytes = iopack_->get_comm() - comm_start;
        result.rounds = iopack_->get_rounds() - rounds_start;
        result.wall_ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        stats_.f2r_comm_bytes += result.comm_bytes;
        stats_.f2r_rounds += result.rounds;
        stats_.f2r_calls += 1;
        return result;
    }

    const SciBridgeStats& stats() const {
        return stats_;
    }

private:
    int party_ = 0;
    int port_ = 0;
    std::string address_;
    std::unique_ptr<sci::IOPack> iopack_;
    std::unique_ptr<sci::OTPack> otpack_;
    SciBridgeStats stats_;
};

inline SciBridgeRuntime& active_sci_bridge_runtime() {
    TwoPartyRuntime* runtime = active_runtime();
    if (!runtime || !runtime->enabled()) {
        throw std::runtime_error("SCI bridge needs an active two-party runtime");
    }
    static std::mutex mutex;
    static std::unique_ptr<SciBridgeRuntime> bridge;
    std::lock_guard<std::mutex> lock(mutex);
    if (!bridge) {
        bridge = std::make_unique<SciBridgeRuntime>(*runtime);
    }
    return *bridge;
}

inline FieldToRingResult field_to_ring_local_share(
    const std::vector<std::uint64_t>& q_share,
    std::uint64_t modulus,
    int bit_out) {
    return active_sci_bridge_runtime().field_to_ring(q_share, modulus, bit_out);
}

inline void warmup_sci_bridge_runtime() {
    (void)active_sci_bridge_runtime();
}

inline SciBridgeStats sci_bridge_stats() {
    return active_sci_bridge_runtime().stats();
}

#else

inline FieldToRingResult field_to_ring_local_share(
    const std::vector<std::uint64_t>&,
    std::uint64_t,
    int) {
    throw std::runtime_error("SCI field-to-ring bridge requires EzPC/SCI support");
}

inline void warmup_sci_bridge_runtime() {
    throw std::runtime_error("SCI field-to-ring bridge requires EzPC/SCI support");
}

inline SciBridgeStats sci_bridge_stats() {
    return {};
}

#endif

}  // namespace transformer_ckks::runtime
