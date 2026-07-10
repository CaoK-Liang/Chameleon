#pragma once

#include "linear/mpc_types.hpp"
#include "matrix.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(TRANSFORMER_CKKS_USE_EZPC_SCI) && TRANSFORMER_CKKS_USE_EZPC_SCI
#include "utils/constants.h"
#include "utils/net_io_channel.h"
#else
namespace sci {

inline constexpr int ALICE = 1;
inline constexpr int BOB = 2;

class NetIO {
public:
    std::uint64_t counter = 0;
    std::uint64_t num_rounds = 0;

    NetIO(const char*, int, bool, bool) {
        throw std::runtime_error(
            "two-party runtime requires EzPC/SCI support");
    }

    void sync() {}

    void send_data(const void*, int) {
        throw std::runtime_error(
            "two-party runtime requires EzPC/SCI support");
    }

    void recv_data(void*, int) {
        throw std::runtime_error(
            "two-party runtime requires EzPC/SCI support");
    }
};

}  // namespace sci
#endif

namespace transformer_ckks::runtime {

enum class PartyRole {
    kStandalone = 0,
    kAlice = sci::ALICE,
    kBob = sci::BOB,
};

struct TwoPartyConfig {
    bool enabled = false;
    PartyRole party = PartyRole::kStandalone;
    int port = 8000;
    std::string address = "127.0.0.1";
    bool quiet = false;
};

inline bool arg_starts_with(const std::string& arg, const std::string& prefix) {
    return arg.rfind(prefix, 0) == 0;
}

inline int parse_int_arg(const std::string& value, const char* label) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + value);
    }
}

inline TwoPartyConfig parse_two_party_config(int argc, char** argv) {
    TwoPartyConfig config;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--2pc" || arg == "--two-party") {
            config.enabled = true;
        } else if (arg == "--quiet-2pc") {
            config.quiet = true;
        } else if (arg_starts_with(arg, "--party=")) {
            config.enabled = true;
            const int party = parse_int_arg(arg.substr(std::strlen("--party=")), "party");
            if (party == sci::ALICE) {
                config.party = PartyRole::kAlice;
            } else if (party == sci::BOB) {
                config.party = PartyRole::kBob;
            } else {
                throw std::invalid_argument("--party must be 1(ALICE) or 2(BOB)");
            }
        } else if (arg == "--party" || arg == "-r") {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(arg) + " needs a value");
            }
            config.enabled = true;
            const int party = parse_int_arg(argv[++i], "party");
            if (party == sci::ALICE) {
                config.party = PartyRole::kAlice;
            } else if (party == sci::BOB) {
                config.party = PartyRole::kBob;
            } else {
                throw std::invalid_argument("party must be 1(ALICE) or 2(BOB)");
            }
        } else if (arg_starts_with(arg, "--role=")) {
            config.enabled = true;
            const std::string role = arg.substr(std::strlen("--role="));
            if (role == "alice" || role == "ALICE" || role == "server") {
                config.party = PartyRole::kAlice;
            } else if (role == "bob" || role == "BOB" || role == "client") {
                config.party = PartyRole::kBob;
            } else {
                throw std::invalid_argument("--role must be alice/server or bob/client");
            }
        } else if (arg_starts_with(arg, "--port=")) {
            config.port = parse_int_arg(arg.substr(std::strlen("--port=")), "port");
        } else if (arg == "--port" || arg == "-p") {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(arg) + " needs a value");
            }
            config.port = parse_int_arg(argv[++i], "port");
        } else if (arg_starts_with(arg, "--ip=")) {
            config.address = arg.substr(std::strlen("--ip="));
        } else if (arg_starts_with(arg, "--address=")) {
            config.address = arg.substr(std::strlen("--address="));
        } else if (arg == "--ip" || arg == "--address") {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(arg) + " needs a value");
            }
            config.address = argv[++i];
        }
    }
    if (config.enabled && config.party == PartyRole::kStandalone) {
        throw std::invalid_argument(
            "two-party mode needs --party=1/2 or -r 1/2");
    }
    return config;
}

inline const char* party_name(PartyRole party) {
    switch (party) {
    case PartyRole::kAlice:
        return "ALICE";
    case PartyRole::kBob:
        return "BOB";
    default:
        return "standalone";
    }
}

class TwoPartyRuntime {
public:
    explicit TwoPartyRuntime(const TwoPartyConfig& config)
        : config_(config) {
        if (!config.enabled) {
            return;
        }
        const char* address =
            config.party == PartyRole::kAlice ? nullptr : config.address.c_str();
        io_ = std::make_unique<sci::NetIO>(address, config.port, false, config.quiet);
        if (!config.quiet) {
            std::cout << "[2PC] " << party_name(config.party)
                      << " connected on port " << config.port
                      << (config.party == PartyRole::kBob
                              ? (" -> " + config.address)
                              : std::string())
                      << "\n";
        }
    }

    bool enabled() const {
        return config_.enabled;
    }

    PartyRole party() const {
        return config_.party;
    }

    int sci_party() const {
        return static_cast<int>(config_.party);
    }

    int port() const {
        return config_.port;
    }

    const std::string& address() const {
        return config_.address;
    }

    bool is_alice() const {
        return config_.party == PartyRole::kAlice;
    }

    std::uint64_t comm_bytes() const {
        return io_ ? io_->counter : 0;
    }

    std::uint64_t rounds() const {
        return io_ ? io_->num_rounds : 0;
    }

    void sync() {
        if (io_) {
            io_->sync();
        }
    }

    template <typename T>
    void send_pod(const T& value) {
        static_assert(std::is_trivially_copyable<T>::value,
                      "send_pod expects trivially copyable type");
        require_io();
        io_->send_data(&value, static_cast<int>(sizeof(T)));
    }

    template <typename T>
    T recv_pod() {
        static_assert(std::is_trivially_copyable<T>::value,
                      "recv_pod expects trivially copyable type");
        require_io();
        T value{};
        io_->recv_data(&value, static_cast<int>(sizeof(T)));
        return value;
    }

    void send_doubles(const std::vector<double>& values) {
        require_io();
        const std::uint64_t count = static_cast<std::uint64_t>(values.size());
        send_pod(count);
        if (!values.empty()) {
            io_->send_data(values.data(),
                           static_cast<int>(values.size() * sizeof(double)));
        }
    }

    std::vector<double> recv_doubles() {
        require_io();
        const std::uint64_t count = recv_pod<std::uint64_t>();
        std::vector<double> values(static_cast<std::size_t>(count), 0.0);
        if (!values.empty()) {
            io_->recv_data(values.data(),
                           static_cast<int>(values.size() * sizeof(double)));
        }
        return values;
    }

    void send_bytes(const std::vector<std::uint8_t>& bytes) {
        require_io();
        const std::uint64_t count = static_cast<std::uint64_t>(bytes.size());
        send_pod(count);
        std::uint64_t offset = 0;
        while (offset < count) {
            const std::uint64_t remaining = count - offset;
            const int chunk = static_cast<int>(std::min<std::uint64_t>(
                remaining, static_cast<std::uint64_t>(std::numeric_limits<int>::max())));
            io_->send_data(bytes.data() + offset, chunk);
            offset += static_cast<std::uint64_t>(chunk);
        }
    }

    std::vector<std::uint8_t> recv_bytes() {
        require_io();
        const std::uint64_t count = recv_pod<std::uint64_t>();
        if (count > static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("two-party byte payload is too large");
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(count));
        std::uint64_t offset = 0;
        while (offset < count) {
            const std::uint64_t remaining = count - offset;
            const int chunk = static_cast<int>(std::min<std::uint64_t>(
                remaining, static_cast<std::uint64_t>(std::numeric_limits<int>::max())));
            io_->recv_data(bytes.data() + offset, chunk);
            offset += static_cast<std::uint64_t>(chunk);
        }
        return bytes;
    }

    void send_string(const std::string& value) {
        send_bytes(std::vector<std::uint8_t>(value.begin(), value.end()));
    }

    std::string recv_string() {
        const std::vector<std::uint8_t> bytes = recv_bytes();
        return std::string(bytes.begin(), bytes.end());
    }

    template <typename SealObject>
    void send_seal_object(const SealObject& object) {
        std::ostringstream stream(std::ios::binary);
        object.save(stream, seal::compr_mode_type::none);
        const std::string payload = stream.str();
        send_bytes(std::vector<std::uint8_t>(payload.begin(), payload.end()));
    }

    template <typename SealObject>
    SealObject recv_seal_object(const seal::SEALContext& context) {
        SealObject object;
        const std::vector<std::uint8_t> bytes = recv_bytes();
        const std::string payload(bytes.begin(), bytes.end());
        std::istringstream stream(payload, std::ios::binary);
        object.load(context, stream);
        return object;
    }

    template <typename SealObject>
    void send_seal_vector(const std::vector<SealObject>& objects) {
        std::vector<std::uint8_t> packed;
        append_u64(packed, static_cast<std::uint64_t>(objects.size()));
        for (const SealObject& object : objects) {
            std::ostringstream stream(std::ios::binary);
            object.save(stream, seal::compr_mode_type::none);
            const std::string payload = stream.str();
            append_u64(packed, static_cast<std::uint64_t>(payload.size()));
            packed.insert(packed.end(), payload.begin(), payload.end());
        }
        send_bytes(packed);
    }

    template <typename SealObject>
    std::vector<SealObject> recv_seal_vector(const seal::SEALContext& context) {
        const std::vector<std::uint8_t> packed = recv_bytes();
        std::size_t offset = 0;
        const std::uint64_t count = read_u64(packed, offset);
        std::vector<SealObject> objects;
        objects.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            const std::uint64_t size = read_u64(packed, offset);
            if (size > packed.size() - offset) {
                throw std::runtime_error("batched SEAL payload is truncated");
            }
            SealObject object;
            const std::string payload(
                reinterpret_cast<const char*>(packed.data() + offset),
                static_cast<std::size_t>(size));
            std::istringstream stream(payload, std::ios::binary);
            object.load(context, stream);
            objects.push_back(std::move(object));
            offset += static_cast<std::size_t>(size);
        }
        if (offset != packed.size()) {
            throw std::runtime_error("batched SEAL payload has trailing bytes");
        }
        return objects;
    }

    void send_matrix(const ckks_matrix::HostMatrix& matrix) {
        require_io();
        const std::uint64_t rows =
            static_cast<std::uint64_t>(ckks_matrix::row_count(matrix));
        const std::uint64_t cols =
            static_cast<std::uint64_t>(ckks_matrix::col_count(matrix));
        send_pod(rows);
        send_pod(cols);
        std::vector<double> flat;
        flat.reserve(static_cast<std::size_t>(rows * cols));
        for (const auto& row : matrix) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        send_doubles(flat);
    }

    ckks_matrix::HostMatrix recv_matrix() {
        require_io();
        const std::uint64_t rows = recv_pod<std::uint64_t>();
        const std::uint64_t cols = recv_pod<std::uint64_t>();
        std::vector<double> flat = recv_doubles();
        if (flat.size() != static_cast<std::size_t>(rows * cols)) {
            throw std::runtime_error("two-party matrix payload size mismatch");
        }
        ckks_matrix::HostMatrix matrix(
            static_cast<std::size_t>(rows),
            std::vector<double>(static_cast<std::size_t>(cols), 0.0));
        std::size_t offset = 0;
        for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
            for (std::size_t c = 0; c < static_cast<std::size_t>(cols); ++c) {
                matrix[r][c] = flat[offset++];
            }
        }
        return matrix;
    }

    ckks_matrix::HostMatrix exchange_matrix(
        const ckks_matrix::HostMatrix& local_matrix) {
        if (!enabled()) {
            return local_matrix;
        }
        if (is_alice()) {
            send_matrix(local_matrix);
            return recv_matrix();
        }
        ckks_matrix::HostMatrix peer = recv_matrix();
        send_matrix(local_matrix);
        return peer;
    }

    void send_matrix_vector(const std::vector<ckks_matrix::HostMatrix>& matrices) {
        const std::uint64_t count = static_cast<std::uint64_t>(matrices.size());
        send_pod(count);
        for (const auto& matrix : matrices) {
            send_matrix(matrix);
        }
    }

    std::vector<ckks_matrix::HostMatrix> recv_matrix_vector() {
        const std::uint64_t count = recv_pod<std::uint64_t>();
        std::vector<ckks_matrix::HostMatrix> matrices;
        matrices.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            matrices.push_back(recv_matrix());
        }
        return matrices;
    }

    std::vector<ckks_matrix::HostMatrix> exchange_matrix_vector(
        const std::vector<ckks_matrix::HostMatrix>& local_matrices) {
        if (!enabled()) {
            return local_matrices;
        }
        if (is_alice()) {
            send_matrix_vector(local_matrices);
            return recv_matrix_vector();
        }
        std::vector<ckks_matrix::HostMatrix> peer = recv_matrix_vector();
        send_matrix_vector(local_matrices);
        return peer;
    }

    linear::MpcMatrixShares reconstruct_matrix_shares_for_validation(
        const linear::MpcMatrixShares& local_only,
        const char* label) {
        if (!enabled()) {
            return local_only;
        }
        // Transitional adapter: this gives the cleaned single-process operator
        // APIs their historical {p0,p1} view while the executable itself is run
        // in the BLB two-process shape. Replace this helper at each bridge with
        // P0/P1-specific send/decrypt/mask logic before using it as a secure
        // protocol implementation.
        const std::uint64_t before = comm_bytes();
        linear::MpcMatrixShares full;
        if (is_alice()) {
            full.p0 = local_only.p0;
            full.p1 = exchange_matrix(local_only.p0);
        } else {
            const ckks_matrix::HostMatrix peer = exchange_matrix(local_only.p1);
            full.p0 = peer;
            full.p1 = local_only.p1;
        }
        if (!config_.quiet) {
            std::cout << "[2PC] " << party_name(config_.party)
                      << " reconstructed validation shares for " << label
                      << ", wire_delta=" << (comm_bytes() - before)
                      << " bytes\n";
        }
        return full;
    }

    linear::MpcScoreShares reconstruct_score_shares_for_validation(
        const linear::MpcScoreShares& local_only,
        const char* label) {
        if (!enabled()) {
            return local_only;
        }
        const std::uint64_t before = comm_bytes();
        linear::MpcScoreShares full;
        if (is_alice()) {
            full.p0 = local_only.p0;
            full.p1 = exchange_matrix_vector(local_only.p0);
        } else {
            const std::vector<ckks_matrix::HostMatrix> peer =
                exchange_matrix_vector(local_only.p1);
            full.p0 = peer;
            full.p1 = local_only.p1;
        }
        if (!config_.quiet) {
            std::cout << "[2PC] " << party_name(config_.party)
                      << " reconstructed validation score shares for " << label
                      << ", wire_delta=" << (comm_bytes() - before)
                      << " bytes\n";
        }
        return full;
    }

private:
    static void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffU));
        }
    }

    static std::uint64_t read_u64(const std::vector<std::uint8_t>& in,
                                  std::size_t& offset) {
        if (in.size() - offset < 8) {
            throw std::runtime_error("batched SEAL payload is missing a length field");
        }
        std::uint64_t value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= static_cast<std::uint64_t>(in[offset++]) << (8 * i);
        }
        return value;
    }

    void require_io() const {
        if (!io_) {
            throw std::runtime_error("two-party runtime is not connected");
        }
    }

    TwoPartyConfig config_;
    std::unique_ptr<sci::NetIO> io_;
};

inline TwoPartyRuntime*& active_runtime_slot() {
    static TwoPartyRuntime* runtime = nullptr;
    return runtime;
}

inline TwoPartyRuntime* active_runtime() {
    return active_runtime_slot();
}

inline bool has_active_runtime() {
    return active_runtime() != nullptr && active_runtime()->enabled();
}

template <typename SealObject>
inline void sync_seal_object_from_alice(TwoPartyRuntime* runtime,
                                        const seal::SEALContext& context,
                                        SealObject& object) {
    if (!runtime) {
        return;
    }
    if (runtime->is_alice()) {
        runtime->send_seal_object(object);
    } else {
        object = runtime->recv_seal_object<SealObject>(context);
    }
}

template <typename SealObject>
inline void sync_seal_vector_from_alice(TwoPartyRuntime* runtime,
                                        const seal::SEALContext& context,
                                        std::vector<SealObject>& objects) {
    if (!runtime) {
        return;
    }
    if (runtime->is_alice()) {
        runtime->send_seal_vector(objects);
    } else {
        objects = runtime->recv_seal_vector<SealObject>(context);
    }
}

class ScopedActiveRuntime {
public:
    explicit ScopedActiveRuntime(TwoPartyRuntime* runtime)
        : previous_(active_runtime_slot()) {
        active_runtime_slot() = runtime;
    }

    ScopedActiveRuntime(const ScopedActiveRuntime&) = delete;
    ScopedActiveRuntime& operator=(const ScopedActiveRuntime&) = delete;

    ~ScopedActiveRuntime() {
        active_runtime_slot() = previous_;
    }

private:
    TwoPartyRuntime* previous_ = nullptr;
};

inline linear::MpcMatrixShares keep_local_matrix_share(
    const linear::MpcMatrixShares& full,
    PartyRole party) {
    const std::size_t rows = ckks_matrix::row_count(full.p0);
    const std::size_t cols = ckks_matrix::col_count(full.p0);
    linear::MpcMatrixShares local;
    local.p0.assign(rows, std::vector<double>(cols, 0.0));
    local.p1.assign(rows, std::vector<double>(cols, 0.0));
    if (party == PartyRole::kAlice || party == PartyRole::kStandalone) {
        local.p0 = full.p0;
    }
    if (party == PartyRole::kBob || party == PartyRole::kStandalone) {
        local.p1 = full.p1;
    }
    return local;
}

inline linear::MpcScoreShares keep_local_score_share(
    const linear::MpcScoreShares& full,
    PartyRole party) {
    linear::MpcScoreShares local;
    local.p0 = full.p0;
    local.p1 = full.p1;
    if (party == PartyRole::kAlice) {
        for (auto& matrix : local.p1) {
            for (auto& row : matrix) {
                std::fill(row.begin(), row.end(), 0.0);
            }
        }
    } else if (party == PartyRole::kBob) {
        for (auto& matrix : local.p0) {
            for (auto& row : matrix) {
                std::fill(row.begin(), row.end(), 0.0);
            }
        }
    }
    return local;
}

}  // namespace transformer_ckks::runtime
