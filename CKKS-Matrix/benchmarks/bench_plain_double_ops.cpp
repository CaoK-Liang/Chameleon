#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
double hadamard_once(const double* lhs, const double* rhs, double* out, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        out[i] = lhs[i] * rhs[i];
    return out[count / 2] + out[count - 1];
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
double matmul_naive_once(const double* lhs, const double* rhs, double* out, std::size_t n) {
    std::fill(out, out + n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double* out_row = out + i * n;
        for (std::size_t k = 0; k < n; ++k) {
            const double lhs_value = lhs[i * n + k];
            const double* rhs_row = rhs + k * n;
            for (std::size_t j = 0; j < n; ++j)
                out_row[j] += lhs_value * rhs_row[j];
        }
    }
    return out[n / 2 * n + n / 2] + out[n * n - 1];
}

std::size_t parse_size_arg(const char* text, const char* name) {
    const std::string value(text);
    std::size_t consumed = 0;
    const unsigned long long parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed == 0)
        throw std::invalid_argument(std::string("invalid ") + name + ": " + value);
    return static_cast<std::size_t>(parsed);
}

double elapsed_seconds(std::chrono::steady_clock::time_point start,
                       std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

void fill_inputs(std::vector<double>& lhs, std::vector<double>& rhs, std::size_t n) {
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            const std::size_t index = row * n + col;
            lhs[index] = static_cast<double>((row * 131 + col * 17) % 1009) / 1009.0 - 0.5;
            rhs[index] = static_cast<double>((row * 19 + col * 43) % 997) / 997.0 - 0.5;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::size_t n = argc >= 2 ? parse_size_arg(argv[1], "matrix dimension") : 1024;
        const std::size_t repetitions = argc >= 3 ? parse_size_arg(argv[2], "repetition count") : 100;
        const std::size_t element_count = n * n;

        std::vector<double> lhs(element_count);
        std::vector<double> rhs(element_count);
        std::vector<double> out(element_count, 0.0);
        fill_inputs(lhs, rhs, n);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Plain double benchmark, single thread, naive loops" << std::endl;
        std::cout << "n=" << n << ", repetitions=" << repetitions
                  << ", elements=" << element_count << std::endl;

        volatile double checksum = 0.0;

        const auto hadamard_start = std::chrono::steady_clock::now();
        for (std::size_t rep = 0; rep < repetitions; ++rep)
            checksum += hadamard_once(lhs.data(), rhs.data(), out.data(), element_count);
        const auto hadamard_end = std::chrono::steady_clock::now();

        const double hadamard_total = elapsed_seconds(hadamard_start, hadamard_end);
        const double hadamard_avg = hadamard_total / static_cast<double>(repetitions);
        const double hadamard_gops =
            static_cast<double>(element_count) / hadamard_avg / 1.0e9;

        const auto matmul_start = std::chrono::steady_clock::now();
        for (std::size_t rep = 0; rep < repetitions; ++rep)
            checksum += matmul_naive_once(lhs.data(), rhs.data(), out.data(), n);
        const auto matmul_end = std::chrono::steady_clock::now();

        const double matmul_total = elapsed_seconds(matmul_start, matmul_end);
        const double matmul_avg = matmul_total / static_cast<double>(repetitions);
        const double matmul_gflops =
            (2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n)) /
            matmul_avg / 1.0e9;

        std::cout << "hadamard_total_s=" << hadamard_total
                  << ", hadamard_avg_ms=" << hadamard_avg * 1000.0
                  << ", hadamard_gops=" << hadamard_gops << std::endl;
        std::cout << "matmul_total_s=" << matmul_total
                  << ", matmul_avg_ms=" << matmul_avg * 1000.0
                  << ", matmul_gflops=" << matmul_gflops << std::endl;
        std::cout << "matmul_over_hadamard_avg_ratio=" << matmul_avg / hadamard_avg
                  << std::endl;
        std::cout << "checksum=" << checksum << std::endl;
    }
    catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
