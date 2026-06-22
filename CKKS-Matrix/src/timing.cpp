#include "timing.hpp"

#include <iomanip>
#include <iostream>

namespace ckks_matrix {

TimingReport* g_timingReport = nullptr;

TimingReport::TimingReport() : total_start(std::chrono::steady_clock::now()) {}

void TimingReport::add(std::string label, long long micros) {
    steps.push_back({std::move(label), micros});
}

void TimingReport::print_summary(size_t dim) const {
    const auto end = std::chrono::steady_clock::now();
    const long long total_micros = std::chrono::duration_cast<std::chrono::microseconds>(end - total_start).count();

    std::cout << "Timing summary for d=" << dim << ":" << std::endl;
    for (const auto& [label, micros] : steps) {
        std::cout << "  " << label << ": " << std::fixed << std::setprecision(3)
                  << static_cast<double>(micros) / 1000.0 << std::defaultfloat << " ms" << std::endl;
    }
    std::cout << "Total time for d=" << dim << ": " << std::fixed << std::setprecision(3)
              << static_cast<double>(total_micros) / 1000.0 << std::defaultfloat << " ms" << std::endl;
}

long long elapsed_micros(const std::chrono::steady_clock::time_point& start) {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

namespace {

void record_timing(const std::string& label, long long micros) {
    if (g_timingReport != nullptr)
        g_timingReport->add(label, micros);
}

}  // namespace

Timer::Timer(std::string label) : m_label(std::move(label)), m_start(std::chrono::steady_clock::now()) {}

Timer::~Timer() {
    const long long micros = elapsed_micros(m_start);
    std::cout << m_label << ": " << std::fixed << std::setprecision(3) << static_cast<double>(micros) / 1000.0
              << std::defaultfloat << " ms" << std::endl;
    record_timing(m_label, micros);
}

void print_accumulated_micros(const std::string& label, long long micros) {
    std::cout << label << ": " << std::fixed << std::setprecision(3) << static_cast<double>(micros) / 1000.0
              << std::defaultfloat << " ms" << std::endl;
    record_timing(label, micros);
}

}  // namespace ckks_matrix
