#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ckks_matrix {

struct TimingReport {
    TimingReport();

    void add(std::string label, long long micros);
    void print_summary(size_t dim) const;

    std::vector<std::pair<std::string, long long>> steps;
    std::chrono::steady_clock::time_point total_start;
};

extern TimingReport* g_timingReport;

long long elapsed_micros(const std::chrono::steady_clock::time_point& start);
void print_accumulated_micros(const std::string& label, long long micros);

class Timer {
public:
    explicit Timer(std::string label);
    ~Timer();

private:
    std::string m_label;
    std::chrono::steady_clock::time_point m_start;
};

}  // namespace ckks_matrix
