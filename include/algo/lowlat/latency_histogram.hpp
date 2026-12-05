// Log-linear latency histogram (the HdrHistogram idea, much simplified).
//
// Latency is reported as percentiles -- p50, p99, p99.9, max -- never as a
// mean: a trading system is judged by its tail. Storing every sample is too
// slow and too big, so values are bucketed: each power of two is split into
// 2^precision linear sub-buckets, giving a bounded relative error
// (precision 7 -> 128 sub-buckets -> under 0.8%) at any magnitude, with O(1)
// record and a fixed footprint.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace algo {

class LatencyHistogram {
public:
    explicit LatencyHistogram(int precision_bits = 7) : p_(precision_bits), sub_(1u << precision_bits) {
        counts_.assign(static_cast<std::size_t>(64 - p_ + 1) * sub_, 0);
    }

    void record(std::uint64_t v) {
        ++counts_[index(v)];
        ++n_;
        max_ = std::max(max_, v);
        min_ = std::min(min_, v);
        sum_ += static_cast<double>(v);
    }

    std::uint64_t count() const { return n_; }
    std::uint64_t max() const { return n_ ? max_ : 0; }
    std::uint64_t min() const { return n_ ? min_ : 0; }
    double mean() const { return n_ ? sum_ / static_cast<double>(n_) : 0.0; }

    // Smallest bucket upper value v such that at least q of samples are <= v.
    std::uint64_t percentile(double q) const {
        if (!n_) return 0;
        const auto target = static_cast<std::uint64_t>(q * static_cast<double>(n_) + 0.5);
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < counts_.size(); ++i) {
            acc += counts_[i];
            if (acc >= std::max<std::uint64_t>(target, 1)) return std::min(upper(i), max_);
        }
        return max_;
    }

    std::string summary(const char* unit = "ns") const {
        char b[256];
        std::snprintf(b, sizeof b, "n=%llu  p50=%llu  p90=%llu  p99=%llu  p99.9=%llu  max=%llu %s",
                      (unsigned long long)n_, (unsigned long long)percentile(0.50),
                      (unsigned long long)percentile(0.90), (unsigned long long)percentile(0.99),
                      (unsigned long long)percentile(0.999), (unsigned long long)max(), unit);
        return b;
    }

private:
    // Values below 2^p map 1:1; above, bucket = (exponent, top p bits).
    std::size_t index(std::uint64_t v) const {
        if (v < sub_) return static_cast<std::size_t>(v);
        const int msb = 63 - std::countl_zero(v);        // >= p
        const int shift = msb - p_;                      // drop all but the top p+1 bits
        const std::uint64_t mant = (v >> shift) - sub_;  // in [0, sub_)
        return static_cast<std::size_t>(shift + 1) * sub_ + static_cast<std::size_t>(mant);
    }
    std::uint64_t upper(std::size_t i) const {
        if (i < sub_) return i;
        const std::size_t shift = i / sub_ - 1;
        const std::uint64_t mant = i % sub_;
        return (((sub_ + mant) + 1) << shift) - 1;
    }

    int p_;
    std::uint64_t sub_;
    std::vector<std::uint64_t> counts_;
    std::uint64_t n_ = 0, max_ = 0, min_ = UINT64_MAX;
    double sum_ = 0;
};

}  // namespace algo
