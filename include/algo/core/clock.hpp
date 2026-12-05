// Timing for latency measurement.
//
// Two clocks:
//   now_ns()   steady_clock in nanoseconds: portable, ~20-30 ns per call.
//   rdtsc()    the CPU time-stamp counter: ~7 ns per call on x86, counts
//              reference cycles. Convert with TscClock::calibrate().
// Production HFT systems timestamp with rdtsc (or rdtscp, which waits for
// earlier instructions to retire) and convert to wall time offline; NIC
// hardware timestamps are used for wire-to-wire latency.
#pragma once
#include <chrono>
#include <cstdint>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <x86intrin.h>
#define ALGO_HAS_RDTSC 1
#endif

namespace algo {

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline std::uint64_t rdtsc() {
#ifdef ALGO_HAS_RDTSC
    return __rdtsc();
#else
    return static_cast<std::uint64_t>(now_ns());
#endif
}

// Ticks-per-nanosecond estimate for the TSC.
struct TscClock {
    double ticks_per_ns = 1.0;
    void calibrate(int ms = 50) {
        const auto t0 = now_ns();
        const auto c0 = rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        const auto t1 = now_ns();
        const auto c1 = rdtsc();
        ticks_per_ns = static_cast<double>(c1 - c0) / static_cast<double>(t1 - t0);
    }
    double to_ns(std::uint64_t ticks) const { return static_cast<double>(ticks) / ticks_per_ns; }
};

// Stop compiler from optimising away a benchmarked value.
template <class T>
inline void do_not_optimize(T const& v) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(v) : "memory");
#else
    static volatile const T* sink;
    sink = &v;
#endif
}

}  // namespace algo
