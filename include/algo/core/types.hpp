// Core vocabulary shared by every module.
//
// Prices are integers in ticks. Exchanges quote on a tick grid, and integer
// prices make price levels exact map keys (no 100.1 != 100.1000000001 bugs).
// Convert to a decimal price only at the edges (display, P&L in currency).
#pragma once
#include <cstdint>
#include <limits>
#include <string>

namespace algo {

using Price = std::int64_t;      // ticks
using Qty = std::int64_t;        // shares / contracts
using OrderId = std::uint64_t;
using Timestamp = std::int64_t;  // nanoseconds since an arbitrary epoch

enum class Side : std::uint8_t { Buy = 0, Sell = 1 };

inline constexpr Side opposite(Side s) { return s == Side::Buy ? Side::Sell : Side::Buy; }
inline constexpr int sign(Side s) { return s == Side::Buy ? +1 : -1; }
inline const char* to_string(Side s) { return s == Side::Buy ? "BUY" : "SELL"; }

enum class OrdType : std::uint8_t { Limit, Market };

// Time in force.
//   GTC  rests until filled or cancelled
//   IOC  fills what it can now, cancels the rest
//   FOK  fills completely now or not at all
enum class TIF : std::uint8_t { GTC, IOC, FOK };

inline constexpr Price kNoPrice = std::numeric_limits<Price>::min();

// Tick grid: converts between integer ticks and decimal prices.
struct TickGrid {
    double tick = 0.01;
    Price to_ticks(double px) const { return static_cast<Price>(px / tick + (px >= 0 ? 0.5 : -0.5)); }
    double to_price(Price t) const { return static_cast<double>(t) * tick; }
};

}  // namespace algo
