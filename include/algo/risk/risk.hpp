// Risk controls for an automated trading system.
//
//   PreTradeRisk   checks every order BEFORE it leaves: fat-finger size and
//                  notional caps, price collar around a reference price,
//                  position and gross-exposure limits counting open orders
//                  (worst case: everything fills), a message-rate throttle and a
//                  kill switch. These mirror SEC Rule 15c3-5 (Market Access
//                  Rule) and MiFID II RTS 6 Art. 15/17 expectations; Knight
//                  Capital (2012) lost $440m in 45 minutes without them.
//   PositionKeeper FIFO lot accounting: realised and unrealised P&L, average
//                  price, for long/short and flips.
//   var/es         historical, parametric (normal) and Cornish-Fisher VaR and
//                  expected shortfall; EWMA volatility.
//   DrawdownGuard  halts trading when P&L falls a set amount below its peak.
#pragma once
#include <cmath>
#include <deque>
#include <string>
#include <unordered_map>

#include "algo/core/rng.hpp"
#include "algo/core/types.hpp"
#include "algo/stats/regression.hpp"

namespace algo::risk {

enum class Check : std::uint8_t {
    Ok, KillSwitch, MaxOrderQty, MaxNotional, PriceCollar, MaxPosition, MaxGross, Throttle, BadOrder
};
inline const char* to_string(Check c) {
    switch (c) {
        case Check::Ok: return "OK";
        case Check::KillSwitch: return "KILL_SWITCH";
        case Check::MaxOrderQty: return "MAX_ORDER_QTY";
        case Check::MaxNotional: return "MAX_NOTIONAL";
        case Check::PriceCollar: return "PRICE_COLLAR";
        case Check::MaxPosition: return "MAX_POSITION";
        case Check::MaxGross: return "MAX_GROSS";
        case Check::Throttle: return "THROTTLE";
        case Check::BadOrder: return "BAD_ORDER";
    }
    return "?";
}

struct Limits {
    Qty max_order_qty = 10'000;
    double max_order_notional = 1e6;
    double collar_bps = 500;       // limit price must be within +/- collar of reference
    Qty max_position = 50'000;     // per symbol, absolute, including open orders
    double max_gross = 5e6;        // sum |position + open| * px over symbols
    int max_msgs = 100;            // per window
    Timestamp window_ns = 1'000'000'000;
};

class PreTradeRisk {
public:
    explicit PreTradeRisk(Limits l = {}) : lim_(l) {}

    struct Sym {
        Qty pos = 0, open_buy = 0, open_sell = 0;
        double ref_px = 0;
    };

    void set_reference(const std::string& sym, double px) { s_[sym].ref_px = px; }
    void kill() { killed_ = true; }
    void reset_kill() { killed_ = false; }
    bool killed() const { return killed_; }

    // Validate a new order. On Ok the order is counted as open (and toward the throttle).
    Check check_new(const std::string& sym, Side side, Qty qty, double px, Timestamp now) {
        if (killed_) return Check::KillSwitch;
        if (qty <= 0 || px <= 0) return Check::BadOrder;
        if (qty > lim_.max_order_qty) return Check::MaxOrderQty;
        if (qty * px > lim_.max_order_notional) return Check::MaxNotional;
        Sym& s = s_[sym];
        if (s.ref_px > 0 && std::abs(px / s.ref_px - 1.0) * 1e4 > lim_.collar_bps) return Check::PriceCollar;
        // worst case position if every open order on this side fills
        const Qty worst = side == Side::Buy ? s.pos + s.open_buy + qty : s.pos - s.open_sell - qty;
        if (std::abs(worst) > lim_.max_position) return Check::MaxPosition;
        if (gross_with(sym, side, qty, px) > lim_.max_gross) return Check::MaxGross;
        while (!msgs_.empty() && msgs_.front() <= now - lim_.window_ns) msgs_.pop_front();
        if (static_cast<int>(msgs_.size()) >= lim_.max_msgs) return Check::Throttle;
        msgs_.push_back(now);
        (side == Side::Buy ? s.open_buy : s.open_sell) += qty;
        return Check::Ok;
    }
    // Lifecycle updates.
    void on_fill(const std::string& sym, Side side, Qty qty) {
        Sym& s = s_[sym];
        (side == Side::Buy ? s.open_buy : s.open_sell) -= qty;
        s.pos += sign(side) * qty;
    }
    void on_cancel(const std::string& sym, Side side, Qty qty) {
        (side == Side::Buy ? s_[sym].open_buy : s_[sym].open_sell) -= qty;
    }
    const Sym& sym(const std::string& s) { return s_[s]; }

private:
    double gross_with(const std::string& sym, Side side, Qty qty, double px) const {
        double g = 0;
        for (auto& [k, s] : s_) {
            const double ref = k == sym ? px : s.ref_px;
            Qty worst = std::max(std::abs(s.pos + s.open_buy), std::abs(s.pos - s.open_sell));
            if (k == sym) {
                const Qty w2 = side == Side::Buy ? std::abs(s.pos + s.open_buy + qty) : std::abs(s.pos - s.open_sell - qty);
                worst = std::max(worst, w2);
            }
            g += static_cast<double>(worst) * ref;
        }
        if (!s_.count(sym)) g += static_cast<double>(qty) * px;
        return g;
    }
    Limits lim_;
    std::unordered_map<std::string, Sym> s_;
    std::deque<Timestamp> msgs_;
    bool killed_ = false;
};

// FIFO lot accounting for one instrument.
class PositionKeeper {
public:
    void fill(Side side, Qty qty, double px, double fee = 0.0) {
        fees_ += fee;
        Qty q = sign(side) * qty;
        // close against opposite lots first (FIFO)
        while (q != 0 && !lots_.empty() && ((lots_.front().qty > 0) != (q > 0))) {
            Lot& l = lots_.front();
            const Qty m = std::min(std::abs(q), std::abs(l.qty));
            const int dir = l.qty > 0 ? 1 : -1;
            realized_ += static_cast<double>(m) * (px - l.px) * dir;
            l.qty -= dir * m;
            q += dir * m;
            if (l.qty == 0) lots_.pop_front();
        }
        if (q != 0) lots_.push_back({q, px});
    }
    Qty position() const {
        Qty p = 0;
        for (auto& l : lots_) p += l.qty;
        return p;
    }
    double avg_price() const {
        double n = 0;
        Qty p = 0;
        for (auto& l : lots_) { n += static_cast<double>(l.qty) * l.px; p += l.qty; }
        return p ? n / static_cast<double>(p) : 0.0;
    }
    double realized() const { return realized_; }
    double unrealized(double mark) const {
        double u = 0;
        for (auto& l : lots_) u += static_cast<double>(l.qty) * (mark - l.px);
        return u;
    }
    double total(double mark) const { return realized_ + unrealized(mark) - fees_; }
    double fees() const { return fees_; }

private:
    struct Lot { Qty qty; double px; };
    std::deque<Lot> lots_;
    double realized_ = 0, fees_ = 0;
};

// ---- VaR / ES on P&L or returns (losses positive)
inline double var_historical(const Vec& pnl, double conf = 0.99) { return -quantile(pnl, 1 - conf); }
inline double es_historical(const Vec& pnl, double conf = 0.99) {
    const double v = var_historical(pnl, conf);
    double s = 0;
    int k = 0;
    for (double x : pnl) if (-x >= v) { s += -x; ++k; }
    return k ? s / k : v;
}
inline double var_normal(double mu, double sd, double conf = 0.99) { return -(mu + sd * norm_inv(1 - conf)); }
inline double es_normal(double mu, double sd, double conf = 0.99) {
    const double z = norm_inv(1 - conf);
    return -mu + sd * norm_pdf(z) / (1 - conf);
}
// Cornish-Fisher adjusted quantile with skew s and excess kurtosis k.
inline double var_cornish_fisher(double mu, double sd, double s, double k_excess, double conf = 0.99) {
    const double z = norm_inv(1 - conf);
    const double zc = z + (z * z - 1) * s / 6 + (z * z * z - 3 * z) * k_excess / 24 - (2 * z * z * z - 5 * z) * s * s / 36;
    return -(mu + sd * zc);
}

class DrawdownGuard {
public:
    explicit DrawdownGuard(double max_dd) : max_dd_(max_dd) {}
    // Returns true while trading is allowed.
    bool update(double pnl) {
        peak_ = std::max(peak_, pnl);
        if (peak_ - pnl > max_dd_) tripped_ = true;
        return !tripped_;
    }
    bool tripped() const { return tripped_; }

private:
    double max_dd_, peak_ = 0;
    bool tripped_ = false;
};

}  // namespace algo::risk
