// Market making inside the simulated limit order book.
//
// The market maker posts a bid and an ask in the SAME book the background
// zero-intelligence flow trades in, so fills come from real queue position
// and real adverse selection, not from a fill-probability formula.
//
// Quoting rules:
//   Symmetric       quote +/- half_spread ticks around the mid, ignore inventory
//   AvellanedaStoikov (Avellaneda & Stoikov 2008):
//       reservation price r = s - q gamma sigma^2 tau
//       total spread      d = gamma sigma^2 tau + (2/gamma) ln(1 + gamma/k)
//       bid = r - d/2, ask = r + d/2
//     with s the mid, q inventory in lots, sigma the mid volatility in
//     ticks/sqrt(second), tau a fixed horizon (the stationary form most desks
//     use), and k the decay of fill intensity with distance from the mid.
// Both keep quotes post-only (never cross), stop quoting the side that would
// breach max_inventory, and re-quote every requote_s seconds (a crude latency
// model: between re-quotes the quotes are stale and can be picked off).
#pragma once
#include <cmath>
#include <vector>

#include "algo/sim/zi_market.hpp"
#include "algo/stats/regression.hpp"

namespace algo::strat {

struct MmConfig {
    enum class Mode { Symmetric, AvellanedaStoikov } mode = Mode::AvellanedaStoikov;
    double half_spread = 2;    // ticks (symmetric mode)
    double gamma = 0.05;       // risk aversion, per tick of P&L... (AS)
    double sigma = 0.6;        // mid vol, ticks / sqrt(s)
    double k = 0.5;            // fill intensity decay, 1/tick
    double tau = 60;           // horizon, seconds
    Qty lot = 100;             // quote size
    int max_inventory = 10;    // lots
    double requote_s = 0.5;
    double duration_s = 3600;
    double sample_s = 1.0;     // P&L / inventory sampling
    std::uint32_t owner = 77;
};

struct MmResult {
    Vec pnl, inventory, mid;  // sampled every sample_s
    std::int64_t buys = 0, sells = 0;  // fills, in lots
    double final_pnl = 0, spread_capture = 0;  // spread capture = sum over fills of |fill - mid at fill|
    double inv_std() const { return stdev(inventory); }
};

class MarketMaker {
public:
    MarketMaker(sim::ZiMarket& m, MmConfig c) : mkt_(m), cfg_(c) {}

    MmResult run() {
        MmResult res;
        double next_q = mkt_.t, next_s = mkt_.t;
        const double t_end = mkt_.t + cfg_.duration_s;
        while (mkt_.t < t_end) {
            if (mkt_.t >= next_q) {
                requote();
                next_q = mkt_.t + cfg_.requote_s;
            }
            mkt_.step();
            absorb_fills(mkt_.events, res);
            if (mkt_.t >= next_s) {
                const double mid = mkt_.book.mid().value_or(last_mid_);
                last_mid_ = mid;
                res.pnl.push_back(cash_ + static_cast<double>(inv_) * mid);
                res.inventory.push_back(static_cast<double>(inv_) / static_cast<double>(cfg_.lot));
                res.mid.push_back(mid);
                next_s += cfg_.sample_s;
            }
        }
        res.final_pnl = res.pnl.empty() ? 0 : res.pnl.back();
        return res;
    }

    // Quote prices (ticks) for the current state; exposed for tests.
    std::pair<double, double> quotes(double mid, double inv_lots) const {
        if (cfg_.mode == MmConfig::Mode::Symmetric) return {mid - cfg_.half_spread, mid + cfg_.half_spread};
        const double r = mid - inv_lots * cfg_.gamma * cfg_.sigma * cfg_.sigma * cfg_.tau;
        const double d = cfg_.gamma * cfg_.sigma * cfg_.sigma * cfg_.tau + (2.0 / cfg_.gamma) * std::log1p(cfg_.gamma / cfg_.k);
        return {r - d / 2, r + d / 2};
    }

private:
    void requote() {
        const auto bb = mkt_.book.best_bid(), ba = mkt_.book.best_ask();
        if (!bb || !ba) return;
        const double mid = 0.5 * static_cast<double>(*bb + *ba);
        last_mid_ = mid;
        const double q = static_cast<double>(inv_) / static_cast<double>(cfg_.lot);
        auto [b, a] = quotes(mid, q);
        Price bid = static_cast<Price>(std::floor(b)), ask = static_cast<Price>(std::ceil(a));
        bid = std::min(bid, *ba - 1);  // post-only
        ask = std::max(ask, *bb + 1);
        const bool can_buy = q < cfg_.max_inventory, can_sell = q > -cfg_.max_inventory;
        place(bid_id_, Side::Buy, can_buy ? bid : 0);
        place(ask_id_, Side::Sell, can_sell ? ask : 0);
    }
    // Keep the resting order if already at the right price (keeps queue priority).
    void place(OrderId& id, Side s, Price px) {
        const Order* o = id ? mkt_.book.find(id) : nullptr;
        if (o && o->price == px && px > 0) return;
        if (o) mkt_.cancel(id);
        id = 0;
        if (px <= 0) return;
        const OrderId nid = mkt_.next_id();
        NewOrder n{nid, s, OrdType::Limit, TIF::GTC, px, cfg_.lot, cfg_.owner, true, 0};
        const auto r = mkt_.submit(n);
        if (r.status == Status::Resting) id = nid;
    }
    void absorb_fills(const BookEvents& ev, MmResult& res) {
        for (const auto& t : ev.trades) {
            if (t.maker_owner != cfg_.owner) continue;
            const Side my = opposite(t.taker_side);
            const double px = static_cast<double>(t.price);
            if (my == Side::Buy) { inv_ += t.qty; cash_ -= px * static_cast<double>(t.qty); res.buys += t.qty / cfg_.lot; }
            else { inv_ -= t.qty; cash_ += px * static_cast<double>(t.qty); res.sells += t.qty / cfg_.lot; }
            res.spread_capture += std::abs(px - last_mid_) * static_cast<double>(t.qty);
            if (t.maker_done) {
                if (t.maker == bid_id_) bid_id_ = 0;
                if (t.maker == ask_id_) ask_id_ = 0;
            }
        }
    }

    sim::ZiMarket& mkt_;
    MmConfig cfg_;
    OrderId bid_id_ = 0, ask_id_ = 0;
    Qty inv_ = 0;
    double cash_ = 0, last_mid_ = 0;
};

}  // namespace algo::strat
