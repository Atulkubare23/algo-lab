// Event-driven bar backtester (multi-asset).
//
// The loop, once per bar t:
//   1. fill orders placed at the end of bar t-1 using bar t's prices
//      (market -> t's open; limit/stop -> if t's range reaches them, with
//      gap handling: a buy limit fills at min(open, limit));
//   2. mark the portfolio to bar t's close and record equity;
//   3. call strategy.on_bar(ctx): it sees data up to and including bar t
//      and can only place orders, which execute at bar t+1 or later.
// Step order is the whole point: a strategy cannot trade at a price it used
// to make the decision, which removes the most common backtest bug
// (look-ahead). A test plants a "cheating" strategy to prove it.
//
// Costs: per-share and bps commission (with a minimum), half-spread +
// slippage in bps against the trader, and an optional square-root impact
// term (bps = k * daily_vol * sqrt(shares / bar_volume)). Short positions
// pay an annual borrow fee; cash earns an annual rate.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "algo/sim/processes.hpp"

namespace algo::bt {

using sim::Bar;

enum class OType { Market, Limit, Stop, MarketOnClose };

struct Order {
    int id = 0;
    int asset = 0;
    double qty = 0;  // signed shares: + buy, - sell
    OType type = OType::Market;
    double price = 0;  // limit or stop price
    bool gtc = false;  // otherwise expires after one bar
    std::string tag;
};

struct Fill {
    int order_id = 0, asset = 0;
    std::size_t bar = 0;
    double qty = 0, price = 0, cost = 0;  // cost = commission + fees in currency
    std::string tag;
};

struct CostModel {
    double commission_per_share = 0.0;
    double commission_bps = 0.0;
    double min_commission = 0.0;
    double half_spread_bps = 0.0;
    double slippage_bps = 0.0;
    double impact_k = 0.0;          // square-root impact coefficient
    double borrow_bps_annual = 0.0; // on short market value
    double cash_rate_annual = 0.0;
    double bars_per_year = 252;
};

struct Position {
    double qty = 0, avg_cost = 0, realized = 0;
};

class Portfolio {
public:
    explicit Portfolio(std::size_t n_assets = 1, double cash = 1e6) : cash(cash), pos(n_assets) {}
    double cash;
    std::vector<Position> pos;

    // Average-cost accounting: realised P&L when a trade reduces |position|.
    void apply(int a, double qty, double px, double fee) {
        Position& p = pos[a];
        cash -= qty * px + fee;
        if (p.qty == 0 || (p.qty > 0) == (qty > 0)) {
            const double nq = p.qty + qty;
            p.avg_cost = (p.avg_cost * p.qty + px * qty) / nq;
            p.qty = nq;
        } else {
            const double close = std::min(std::abs(qty), std::abs(p.qty));
            p.realized += close * (px - p.avg_cost) * (p.qty > 0 ? 1 : -1);
            const double nq = p.qty + qty;
            if (std::abs(nq) < 1e-12) { p.qty = 0; p.avg_cost = 0; }
            else if ((nq > 0) != (p.qty > 0)) { p.qty = nq; p.avg_cost = px; }  // flipped
            else p.qty = nq;
        }
    }
    double market_value(const std::vector<double>& px) const {
        double v = 0;
        for (std::size_t i = 0; i < pos.size(); ++i) v += pos[i].qty * px[i];
        return v;
    }
    double gross(const std::vector<double>& px) const {
        double v = 0;
        for (std::size_t i = 0; i < pos.size(); ++i) v += std::abs(pos[i].qty * px[i]);
        return v;
    }
    double equity(const std::vector<double>& px) const { return cash + market_value(px); }
};

class Engine;

// What a strategy sees and can do.
class Context {
public:
    Context(Engine& e) : e_(e) {}
    std::size_t bar() const;
    std::size_t n_assets() const;
    const Bar& bar_of(int asset, std::size_t lag = 0) const;  // lag 0 = current bar
    double close(int asset, std::size_t lag = 0) const { return bar_of(asset, lag).close; }
    std::vector<double> closes(int asset, std::size_t n) const;  // last n closes, oldest first
    double position(int asset) const;
    double equity() const;
    double cash() const;
    int order(int asset, double qty, OType type = OType::Market, double price = 0, bool gtc = false,
              std::string tag = {});
    void cancel_all();
    // Trade to a target number of shares / fraction of equity (market orders).
    void target_shares(int asset, double shares, double min_trade = 1.0);
    void target_weight(int asset, double w, double min_trade = 1.0);

private:
    Engine& e_;
};

class Strategy {
public:
    virtual ~Strategy() = default;
    virtual void on_start(Context&) {}
    virtual void on_bar(Context&) = 0;
    virtual void on_fill(Context&, const Fill&) {}
};

struct Result {
    std::vector<double> equity;   // marked at each close
    std::vector<double> returns;  // simple, per bar
    std::vector<Fill> fills;
    std::vector<double> gross_exposure;
    double total_costs = 0;      // commissions + price paid away versus the reference price
    double traded_notional = 0;
    double annual_turnover = 0;  // one-way: traded notional / average equity / years / 2
};

class Engine {
public:
    Engine(std::vector<std::vector<Bar>> data, double cash = 1e6, CostModel costs = {})
        : data_(std::move(data)), costs_(costs), pf_(data_.size(), cash), initial_cash_(cash) {}

    Result run(Strategy& s) {
        Context ctx(*this);
        Result res;
        const std::size_t n = data_[0].size();
        s.on_start(ctx);
        for (t_ = 0; t_ < n; ++t_) {
            // 1. execute pending orders at this bar
            if (t_ > 0) execute_pending(s, ctx, res);
            // 2. accrue financing over the bar, mark to close
            std::vector<double> px(data_.size());
            for (std::size_t a = 0; a < data_.size(); ++a) px[a] = data_[a][t_].close;
            if (t_ > 0) accrue(px);
            const double eq = pf_.equity(px);
            res.equity.push_back(eq);
            res.gross_exposure.push_back(pf_.gross(px));
            // 3. strategy decides on data up to bar t
            s.on_bar(ctx);
            // market-on-close orders placed now fill at this bar's close
            execute_moc(s, ctx, res);
        }
        for (std::size_t i = 1; i < res.equity.size(); ++i)
            res.returns.push_back(res.equity[i] / res.equity[i - 1] - 1.0);
        double avg_eq = 0;
        for (double e : res.equity) avg_eq += e / static_cast<double>(res.equity.size());
        res.annual_turnover = res.traded_notional / avg_eq / (static_cast<double>(n) / costs_.bars_per_year) / 2.0;
        return res;
    }

    // ---- used by Context
    std::size_t t() const { return t_; }
    const std::vector<std::vector<Bar>>& data() const { return data_; }
    Portfolio& portfolio() { return pf_; }
    std::vector<Order>& pending() { return pending_; }
    int next_id() { return ++oid_; }
    double mark_equity() const {
        double e = pf_.cash;
        for (std::size_t a = 0; a < data_.size(); ++a) e += pf_.pos[a].qty * data_[a][t_].close;
        return e;
    }
    const CostModel& costs() const { return costs_; }

private:
    double exec_price(const Order& o, double ref, const Bar& b) const {
        double bps = costs_.half_spread_bps + costs_.slippage_bps;
        if (costs_.impact_k > 0 && b.volume > 0) {
            const double vol = std::log(b.high / b.low) / 2.0;  // crude daily vol proxy (Parkinson-ish)
            bps += 1e4 * costs_.impact_k * vol * std::sqrt(std::abs(o.qty) / b.volume);
        }
        return ref * (1.0 + (o.qty > 0 ? 1 : -1) * bps * 1e-4);
    }
    double fee(double qty, double px) const {
        const double c = std::abs(qty) * costs_.commission_per_share + std::abs(qty * px) * costs_.commission_bps * 1e-4;
        return std::max(c, qty != 0 ? costs_.min_commission : 0.0);
    }
    void do_fill(Strategy& s, Context& ctx, Result& res, const Order& o, double ref) {
        const Bar& b = data_[o.asset][t_];
        const double px = exec_price(o, ref, b);
        const double f = fee(o.qty, px);
        pf_.apply(o.asset, o.qty, px, f);
        Fill fl{o.id, o.asset, t_, o.qty, px, f, o.tag};
        res.fills.push_back(fl);
        res.total_costs += f + std::abs(o.qty) * std::abs(px - ref);
        res.traded_notional += std::abs(o.qty * px);
        s.on_fill(ctx, fl);
    }
    void execute_pending(Strategy& s, Context& ctx, Result& res) {
        std::vector<Order> keep;
        auto orders = std::move(pending_);
        pending_.clear();
        for (const Order& o : orders) {
            if (o.type == OType::MarketOnClose) continue;  // handled same bar
            const Bar& b = data_[o.asset][t_];
            bool filled = false;
            double ref = 0;
            switch (o.type) {
                case OType::Market: ref = b.open; filled = true; break;
                case OType::Limit:
                    if (o.qty > 0 && b.low <= o.price) { ref = std::min(b.open, o.price); filled = true; }
                    if (o.qty < 0 && b.high >= o.price) { ref = std::max(b.open, o.price); filled = true; }
                    break;
                case OType::Stop:
                    if (o.qty > 0 && b.high >= o.price) { ref = std::max(b.open, o.price); filled = true; }
                    if (o.qty < 0 && b.low <= o.price) { ref = std::min(b.open, o.price); filled = true; }
                    break;
                default: break;
            }
            if (filled) {
                Order fo = o;
                if (o.type == OType::Limit) {  // limit fills get no slippage beyond the limit
                    const double px = ref;
                    const double f = fee(o.qty, px);
                    pf_.apply(o.asset, o.qty, px, f);
                    Fill fl{o.id, o.asset, t_, o.qty, px, f, o.tag};
                    res.fills.push_back(fl);
                    res.total_costs += f;
                    res.traded_notional += std::abs(o.qty * px);
                    s.on_fill(ctx, fl);
                } else {
                    do_fill(s, ctx, res, fo, ref);
                }
            } else if (o.gtc) {
                keep.push_back(o);
            }
        }
        for (auto& o : pending_) keep.push_back(o);  // orders placed inside on_fill
        pending_ = std::move(keep);
    }
    void execute_moc(Strategy& s, Context& ctx, Result& res) {
        std::vector<Order> rest;
        auto orders = std::move(pending_);
        pending_.clear();
        for (const Order& o : orders) {
            if (o.type == OType::MarketOnClose) do_fill(s, ctx, res, o, data_[o.asset][t_].close);
            else rest.push_back(o);
        }
        for (auto& o : pending_) rest.push_back(o);
        pending_ = std::move(rest);
    }
    void accrue(const std::vector<double>& px) {
        const double dt = 1.0 / costs_.bars_per_year;
        pf_.cash += pf_.cash * costs_.cash_rate_annual * dt;
        if (costs_.borrow_bps_annual > 0)
            for (std::size_t a = 0; a < px.size(); ++a)
                if (pf_.pos[a].qty < 0) pf_.cash -= std::abs(pf_.pos[a].qty * px[a]) * costs_.borrow_bps_annual * 1e-4 * dt;
    }

    std::vector<std::vector<Bar>> data_;
    CostModel costs_;
    Portfolio pf_;
    double initial_cash_;
    std::vector<Order> pending_;
    std::size_t t_ = 0;
    int oid_ = 0;
};

// ---- Context implementation
inline std::size_t Context::bar() const { return e_.t(); }
inline std::size_t Context::n_assets() const { return e_.data().size(); }
inline const Bar& Context::bar_of(int asset, std::size_t lag) const {
    const std::size_t t = e_.t();
    return e_.data()[asset][t >= lag ? t - lag : 0];
}
inline std::vector<double> Context::closes(int asset, std::size_t n) const {
    const std::size_t t = e_.t();
    const std::size_t start = t + 1 >= n ? t + 1 - n : 0;
    std::vector<double> v;
    for (std::size_t i = start; i <= t; ++i) v.push_back(e_.data()[asset][i].close);
    return v;
}
inline double Context::position(int asset) const {
    double q = e_.portfolio().pos[asset].qty;
    return q;
}
inline double Context::equity() const { return e_.mark_equity(); }
inline double Context::cash() const { return e_.portfolio().cash; }
inline int Context::order(int asset, double qty, OType type, double price, bool gtc, std::string tag) {
    if (qty == 0) return 0;
    const int id = e_.next_id();
    e_.pending().push_back({id, asset, qty, type, price, gtc, std::move(tag)});
    return id;
}
inline void Context::cancel_all() { e_.pending().clear(); }
inline void Context::target_shares(int asset, double shares, double min_trade) {
    // net out pending market orders for this asset so repeated calls don't stack
    auto& p = e_.pending();
    p.erase(std::remove_if(p.begin(), p.end(),
                           [&](const Order& o) { return o.asset == asset && o.type == OType::Market; }),
            p.end());
    const double d = shares - position(asset);
    if (std::abs(d) >= min_trade) order(asset, d, OType::Market);
}
inline void Context::target_weight(int asset, double w, double min_trade) {
    const double px = close(asset);
    target_shares(asset, std::round(w * equity() / px), min_trade);
}

}  // namespace algo::bt
