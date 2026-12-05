// Zero-intelligence limit order book market (Santa Fe / SFGK model).
//
// Smith, Farmer, Gillemot & Krishnamurthy (2003) showed that a market of
// agents who place, take and cancel orders AT RANDOM already reproduces the
// spread, depth profile and price diffusion of real books: much of
// microstructure is mechanics, not strategy. Here, in continuous time:
//   * limit orders arrive at rate lambda_limit per side, at k ticks behind the
//     opposite best quote, k uniform on 1..K (so they never cross, and can
//     land inside the spread);
//   * market orders arrive at rate lambda_market per side;
//   * every resting background order is cancelled at rate delta (some
//     cancels are partial; a few orders are replaced to a new price).
// Background agents use owner 0. A strategy trades in the SAME book through
// submit()/cancel(), so its fills depend on real queue position and on
// which side of the book the random flow hits -- the honest way to test
// market making.
//
// Every book change can be logged as an L3 event (add, execute, cancel,
// delete, replace), which feed/itch.hpp turns into a binary ITCH stream.
#pragma once
#include <cmath>
#include <unordered_map>
#include <vector>

#include "algo/book/order_book.hpp"
#include "algo/core/rng.hpp"

namespace algo::sim {

struct ZiConfig {
    double lambda_limit = 1.0;   // per side per second
    double lambda_market = 0.25; // per side per second
    double delta = 0.04;         // cancel rate per resting order per second
    int K = 8;                   // price window in ticks
    double mean_size = 300;      // mean order size; sizes are 100 x (1 + geometric) shares
    double partial_cancel = 0.2; // share of cancels that are partial
    double replace_prob = 0.1;   // share of cancel events that become price replaces
    Price p0 = 10000;            // initial mid, ticks
    std::uint64_t seed = 7;
};

enum class L3Type : std::uint8_t { Add, Execute, Cancel, Delete, Replace };
struct L3Event {
    L3Type type;
    Timestamp ts;
    OrderId id;
    OrderId new_id;  // Replace only
    Side side;
    Price price;     // Add/Replace: order price; Execute: trade price
    Qty qty;         // Add: resting size; Execute: shares; Cancel: shares removed; Replace: new size
    std::uint64_t match = 0;
};

class ZiMarket {
public:
    explicit ZiMarket(ZiConfig c = {}) : cfg(c), rng(c.seed), book(1 << 18) {}

    ZiConfig cfg;
    Rng rng;
    OrderBook book;
    double t = 0.0;               // seconds
    BookEvents events;            // trades/STP of the most recent action
    std::vector<L3Event>* log = nullptr;
    std::uint64_t n_market = 0, n_limit = 0, n_cancel = 0;
    Price last_trade = 0;

    OrderId next_id() { return next_id_++; }
    Timestamp ts_ns() const { return static_cast<Timestamp>(t * 1e9); }

    // Fills both sides with a few orders per level around p0.
    void seed_book(int levels = 10, int orders_per_level = 3) {
        for (int k = 1; k <= levels; ++k)
            for (int j = 0; j < orders_per_level; ++j) {
                place_bg(Side::Buy, cfg.p0 - k, size());
                place_bg(Side::Sell, cfg.p0 + k, size());
            }
        last_trade = cfg.p0;
    }

    // One background event. Returns the kind processed (0 limit, 1 market, 2 cancel).
    int step() {
        events.clear();
        const double rl = 2 * cfg.lambda_limit, rm = 2 * cfg.lambda_market;
        const double rc = cfg.delta * static_cast<double>(live_.size());
        const double R = rl + rm + rc;
        t += rng.exponential(R);
        const double u = rng.uniform() * R;
        if (u < rl) {
            const Side s = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
            limit_event(s);
            ++n_limit;
            return 0;
        }
        if (u < rl + rm) {
            const Side s = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
            NewOrder o{next_id(), s, OrdType::Market, TIF::IOC, 0, size(), 0, false, ts_ns()};
            apply(o);
            ++n_market;
            return 1;
        }
        cancel_event();
        ++n_cancel;
        return 2;
    }

    // Advance background flow until time t_end (seconds).
    void run_until(double t_end) {
        while (t < t_end) step();
    }

    // ------------------------------------------------------- strategy access
    SubmitResult submit(NewOrder o) {
        events.clear();
        o.ts = ts_ns();
        return apply(o);
    }
    bool cancel(OrderId id) {
        const Order* o = book.find(id);
        if (!o) return false;
        const Qty q = o->qty;
        const Side s = o->side;
        const Price p = o->price;
        book.cancel(id);
        live_remove(id);
        emit({L3Type::Delete, ts_ns(), id, 0, s, p, q});
        return true;
    }

private:
    Qty size() { return static_cast<Qty>(100 * (1 + rng.geometric(100.0 / cfg.mean_size))); }

    void limit_event(Side s) {
        const int k = static_cast<int>(rng.uniform_int(1, cfg.K));
        Price px;
        if (s == Side::Buy) {
            const Price ref = book.best_ask().value_or(last_trade + 1);
            px = ref - k;
        } else {
            const Price ref = book.best_bid().value_or(last_trade - 1);
            px = ref + k;
        }
        if (px <= 0) px = 1;
        place_bg(s, px, size());
    }

    void place_bg(Side s, Price px, Qty q) {
        NewOrder o{next_id(), s, OrdType::Limit, TIF::GTC, px, q, 0, false, ts_ns()};
        apply(o);
    }

    void cancel_event() {
        if (live_.empty()) return;
        const auto idx = static_cast<std::size_t>(rng.uniform_int(0, static_cast<std::int64_t>(live_.size()) - 1));
        const OrderId id = live_[idx];
        const Order* o = book.find(id);
        if (!o) { live_remove(id); return; }
        const double u = rng.uniform();
        if (u < cfg.replace_prob) {
            // move the order 1..K ticks behind the opposite quote; never crossing
            const Side s = o->side;
            const int k = static_cast<int>(rng.uniform_int(1, cfg.K));
            Price px;
            if (s == Side::Buy) px = book.best_ask().value_or(last_trade + 1) - k;
            else px = book.best_bid().value_or(last_trade - 1) + k;
            const Qty q = o->qty;
            // the order may itself be the opposite best's neighbour; recompute after removal is unnecessary
            // because a buy is priced off the ask side and never crosses it.
            const OrderId nid = next_id();
            book.replace(id, nid, px, q, ts_ns());
            live_remove(id);
            live_add(nid);
            emit({L3Type::Replace, ts_ns(), id, nid, s, px, q});
        } else if (u < cfg.replace_prob + cfg.partial_cancel && o->qty > 100) {
            const Qty q = 100 * rng.uniform_int(1, o->qty / 100 - (o->qty % 100 == 0 ? 1 : 0));
            const Side s = o->side;
            const Price p = o->price;
            book.reduce(id, q);
            emit({L3Type::Cancel, ts_ns(), id, 0, s, p, q});
        } else {
            const Qty q = o->qty;
            const Side s = o->side;
            const Price p = o->price;
            book.cancel(id);
            live_remove(id);
            emit({L3Type::Delete, ts_ns(), id, 0, s, p, q});
        }
    }

    SubmitResult apply(const NewOrder& o) {
        const auto r = book.submit(o, events);
        for (const auto& tr : events.trades) {
            last_trade = tr.price;
            const Side maker_side = opposite(tr.taker_side);
            emit({L3Type::Execute, o.ts, tr.maker, 0, maker_side, tr.price, tr.qty, ++match_});
            if (tr.maker_done) live_remove(tr.maker);
        }
        for (OrderId id : events.stp_cancelled) {
            live_remove(id);
            emit({L3Type::Delete, o.ts, id, 0, o.side, 0, 0});
        }
        if (r.resting > 0) {
            if (o.owner == 0) live_add(o.id);
            emit({L3Type::Add, o.ts, o.id, 0, o.side, o.price, r.resting});
        }
        return r;
    }

    void emit(const L3Event& e) {
        if (log) log->push_back(e);
    }
    void live_add(OrderId id) {
        pos_[id] = live_.size();
        live_.push_back(id);
    }
    void live_remove(OrderId id) {
        auto it = pos_.find(id);
        if (it == pos_.end()) return;
        const std::size_t i = it->second;
        const OrderId last = live_.back();
        live_[i] = last;
        pos_[last] = i;
        live_.pop_back();
        pos_.erase(id);
    }

    std::vector<OrderId> live_;  // background resting orders, for random cancels
    std::unordered_map<OrderId, std::size_t> pos_;
    OrderId next_id_ = 1;
    std::uint64_t match_ = 0;
};

}  // namespace algo::sim
