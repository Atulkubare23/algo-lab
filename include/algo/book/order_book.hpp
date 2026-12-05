// Limit order book and matching engine (price-time priority, L3).
//
// Data structure -- the classic layout used by exchange engines and by
// open-source books such as Liquibook and CppTrader:
//   * one sorted map of price levels per side (bids descending, asks
//     ascending), so the best price is begin() in O(1);
//   * inside a level, an intrusive doubly linked FIFO of orders, so time
//     priority is the list order and cancel is O(1) given the order pointer;
//   * a hash map from order id to order pointer for cancel/modify;
//   * orders come from an ObjectPool, so the hot path never allocates.
// A production engine with a bounded price band would replace the map with a
// flat array indexed by (price - band_low), making every lookup O(1).
//
// Matching rules:
//   * an incoming order trades against the opposite side while it crosses,
//     at the RESTING order's price (price improvement goes to the taker);
//   * within a level, oldest first (FIFO);
//   * Limit/GTC remainder rests; IOC and Market remainders are cancelled;
//   * FOK checks available crossing quantity first and fills all or nothing;
//   * post-only orders are rejected if they would cross;
//   * self-trade prevention (owner != 0): a taker never trades with a resting
//     order of the same owner -- the resting order is cancelled instead
//     ("cancel resting", one of the STP modes CME and Nasdaq offer);
//   * modify: a quantity decrease at the same price keeps queue priority; a
//     price change or quantity increase loses it (cancel/replace).
//
// The book also exposes passive L3 operations (add without matching, execute,
// cancel shares, delete, replace) used to rebuild a venue's book from a
// market-data feed such as ITCH, where the venue has already matched.
#pragma once
#include <algorithm>
#include <cassert>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "algo/core/types.hpp"
#include "algo/lowlat/object_pool.hpp"

namespace algo {

struct Level;

struct Order {
    OrderId id = 0;
    Side side = Side::Buy;
    Price price = 0;
    Qty qty = 0;   // remaining
    Qty orig = 0;  // original size
    std::uint32_t owner = 0;
    Timestamp ts = 0;
    Order* prev = nullptr;
    Order* next = nullptr;
    Level* level = nullptr;
};

struct Level {
    Price price = 0;
    Qty total = 0;
    int count = 0;
    Order* head = nullptr;
    Order* tail = nullptr;
};

struct Trade {
    OrderId taker = 0, maker = 0;
    Side taker_side = Side::Buy;
    Price price = 0;
    Qty qty = 0;
    std::uint32_t taker_owner = 0, maker_owner = 0;
    Timestamp ts = 0;
    bool maker_done = false;  // resting order fully filled by this trade
};

struct NewOrder {
    OrderId id = 0;
    Side side = Side::Buy;
    OrdType type = OrdType::Limit;
    TIF tif = TIF::GTC;
    Price price = 0;
    Qty qty = 0;
    std::uint32_t owner = 0;
    bool post_only = false;
    Timestamp ts = 0;
};

enum class Status : std::uint8_t { Resting, Filled, PartialResting, Cancelled, Rejected };
enum class Reject : std::uint8_t { None, DuplicateId, BadQty, BadPrice, WouldCross, FokUnfilled, UnknownId };

struct SubmitResult {
    Status status = Status::Rejected;
    Qty filled = 0;
    Qty resting = 0;
    Reject reason = Reject::None;
};

// Everything a submit/modify did to the book besides the incoming order.
struct BookEvents {
    std::vector<Trade> trades;
    std::vector<OrderId> stp_cancelled;  // resting orders removed by self-trade prevention
    void clear() { trades.clear(); stp_cancelled.clear(); }
};

struct LevelView {
    Price price;
    Qty qty;
    int orders;
};

class OrderBook {
public:
    explicit OrderBook(std::size_t max_orders = 1 << 16) : pool_(max_orders) { index_.reserve(max_orders); }

    // ------------------------------------------------------------------ matching
    SubmitResult submit(const NewOrder& o, BookEvents& ev) {
        SubmitResult r;
        if (o.qty <= 0) return reject(Reject::BadQty);
        if (index_.count(o.id)) return reject(Reject::DuplicateId);
        if (o.type == OrdType::Limit && o.price <= 0) return reject(Reject::BadPrice);

        const bool is_mkt = o.type == OrdType::Market;
        if (o.post_only && !is_mkt && crosses(o.side, o.price)) return reject(Reject::WouldCross);
        if (o.tif == TIF::FOK && available_to(o.side, is_mkt ? kNoPrice : o.price, o.owner) < o.qty)
            return reject(Reject::FokUnfilled);

        Qty left = o.qty;
        if (o.side == Side::Buy)
            left = match(asks_, o, left, is_mkt, ev);
        else
            left = match(bids_, o, left, is_mkt, ev);

        r.filled = o.qty - left;
        if (left == 0) {
            r.status = Status::Filled;
        } else if (is_mkt || o.tif != TIF::GTC) {
            r.status = Status::Cancelled;  // IOC / FOK / market remainder
        } else {
            rest(o.id, o.side, o.price, left, o.qty, o.owner, o.ts);
            r.resting = left;
            r.status = r.filled ? Status::PartialResting : Status::Resting;
        }
        return r;
    }

    bool cancel(OrderId id) {
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        unlink_and_free(it->second);
        index_.erase(it);
        return true;
    }

    // Cancel/replace. Same price and smaller quantity keeps priority.
    SubmitResult modify(OrderId id, Price new_price, Qty new_qty, BookEvents& ev, Timestamp ts = 0) {
        auto it = index_.find(id);
        if (it == index_.end()) return reject(Reject::UnknownId);
        Order* o = it->second;
        if (new_qty <= 0) {
            cancel(id);
            return {Status::Cancelled, 0, 0, Reject::None};
        }
        if (new_price == o->price && new_qty <= o->qty) {
            const Qty d = o->qty - new_qty;
            o->qty = new_qty;
            o->level->total -= d;
            return {Status::Resting, 0, new_qty, Reject::None};
        }
        NewOrder n{id, o->side, OrdType::Limit, TIF::GTC, new_price, new_qty, o->owner, false, ts};
        cancel(id);
        return submit(n, ev);
    }

    // ------------------------------------------------------ passive L3 (feeds)
    bool add_passive(OrderId id, Side side, Price price, Qty qty, Timestamp ts = 0, std::uint32_t owner = 0) {
        if (qty <= 0 || index_.count(id)) return false;
        rest(id, side, price, qty, qty, owner, ts);
        return true;
    }
    // Execute `qty` of a resting order (venue reported a fill). Returns filled qty.
    Qty execute(OrderId id, Qty qty) { return reduce(id, qty); }
    // Remove `qty` shares from a resting order (partial cancel). Returns removed qty.
    Qty reduce(OrderId id, Qty qty) {
        auto it = index_.find(id);
        if (it == index_.end()) return 0;
        Order* o = it->second;
        const Qty d = std::min(qty, o->qty);
        if (d == o->qty) {
            unlink_and_free(o);
            index_.erase(it);
        } else {
            o->qty -= d;
            o->level->total -= d;
        }
        return d;
    }
    bool remove(OrderId id) { return cancel(id); }
    // ITCH 'U': new id, new price and size, priority lost.
    bool replace(OrderId old_id, OrderId new_id, Price price, Qty qty, Timestamp ts = 0) {
        auto it = index_.find(old_id);
        if (it == index_.end()) return false;
        const Side s = it->second->side;
        const auto owner = it->second->owner;
        cancel(old_id);
        return add_passive(new_id, s, price, qty, ts, owner);
    }

    // ----------------------------------------------------------------- queries
    std::optional<Price> best_bid() const {
        if (bids_.empty()) return std::nullopt;
        return bids_.begin()->first;
    }
    std::optional<Price> best_ask() const {
        if (asks_.empty()) return std::nullopt;
        return asks_.begin()->first;
    }
    Qty best_bid_qty() const { return bids_.empty() ? 0 : bids_.begin()->second.total; }
    Qty best_ask_qty() const { return asks_.empty() ? 0 : asks_.begin()->second.total; }
    // Mid in ticks (may be x.5).
    std::optional<double> mid() const {
        if (bids_.empty() || asks_.empty()) return std::nullopt;
        return 0.5 * static_cast<double>(bids_.begin()->first + asks_.begin()->first);
    }
    std::optional<Price> spread() const {
        if (bids_.empty() || asks_.empty()) return std::nullopt;
        return asks_.begin()->first - bids_.begin()->first;
    }
    Qty qty_at(Side s, Price p) const {
        if (s == Side::Buy) {
            auto it = bids_.find(p);
            return it == bids_.end() ? 0 : it->second.total;
        }
        auto it = asks_.find(p);
        return it == asks_.end() ? 0 : it->second.total;
    }
    std::vector<LevelView> depth(Side s, std::size_t n) const {
        std::vector<LevelView> out;
        auto take = [&](const auto& m) {
            for (auto it = m.begin(); it != m.end() && out.size() < n; ++it)
                out.push_back({it->first, it->second.total, it->second.count});
        };
        if (s == Side::Buy) take(bids_); else take(asks_);
        return out;
    }
    const Order* find(OrderId id) const {
        auto it = index_.find(id);
        return it == index_.end() ? nullptr : it->second;
    }
    // Shares queued ahead of this order at its price (its queue position).
    Qty queue_ahead(OrderId id) const {
        const Order* o = find(id);
        if (!o) return -1;
        Qty ahead = 0;
        for (const Order* p = o->level->head; p != o; p = p->next) ahead += p->qty;
        return ahead;
    }
    std::size_t order_count() const { return index_.size(); }
    std::size_t level_count(Side s) const { return s == Side::Buy ? bids_.size() : asks_.size(); }
    bool empty() const { return index_.empty(); }

    // Walk every resting order (for snapshots / equality checks).
    template <class F>
    void for_each_order(F&& f) const {
        for (auto& [p, l] : bids_) for (const Order* o = l.head; o; o = o->next) f(*o);
        for (auto& [p, l] : asks_) for (const Order* o = l.head; o; o = o->next) f(*o);
    }

    // Internal consistency: level totals/counts match their lists, no crossed book.
    bool check_invariants() const {
        auto chk = [&](const auto& m, Side s) {
            for (auto& [p, l] : m) {
                Qty t = 0;
                int c = 0;
                const Order* prev = nullptr;
                for (const Order* o = l.head; o; o = o->next) {
                    if (o->prev != prev || o->price != p || o->side != s || o->qty <= 0 || o->level != &l)
                        return false;
                    t += o->qty;
                    ++c;
                    prev = o;
                }
                if (prev != l.tail || t != l.total || c != l.count || c == 0) return false;
            }
            return true;
        };
        if (!chk(bids_, Side::Buy) || !chk(asks_, Side::Sell)) return false;
        if (!bids_.empty() && !asks_.empty() && bids_.begin()->first >= asks_.begin()->first) return false;
        std::size_t n = 0;
        for_each_order([&](const Order&) { ++n; });
        return n == index_.size();
    }

private:
    using Bids = std::map<Price, Level, std::greater<Price>>;
    using Asks = std::map<Price, Level, std::less<Price>>;

    static SubmitResult reject(Reject why) { return {Status::Rejected, 0, 0, why}; }

    bool crosses(Side s, Price p) const {
        if (s == Side::Buy) return !asks_.empty() && p >= asks_.begin()->first;
        return !bids_.empty() && p <= bids_.begin()->first;
    }

    // Quantity an order could take right now (excluding own orders under STP).
    Qty available_to(Side s, Price limit, std::uint32_t owner) const {
        Qty a = 0;
        auto sum = [&](const auto& m, auto ok) {
            for (auto& [p, l] : m) {
                if (limit != kNoPrice && !ok(p)) break;
                for (const Order* o = l.head; o; o = o->next)
                    if (owner == 0 || o->owner != owner) a += o->qty;
            }
        };
        if (s == Side::Buy) sum(asks_, [&](Price p) { return p <= limit; });
        else sum(bids_, [&](Price p) { return p >= limit; });
        return a;
    }

    template <class Book>
    Qty match(Book& book, const NewOrder& o, Qty left, bool is_mkt, BookEvents& ev) {
        while (left > 0 && !book.empty()) {
            auto lvl_it = book.begin();
            Level& lvl = lvl_it->second;
            const Price p = lvl_it->first;
            if (!is_mkt) {
                if (o.side == Side::Buy && p > o.price) break;
                if (o.side == Side::Sell && p < o.price) break;
            }
            Order* m = lvl.head;
            while (m && left > 0) {
                Order* nxt = m->next;
                if (o.owner != 0 && m->owner == o.owner) {  // STP: cancel resting
                    ev.stp_cancelled.push_back(m->id);
                    index_.erase(m->id);
                    unlink_and_free(m);  // may erase the level when it empties
                    if (nxt == nullptr) break;
                    m = nxt;
                    continue;
                }
                const Qty q = std::min(left, m->qty);
                left -= q;
                m->qty -= q;
                lvl.total -= q;
                const bool done = m->qty == 0;
                ev.trades.push_back({o.id, m->id, o.side, p, q, o.owner, m->owner, o.ts, done});
                if (done) {
                    index_.erase(m->id);
                    unlink_and_free(m);
                    if (nxt == nullptr) break;  // level erased
                }
                m = nxt;
            }
            // The level may have been erased (its last order went); loop re-reads begin().
        }
        return left;
    }

    void rest(OrderId id, Side side, Price price, Qty qty, Qty orig, std::uint32_t owner, Timestamp ts) {
        Order* o = pool_.create();
        o->id = id; o->side = side; o->price = price; o->qty = qty; o->orig = orig;
        o->owner = owner; o->ts = ts; o->prev = o->next = nullptr;
        Level* l = side == Side::Buy ? &bids_[price] : &asks_[price];
        l->price = price;
        o->level = l;
        o->prev = l->tail;
        if (l->tail) l->tail->next = o; else l->head = o;
        l->tail = o;
        l->total += qty;
        ++l->count;
        index_[id] = o;
    }

    // Unlinks from its level (erasing an emptied level) and returns it to the pool.
    // Caller removes it from index_.
    void unlink_and_free(Order* o) {
        Level* l = o->level;
        if (o->prev) o->prev->next = o->next; else l->head = o->next;
        if (o->next) o->next->prev = o->prev; else l->tail = o->prev;
        l->total -= o->qty;
        --l->count;
        if (l->count == 0) {
            if (o->side == Side::Buy) bids_.erase(l->price); else asks_.erase(l->price);
        }
        pool_.destroy(o);
    }

    Bids bids_;
    Asks asks_;
    std::unordered_map<OrderId, Order*> index_;
    ObjectPool<Order> pool_;
};

}  // namespace algo
