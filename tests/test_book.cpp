#include <map>

#include "algo/book/order_book.hpp"
#include "algo/core/rng.hpp"
#include "check.hpp"

using namespace algo;

namespace {
NewOrder lim(OrderId id, Side s, Price p, Qty q, std::uint32_t owner = 0, TIF tif = TIF::GTC) {
    return {id, s, OrdType::Limit, tif, p, q, owner, false, 0};
}
NewOrder mkt(OrderId id, Side s, Qty q, std::uint32_t owner = 0) {
    return {id, s, OrdType::Market, TIF::IOC, 0, q, owner, false, 0};
}
}  // namespace

TEST(book_rests_and_reports_top) {
    OrderBook b;
    BookEvents ev;
    CHECK(b.submit(lim(1, Side::Buy, 100, 10), ev).status == Status::Resting);
    CHECK(b.submit(lim(2, Side::Buy, 99, 5), ev).status == Status::Resting);
    CHECK(b.submit(lim(3, Side::Sell, 102, 7), ev).status == Status::Resting);
    CHECK(*b.best_bid() == 100 && *b.best_ask() == 102);
    CHECK(*b.spread() == 2);
    CHECK_NEAR(*b.mid(), 101.0, 0);
    CHECK(b.best_bid_qty() == 10 && b.best_ask_qty() == 7);
    CHECK(ev.trades.empty());
    CHECK(b.check_invariants());
}

TEST(book_price_time_priority) {
    OrderBook b;
    BookEvents ev;
    b.submit(lim(1, Side::Sell, 101, 5), ev);
    b.submit(lim(2, Side::Sell, 101, 5), ev);  // same price, later
    b.submit(lim(3, Side::Sell, 100, 5), ev);  // better price
    ev.clear();
    auto r = b.submit(lim(4, Side::Buy, 101, 12), ev);
    CHECK(r.status == Status::Filled && r.filled == 12);
    CHECK(ev.trades.size() == 3);
    CHECK(ev.trades[0].maker == 3 && ev.trades[0].price == 100 && ev.trades[0].qty == 5);  // best price first
    CHECK(ev.trades[1].maker == 1 && ev.trades[1].qty == 5);                               // then oldest
    CHECK(ev.trades[2].maker == 2 && ev.trades[2].qty == 2);
    CHECK(b.find(2)->qty == 3);
    CHECK(b.check_invariants());
}

TEST(book_trades_at_resting_price_and_rests_remainder) {
    OrderBook b;
    BookEvents ev;
    b.submit(lim(1, Side::Sell, 100, 5), ev);
    auto r = b.submit(lim(2, Side::Buy, 105, 8), ev);  // aggressive limit
    CHECK(r.status == Status::PartialResting && r.filled == 5 && r.resting == 3);
    CHECK(ev.trades[0].price == 100);  // price improvement to taker
    CHECK(*b.best_bid() == 105 && b.best_bid_qty() == 3);
    CHECK(!b.best_ask());
}

TEST(book_ioc_fok_market_postonly) {
    OrderBook b;
    BookEvents ev;
    b.submit(lim(1, Side::Sell, 100, 5), ev);
    b.submit(lim(2, Side::Sell, 101, 5), ev);
    // IOC takes what crosses, cancels the rest
    ev.clear();
    auto r = b.submit(lim(3, Side::Buy, 100, 8, 0, TIF::IOC), ev);
    CHECK(r.status == Status::Cancelled && r.filled == 5 && !b.find(3));
    // FOK fails when not enough at acceptable prices -> nothing happens
    ev.clear();
    r = b.submit(lim(4, Side::Buy, 101, 6, 0, TIF::FOK), ev);
    CHECK(r.status == Status::Rejected && r.reason == Reject::FokUnfilled && ev.trades.empty());
    CHECK(b.best_ask_qty() == 5);
    r = b.submit(lim(5, Side::Buy, 101, 5, 0, TIF::FOK), ev);
    CHECK(r.status == Status::Filled);
    // Market order on empty side
    ev.clear();
    r = b.submit(mkt(6, Side::Buy, 10), ev);
    CHECK(r.status == Status::Cancelled && r.filled == 0);
    // Post-only rejected if it would cross
    b.submit(lim(7, Side::Sell, 110, 5), ev);
    NewOrder po = lim(8, Side::Buy, 110, 1);
    po.post_only = true;
    CHECK(b.submit(po, ev).reason == Reject::WouldCross);
    po.price = 109;
    CHECK(b.submit(po, ev).status == Status::Resting);
    CHECK(b.check_invariants());
}

TEST(book_rejects_bad_input) {
    OrderBook b;
    BookEvents ev;
    CHECK(b.submit(lim(1, Side::Buy, 100, 0), ev).reason == Reject::BadQty);
    CHECK(b.submit(lim(1, Side::Buy, 0, 10), ev).reason == Reject::BadPrice);
    b.submit(lim(1, Side::Buy, 100, 10), ev);
    CHECK(b.submit(lim(1, Side::Buy, 100, 10), ev).reason == Reject::DuplicateId);
    CHECK(!b.cancel(42));
}

TEST(book_cancel_and_modify_priority) {
    OrderBook b;
    BookEvents ev;
    b.submit(lim(1, Side::Buy, 100, 10), ev);
    b.submit(lim(2, Side::Buy, 100, 10), ev);
    b.submit(lim(3, Side::Buy, 100, 10), ev);
    CHECK(b.queue_ahead(3) == 20);
    // reduce keeps priority
    b.modify(1, 100, 4, ev);
    CHECK(b.queue_ahead(1) == 0 && b.queue_ahead(3) == 14);
    // increase loses priority
    b.modify(1, 100, 15, ev);
    CHECK(b.queue_ahead(1) == 20);
    // price change loses priority
    b.modify(2, 101, 10, ev);
    CHECK(*b.best_bid() == 101);
    CHECK(b.cancel(3));
    CHECK(b.qty_at(Side::Buy, 100) == 15);
    CHECK(b.check_invariants());
    // modify that crosses trades
    b.submit(lim(10, Side::Sell, 103, 5), ev);
    ev.clear();
    auto r = b.modify(2, 103, 10, ev);
    CHECK(r.filled == 5 && ev.trades.size() == 1);
    CHECK(b.check_invariants());
}

TEST(book_self_trade_prevention) {
    OrderBook b;
    BookEvents ev;
    b.submit(lim(1, Side::Sell, 100, 5, /*owner*/ 7), ev);
    b.submit(lim(2, Side::Sell, 100, 5, 9), ev);
    ev.clear();
    auto r = b.submit(lim(3, Side::Buy, 100, 8, 7), ev);
    CHECK(ev.stp_cancelled.size() == 1 && ev.stp_cancelled[0] == 1);
    CHECK(ev.trades.size() == 1 && ev.trades[0].maker == 2 && ev.trades[0].qty == 5);
    CHECK(r.filled == 5 && r.resting == 3);
    CHECK(!b.find(1));
    CHECK(b.check_invariants());
}

TEST(book_passive_l3_ops) {
    OrderBook b;
    CHECK(b.add_passive(1, Side::Buy, 100, 300));
    CHECK(b.add_passive(2, Side::Buy, 100, 200));
    CHECK(b.execute(1, 100) == 100);
    CHECK(b.find(1)->qty == 200);
    CHECK(b.reduce(1, 500) == 200);  // capped, order removed
    CHECK(!b.find(1));
    CHECK(b.replace(2, 3, 101, 50));
    CHECK(!b.find(2) && b.find(3)->price == 101);
    CHECK(b.remove(3));
    CHECK(b.empty());
}

// Random operations against a brute-force reference: totals per level must match.
TEST(book_random_ops_vs_reference) {
    OrderBook b(1 << 16);
    BookEvents ev;
    Rng rng(11);
    std::map<OrderId, std::pair<Side, std::pair<Price, Qty>>> live;  // reference of resting orders
    OrderId id = 1;
    std::int64_t traded_buy = 0, traded_sell = 0;
    for (int step = 0; step < 50000; ++step) {
        const double u = rng.uniform();
        if (u < 0.55 || live.empty()) {
            const Side s = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
            const Price p = 1000 + rng.uniform_int(-10, 10);
            const Qty q = rng.uniform_int(1, 50);
            ev.clear();
            auto r = b.submit(lim(id, s, p, q), ev);
            for (auto& t : ev.trades) {
                auto& m = live.at(t.maker);
                CHECK(m.first != s);
                CHECK(s == Side::Buy ? t.price <= p : t.price >= p);
                m.second.second -= t.qty;
                if (m.second.second == 0) live.erase(t.maker);
                (s == Side::Buy ? traded_buy : traded_sell) += t.qty;
            }
            if (r.resting > 0) live[id] = {s, {p, r.resting}};
            ++id;
        } else {
            auto it = live.begin();
            std::advance(it, rng.uniform_int(0, static_cast<std::int64_t>(live.size()) - 1));
            CHECK(b.cancel(it->first));
            live.erase(it);
        }
    }
    CHECK(b.order_count() == live.size());
    std::map<std::pair<int, Price>, Qty> lv;
    for (auto& [oid, v] : live) lv[{int(v.first), v.second.first}] += v.second.second;
    bool same = true;
    for (auto& [k, q] : lv) same &= b.qty_at(Side(k.first), k.second) == q;
    CHECK(same);
    CHECK(b.check_invariants());
    CHECK(traded_buy + traded_sell > 0);
}
