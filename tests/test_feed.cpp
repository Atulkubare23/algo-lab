#include <map>
#include <tuple>

#include "algo/feed/fix.hpp"
#include "algo/feed/itch.hpp"
#include "algo/sim/zi_market.hpp"
#include "check.hpp"

using namespace algo;

TEST(itch_message_lengths_match_spec) {
    itch::Encoder e;
    e.system_event(1, 'O');
    e.stock_directory(2, 1, "AAPL");
    e.add_order(3, 1, 10, Side::Buy, 100, "AAPL", 1500000);
    e.add_order_mpid(3, 1, 11, Side::Sell, 100, "AAPL", 1500100, "GSCO");
    e.executed(4, 1, 10, 50, 1);
    e.executed_with_price(4, 1, 10, 10, 2, 'Y', 1499900);
    e.cancel(5, 1, 10, 20);
    e.del(6, 1, 10);
    e.replace(7, 1, 11, 12, 300, 1500200);
    e.trade(8, 1, 0, Side::Buy, 100, "AAPL", 1500000, 3);
    // framed sizes: 2 + body
    const std::size_t expect = (2 + 12) + (2 + 39) + (2 + 36) + (2 + 40) + (2 + 31) + (2 + 36) + (2 + 23) + (2 + 19) +
                               (2 + 35) + (2 + 44);
    CHECK(e.buf.size() == expect);
}

TEST(itch_round_trip_fields) {
    itch::Encoder e;
    e.add_order(0x123456789ABCULL, 7, 0xDEADBEEFCAFEULL, Side::Sell, 4242, "MSFT", 4123456);
    e.replace(55, 7, 0xDEADBEEFCAFEULL, 99, 100, 4120000);
    struct H : itch::Handler {
        itch::AddOrder a{};
        itch::OrderReplace u{};
        void on_add(const itch::AddOrder& m) override { a = m; }
        void on_replace(const itch::OrderReplace& m) override { u = m; }
    } h;
    CHECK(itch::decode_stream(e.buf.data(), e.buf.size(), h) == 2);
    CHECK(h.a.h.ts == 0x123456789ABCULL);
    CHECK(h.a.h.locate == 7);
    CHECK(h.a.ref == 0xDEADBEEFCAFEULL);
    CHECK(h.a.side == 'S');
    CHECK(h.a.shares == 4242);
    CHECK(h.a.stock == "MSFT");
    CHECK(h.a.price == 4123456);
    CHECK(h.u.old_ref == 0xDEADBEEFCAFEULL && h.u.new_ref == 99 && h.u.shares == 100 && h.u.price == 4120000);
    // big-endian on the wire: first bytes after length prefix are 'A', locate 0x0007
    CHECK(e.buf[2] == 'A' && e.buf[3] == 0 && e.buf[4] == 7);
}

TEST(itch_truncated_stream_stops_cleanly) {
    itch::Encoder e;
    e.add_order(1, 1, 1, Side::Buy, 100, "X", 10000);
    e.add_order(2, 1, 2, Side::Buy, 100, "X", 10000);
    itch::Handler h;
    CHECK(itch::decode_stream(e.buf.data(), e.buf.size() - 5, h) == 1);
}

// The headline feed test: run the zero-intelligence market, log every book change,
// encode as ITCH, decode, rebuild the book, and require it equals the engine's book.
TEST(itch_replay_rebuilds_simulated_book_exactly) {
    sim::ZiConfig cfg;
    cfg.seed = 99;
    sim::ZiMarket m(cfg);
    std::vector<sim::L3Event> log;
    m.log = &log;
    m.seed_book();
    for (int i = 0; i < 60000; ++i) m.step();

    itch::Encoder enc;
    enc.stock_directory(0, 1, "SIM");
    for (const auto& e : log) {
        const auto ts = static_cast<std::uint64_t>(e.ts);
        const auto px4 = static_cast<std::uint32_t>(e.price);
        switch (e.type) {
            case sim::L3Type::Add: enc.add_order(ts, 1, e.id, e.side, static_cast<std::uint32_t>(e.qty), "SIM", px4); break;
            case sim::L3Type::Execute: enc.executed(ts, 1, e.id, static_cast<std::uint32_t>(e.qty), e.match); break;
            case sim::L3Type::Cancel: enc.cancel(ts, 1, e.id, static_cast<std::uint32_t>(e.qty)); break;
            case sim::L3Type::Delete: enc.del(ts, 1, e.id); break;
            case sim::L3Type::Replace: enc.replace(ts, 1, e.id, e.new_id, static_cast<std::uint32_t>(e.qty), px4); break;
        }
    }
    itch::BookBuilder bb;
    const auto n = itch::decode_stream(enc.buf.data(), enc.buf.size(), bb);
    CHECK(n == log.size() + 1);
    CHECK(bb.symbols[1] == "SIM");
    const OrderBook& rebuilt = bb.books.at(1);
    CHECK(rebuilt.order_count() == m.book.order_count());
    std::map<OrderId, std::tuple<int, Price, Qty>> a, b;
    m.book.for_each_order([&](const Order& o) { a[o.id] = {int(o.side), o.price, o.qty}; });
    rebuilt.for_each_order([&](const Order& o) { b[o.id] = {int(o.side), o.price, o.qty}; });
    CHECK(a == b);
    // queue order inside each level must match too
    bool fifo_same = true;
    m.book.for_each_order([&](const Order& o) { fifo_same &= m.book.queue_ahead(o.id) == rebuilt.queue_ahead(o.id); });
    CHECK(fifo_same);
    CHECK(rebuilt.check_invariants());
    std::printf("    adds %llu execs %llu cancels %llu deletes %llu replaces %llu\n", (unsigned long long)bb.adds,
                (unsigned long long)bb.execs, (unsigned long long)bb.cancels, (unsigned long long)bb.deletes,
                (unsigned long long)bb.replaces);
    CHECK(bb.adds > 1000 && bb.execs > 100 && bb.cancels > 100 && bb.deletes > 100 && bb.replaces > 100);
}

TEST(fix_checksum_and_body_length) {
    fix::Session s;
    const std::string msg = fix::new_order_single(s, "ORD1", "AAPL", Side::Buy, 100, OrdType::Limit, 187.25, TIF::GTC,
                                                  "20261206-14:30:00.000");
    fix::Message m;
    CHECK(fix::parse(msg, m) == fix::ParseError::None);
    CHECK(m.type() == "D");
    CHECK(m.get(fix::tag::Symbol) == "AAPL");
    CHECK(*m.get_int(fix::tag::OrderQty) == 100);
    CHECK_NEAR(*m.get_double(fix::tag::Price), 187.25, 1e-12);
    CHECK(m.get(fix::tag::Side) == "1");
    CHECK(*m.get_int(fix::tag::MsgSeqNum) == 1);
    // tamper one byte -> checksum fails
    std::string bad = msg;
    bad[bad.find("AAPL")] = 'B';
    CHECK(fix::parse(bad, m) == fix::ParseError::BadChecksum);
    // remove a byte from the body -> body length fails
    std::string shorter = msg;
    shorter.erase(shorter.find("AAPL"), 1);
    CHECK(fix::parse(shorter, m) == fix::ParseError::BadBodyLength);
}

TEST(fix_fast_encoder_matches_builder_byte_for_byte) {
    fix::Session a, b;
    char buf[256];
    for (int i = 0; i < 50; ++i) {
        const Side side = i % 2 ? Side::Buy : Side::Sell;
        const std::int64_t cents = 18725 + i * 13;
        const auto type = i % 7 == 0 ? OrdType::Market : OrdType::Limit;
        const TIF tif = i % 3 == 0 ? TIF::IOC : i % 3 == 1 ? TIF::GTC : TIF::FOK;
        const std::string id = "ORD" + std::to_string(i * 977);
        const std::string slow = fix::new_order_single(a, id, "AAPL", side, 100 + i, type, cents / 100.0, tif,
                                                       "20261206-14:30:00.000");
        const std::size_t n = fix::encode_new_order_fast(buf, b, id, "AAPL", side, 100 + i, type, cents, tif,
                                                         "20261206-14:30:00.000");
        CHECK(std::string(buf, n) == slow);
    }
    fix::Message m;
    const std::size_t n = fix::encode_new_order_fast(buf, b, "X", "MSFT", Side::Buy, 5, OrdType::Limit, 5, TIF::GTC, "t");
    CHECK(fix::parse(std::string_view(buf, n), m) == fix::ParseError::None);
    CHECK(m.get(fix::tag::Price) == "0.05");
}

TEST(fix_known_checksum) {
    // Hand-computed: "8=FIX.4.4|9=5|35=0|" with SOH. Sum of bytes mod 256.
    const std::string head = std::string("8=FIX.4.4") + fix::SOH + "9=5" + fix::SOH + "35=0" + fix::SOH;
    unsigned sum = 0;
    for (unsigned char c : head) sum += c;
    CHECK(fix::checksum(head) == static_cast<int>(sum % 256));
    fix::Builder b("0");
    CHECK(b.finish() == head + "10=" + [&] { char x[4]; std::snprintf(x, 4, "%03u", sum % 256); return std::string(x); }() + fix::SOH);
}

TEST(fix_execution_report_and_cancel) {
    fix::Session s;
    const auto er = fix::execution_report(s, "X1", "ORD1", "E1", 'F', '1', "AAPL", Side::Sell, 60, 40, 187.2, 40, 187.2, "t");
    fix::Message m;
    CHECK(fix::parse(er, m) == fix::ParseError::None);
    CHECK(m.type() == "8" && *m.get_int(fix::tag::LeavesQty) == 60 && *m.get_int(fix::tag::CumQty) == 40);
    const auto cx = fix::cancel_request(s, "ORD2", "ORD1", "AAPL", Side::Sell, 100, "t");
    CHECK(fix::parse(cx, m) == fix::ParseError::None);
    CHECK(m.type() == "F" && m.get(fix::tag::OrigClOrdID) == "ORD1" && *m.get_int(fix::tag::MsgSeqNum) == 2);
}
