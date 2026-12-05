// A miniature low-latency trading system: three pinned-style threads joined by
// lock-free SPSC queues, measured tick-to-trade.
//
//   [feed]      zero-intelligence exchange -> ITCH 5.0 binary messages
//      | SpscQueue<RawMsg>
//   [strategy]  decode ITCH -> rebuild L3 book -> imbalance/microprice signal
//               -> pre-trade risk checks -> order intent
//      | SpscQueue<OrderIntent>
//   [gateway]   encode FIX 4.4 NewOrderSingle (would go to the wire)
//
// Tick-to-trade = TSC when the feed message was published -> TSC when the
// FIX message is fully encoded. Real systems add kernel-bypass NICs (or
// FPGAs) on both ends; the software path in between looks like this.
// The loop is open (our orders do not go back into the simulated exchange):
// the point here is the plumbing and its latency, not the P&L.
//
// The session is generated first, then published at a fixed rate (default
// 1M msg/s, a busy Nasdaq name at the open), so the queue numbers measure
// hand-off latency rather than a backlog behind a producer that outruns the
// consumer.
//
//   trading_pipeline [events=500000] [msgs_per_sec=1000000]
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "algo/core/clock.hpp"
#include "algo/feed/fix.hpp"
#include "algo/feed/itch.hpp"
#include "algo/lowlat/latency_histogram.hpp"
#include "algo/lowlat/spsc_queue.hpp"
#include "algo/risk/risk.hpp"
#include "algo/signals/microstructure.hpp"
#include "algo/sim/zi_market.hpp"

using namespace algo;

struct RawMsg {
    std::uint64_t tsc;
    std::uint16_t len;
    std::uint8_t bytes[50];
};
struct OrderIntent {
    std::uint64_t tsc_feed, tsc_decided;
    Side side;
    std::uint32_t px;
    std::uint32_t qty;
};

// Encode one L3 event as an ITCH message into a RawMsg.
static void to_raw(const sim::L3Event& e, itch::Encoder& enc, RawMsg& out) {
    enc.buf.clear();
    const auto ts = static_cast<std::uint64_t>(e.ts);
    switch (e.type) {
        case sim::L3Type::Add: enc.add_order(ts, 1, e.id, e.side, (std::uint32_t)e.qty, "SIM", (std::uint32_t)e.price); break;
        case sim::L3Type::Execute: enc.executed(ts, 1, e.id, (std::uint32_t)e.qty, e.match); break;
        case sim::L3Type::Cancel: enc.cancel(ts, 1, e.id, (std::uint32_t)e.qty); break;
        case sim::L3Type::Delete: enc.del(ts, 1, e.id); break;
        case sim::L3Type::Replace: enc.replace(ts, 1, e.id, e.new_id, (std::uint32_t)e.qty, (std::uint32_t)e.price); break;
    }
    out.len = static_cast<std::uint16_t>(enc.buf.size() - 2);
    std::memcpy(out.bytes, enc.buf.data() + 2, out.len);
}

int main(int argc, char** argv) {
    const long n_events = argc > 1 ? std::atol(argv[1]) : 500'000;
    const double rate = argc > 2 ? std::atof(argv[2]) : 1e6;
    TscClock tsc;
    tsc.calibrate();

    SpscQueue<RawMsg> q_feed(1 << 16);
    SpscQueue<OrderIntent> q_orders(1 << 12);
    std::atomic<bool> feed_done{false}, strat_done{false};
    LatencyHistogram h_queue, h_decide, h_handoff, h_fix, h_t2t;
    std::uint64_t msgs_in = 0, signals = 0, risk_rejects = 0, orders_out = 0, fix_bytes = 0;

    // ---------------------------------------------------------------- feed
    // pre-generate the session as ITCH messages
    std::vector<RawMsg> session;
    {
        sim::ZiConfig cfg;
        cfg.seed = 2026;
        sim::ZiMarket m(cfg);
        std::vector<sim::L3Event> log;
        log.reserve(static_cast<std::size_t>(n_events) * 2);
        m.log = &log;
        m.seed_book();
        for (long i = 0; i < n_events; ++i) m.step();
        itch::Encoder enc;
        enc.buf.reserve(64);
        session.resize(log.size());
        for (std::size_t i = 0; i < log.size(); ++i) to_raw(log[i], enc, session[i]);
    }
    const auto gap = static_cast<std::uint64_t>(tsc.ticks_per_ns * 1e9 / rate);
    auto lat_ns = [&](std::uint64_t a, std::uint64_t b) {  // rdtsc is not serialising: clamp tiny negatives
        return b > a ? static_cast<std::uint64_t>(tsc.to_ns(b - a)) : 0ULL;
    };

    std::thread feed([&] {
        std::uint64_t next = rdtsc();
        for (RawMsg& raw : session) {
            while (rdtsc() < next) {}
            next += gap;
            raw.tsc = rdtsc();
            while (!q_feed.try_push(raw)) {}
        }
        feed_done.store(true, std::memory_order_release);
    });

    // ---------------------------------------------------------------- strategy
    std::thread strategy([&] {
        itch::BookBuilder bb;
        risk::Limits lim;
        lim.max_position = 2000;
        lim.max_msgs = 1000000;
        lim.max_order_notional = 1e9;
        lim.collar_bps = 1e9;
        risk::PreTradeRisk rk(lim);
        RawMsg raw;
        std::uint64_t last_signal_ts = 0;
        while (true) {
            if (!q_feed.try_pop(raw)) {
                if (feed_done.load(std::memory_order_acquire) && q_feed.size_approx() == 0) break;
                continue;
            }
            const auto t_pop = rdtsc();
            h_queue.record(lat_ns(raw.tsc, t_pop));
            ++msgs_in;
            itch::decode_one(raw.bytes, raw.len, bb);
            OrderBook& b = bb.book(1);
            const auto bid = b.best_bid(), ask = b.best_ask();
            if (!bid || !ask || *ask - *bid != 1) continue;
            const double qb = static_cast<double>(b.best_bid_qty()), qa = static_cast<double>(b.best_ask_qty());
            const double imb = qb / (qb + qa);
            // signal: strong top-of-book imbalance, at most one order per 1 ms of feed time
            if ((imb > 0.85 || imb < 0.15) && bb.last_ts > last_signal_ts + 1'000'000) {
                last_signal_ts = bb.last_ts;
                ++signals;
                const Side s = imb > 0.5 ? Side::Buy : Side::Sell;
                const std::uint32_t px = static_cast<std::uint32_t>(s == Side::Buy ? *ask : *bid);
                const auto chk = rk.check_new("SIM", s, 100, px / 100.0, static_cast<Timestamp>(bb.last_ts));
                if (chk != risk::Check::Ok) { ++risk_rejects; continue; }
                rk.on_fill("SIM", s, 100);  // open loop: assume the IOC fills, so position limits bind
                OrderIntent oi{raw.tsc, rdtsc(), s, px, 100};
                h_decide.record(lat_ns(t_pop, oi.tsc_decided));
                while (!q_orders.try_push(oi)) {}
            }
        }
        strat_done.store(true, std::memory_order_release);
    });

    // ---------------------------------------------------------------- gateway
    std::thread gateway([&] {
        fix::Session sess;
        OrderIntent oi;
        char clordid[32];
        char wire[256];
        while (true) {
            if (!q_orders.try_pop(oi)) {
                if (strat_done.load(std::memory_order_acquire) && q_orders.size_approx() == 0) break;
                continue;
            }
            const auto t_in = rdtsc();
            h_handoff.record(lat_ns(oi.tsc_decided, t_in));
            // ClOrdID "C<n>" without snprintf
            char* e = fix::detail::put_uint(clordid + 1, orders_out + 1);
            clordid[0] = 'C';
            const std::size_t n = fix::encode_new_order_fast(wire, sess, std::string_view(clordid, e - clordid), "SIM",
                                                             oi.side, oi.qty, OrdType::Limit, oi.px, TIF::IOC,
                                                             "20261206-14:30:00.000");
            const auto t_out = rdtsc();
            h_fix.record(lat_ns(t_in, t_out));
            fix_bytes += n;
            ++orders_out;
            h_t2t.record(lat_ns(oi.tsc_feed, t_out));
        }
    });

    feed.join();
    strategy.join();
    gateway.join();

    std::printf("Pipeline: %llu ITCH messages, %llu signals, %llu risk rejects, %llu FIX orders (%.1f KB)\n\n",
                (unsigned long long)msgs_in, (unsigned long long)signals, (unsigned long long)risk_rejects,
                (unsigned long long)orders_out, fix_bytes / 1024.0);
    std::printf("feed -> strategy queue  %s\n", h_queue.summary().c_str());
    std::printf("decode+signal+risk      %s\n", h_decide.summary().c_str());
    std::printf("strategy -> gateway     %s\n", h_handoff.summary().c_str());
    std::printf("FIX encode (no alloc)   %s\n", h_fix.summary().c_str());
    std::printf("tick-to-trade (FIX out) %s\n", h_t2t.summary().c_str());
    std::printf("\nFeed paced at %.0f msg/s. Tails come from OS scheduling: the threads are not pinned to\n"
                "isolated cores as they would be in production (isolcpus / taskset / SetThreadAffinityMask).\n", rate);
    return 0;
}
