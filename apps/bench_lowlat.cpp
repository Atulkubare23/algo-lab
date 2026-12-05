// Latency and throughput benchmarks for the hot-path components.
//
//   order book: add (rest), cancel, aggressive match -- per-operation latency in ns
//   ITCH decode + book build throughput (messages/s)
//   SPSC queue: cross-thread throughput and one-way latency
//
// Numbers depend on the machine; run on an idle box, Release build.
#include <cstdio>
#include <thread>
#include <vector>

#include "algo/book/order_book.hpp"
#include "algo/core/clock.hpp"
#include "algo/core/rng.hpp"
#include "algo/feed/itch.hpp"
#include "algo/lowlat/latency_histogram.hpp"
#include "algo/lowlat/spsc_queue.hpp"
#include "algo/sim/zi_market.hpp"

using namespace algo;

int main() {
    TscClock tsc;
    tsc.calibrate();
    std::printf("TSC: %.3f ticks/ns\n\n", tsc.ticks_per_ns);

    // ------------------------------------------------------------ order book
    {
        OrderBook book(1 << 20);
        BookEvents ev;
        ev.trades.reserve(64);
        Rng rng(1);
        LatencyHistogram h_add, h_cancel, h_match;
        const int N = 300000;
        std::vector<OrderId> ids;
        ids.reserve(N);
        // warm: build a book 1000 ticks wide
        OrderId id = 1;
        for (int i = 0; i < 20000; ++i) {
            const Side s = i % 2 ? Side::Buy : Side::Sell;
            const Price p = s == Side::Buy ? 10000 - rng.uniform_int(1, 500) : 10000 + rng.uniform_int(1, 500);
            book.submit({id, s, OrdType::Limit, TIF::GTC, p, 100, 0, false, 0}, ev);
            ids.push_back(id++);
        }
        for (int i = 0; i < N; ++i) {
            const Side s = i % 2 ? Side::Buy : Side::Sell;
            const Price p = s == Side::Buy ? 10000 - rng.uniform_int(1, 500) : 10000 + rng.uniform_int(1, 500);
            ev.clear();
            const auto t0 = rdtsc();
            book.submit({id, s, OrdType::Limit, TIF::GTC, p, 100, 0, false, 0}, ev);
            const auto t1 = rdtsc();
            h_add.record(static_cast<std::uint64_t>(tsc.to_ns(t1 - t0)));
            ids.push_back(id++);
            // cancel a random live order
            const auto k = static_cast<std::size_t>(rng.uniform_int(0, static_cast<std::int64_t>(ids.size()) - 1));
            const auto c0 = rdtsc();
            const bool ok = book.cancel(ids[k]);
            const auto c1 = rdtsc();
            if (ok) h_cancel.record(static_cast<std::uint64_t>(tsc.to_ns(c1 - c0)));
            ids[k] = ids.back();
            ids.pop_back();
            // every 10th op: an aggressive order sweeping one level
            if (i % 10 == 0) {
                ev.clear();
                const Side as = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
                const auto m0 = rdtsc();
                book.submit({id++, as, OrdType::Market, TIF::IOC, 0, 150, 0, false, 0}, ev);
                const auto m1 = rdtsc();
                h_match.record(static_cast<std::uint64_t>(tsc.to_ns(m1 - m0)));
            }
        }
        std::printf("Order book (%zu resting orders, %zu bid / %zu ask levels)\n", book.order_count(),
                    book.level_count(Side::Buy), book.level_count(Side::Sell));
        std::printf("  add     %s\n", h_add.summary().c_str());
        std::printf("  cancel  %s\n", h_cancel.summary().c_str());
        std::printf("  match   %s\n\n", h_match.summary().c_str());
    }

    // ------------------------------------------------------------ ITCH
    {
        sim::ZiMarket m;
        std::vector<sim::L3Event> log;
        log.reserve(2'000'000);
        m.log = &log;
        m.seed_book();
        for (int i = 0; i < 1'000'000; ++i) m.step();
        itch::Encoder enc;
        enc.buf.reserve(log.size() * 40);
        for (const auto& e : log) {
            const auto ts = static_cast<std::uint64_t>(e.ts);
            switch (e.type) {
                case sim::L3Type::Add: enc.add_order(ts, 1, e.id, e.side, (std::uint32_t)e.qty, "SIM", (std::uint32_t)e.price); break;
                case sim::L3Type::Execute: enc.executed(ts, 1, e.id, (std::uint32_t)e.qty, e.match); break;
                case sim::L3Type::Cancel: enc.cancel(ts, 1, e.id, (std::uint32_t)e.qty); break;
                case sim::L3Type::Delete: enc.del(ts, 1, e.id); break;
                case sim::L3Type::Replace: enc.replace(ts, 1, e.id, e.new_id, (std::uint32_t)e.qty, (std::uint32_t)e.price); break;
            }
        }
        struct Count : itch::Handler {
            std::uint64_t n = 0;
            void on_add(const itch::AddOrder&) override { ++n; }
            void on_executed(const itch::OrderExecuted&) override { ++n; }
            void on_cancel(const itch::OrderCancel&) override { ++n; }
            void on_delete(const itch::OrderDelete&) override { ++n; }
            void on_replace(const itch::OrderReplace&) override { ++n; }
        } cnt;
        auto t0 = now_ns();
        const auto n1 = itch::decode_stream(enc.buf.data(), enc.buf.size(), cnt);
        auto t1 = now_ns();
        itch::BookBuilder bb;
        const auto n2 = itch::decode_stream(enc.buf.data(), enc.buf.size(), bb);
        auto t2 = now_ns();
        std::printf("ITCH 5.0 (%zu messages, %.1f MB)\n", n1, enc.buf.size() / 1e6);
        std::printf("  decode only       %6.1f M msg/s  (%.0f ns/msg)\n", n1 / ((t1 - t0) / 1e9) / 1e6, double(t1 - t0) / n1);
        std::printf("  decode + L3 book  %6.1f M msg/s  (%.0f ns/msg)\n\n", n2 / ((t2 - t1) / 1e9) / 1e6, double(t2 - t1) / n2);
    }

    // ------------------------------------------------------------ SPSC
    {
        struct Msg { std::uint64_t seq, tsc; };
        SpscQueue<Msg> q(4096);
        const std::uint64_t N = 5'000'000;
        LatencyHistogram lat;
        std::thread cons([&] {
            Msg m{};
            std::uint64_t got = 0;
            while (got < N) {
                if (q.try_pop(m)) {
                    if ((m.seq & 63) == 0) lat.record(static_cast<std::uint64_t>(tsc.to_ns(rdtsc() - m.tsc)));
                    ++got;
                }
            }
        });
        const auto t0 = now_ns();
        for (std::uint64_t i = 0; i < N; ++i) {
            Msg m{i, rdtsc()};
            while (!q.try_push(m)) {}
        }
        cons.join();
        const auto t1 = now_ns();
        std::printf("SPSC queue, 2 threads (%llu msgs)\n", (unsigned long long)N);
        std::printf("  throughput  %.1f M msg/s\n", N / ((t1 - t0) / 1e9) / 1e6);
        std::printf("  latency     %s  (producer outruns consumer: includes queueing)\n", lat.summary().c_str());
    }
    // ------------------------------------------------------------ ping-pong
    {
        SpscQueue<std::uint64_t> to(64), back(64);
        const int N = 200000;
        LatencyHistogram rtt;
        std::thread echo([&] {
            std::uint64_t v;
            for (int i = 0; i < N; ++i) {
                while (!to.try_pop(v)) {}
                while (!back.try_push(v)) {}
            }
        });
        for (int i = 0; i < N; ++i) {
            const auto t0 = rdtsc();
            while (!to.try_push(t0)) {}
            std::uint64_t v;
            while (!back.try_pop(v)) {}
            rtt.record(static_cast<std::uint64_t>(tsc.to_ns(rdtsc() - t0)));
        }
        echo.join();
        std::printf("\nSPSC ping-pong (one message in flight: the pure cross-core hand-off, twice)\n");
        std::printf("  round trip  %s\n", rtt.summary().c_str());
    }
    return 0;
}
