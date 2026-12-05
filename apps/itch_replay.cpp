// ITCH 5.0 replay: rebuild order books from a binary feed file.
//
//   itch_replay                 simulate a session, write sim.itch, replay it
//   itch_replay <file> [N]      replay a real Nasdaq TotalView-ITCH 5.0 file
//                               (e.g. the daily samples Nasdaq publishes at
//                               emi.nasdaq.com/ITCH/ -- gunzip first), printing
//                               the busiest symbols and their top of book;
//                               N limits the number of messages read
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

#include "algo/core/clock.hpp"
#include "algo/feed/itch.hpp"
#include "algo/sim/zi_market.hpp"

using namespace algo;

static std::vector<std::uint8_t> read_file(const char* path, std::size_t max_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    std::vector<std::uint8_t> buf;
    f.seekg(0, std::ios::end);
    const auto n = std::min<std::size_t>(static_cast<std::size_t>(f.tellg()), max_bytes);
    f.seekg(0);
    buf.resize(n);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
    return buf;
}

static void print_book(const OrderBook& b, double px_div, int levels = 5) {
    const auto bids = b.depth(Side::Buy, levels), asks = b.depth(Side::Sell, levels);
    std::printf("      %10s %8s | %-8s %-10s\n", "bid qty", "bid", "ask", "ask qty");
    for (int i = 0; i < levels; ++i) {
        if (i < (int)bids.size()) std::printf("      %10lld %8.2f |", (long long)bids[i].qty, bids[i].price / px_div);
        else std::printf("      %10s %8s |", "", "");
        if (i < (int)asks.size()) std::printf(" %-8.2f %-10lld\n", asks[i].price / px_div, (long long)asks[i].qty);
        else std::printf("\n");
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        // ---- simulate and write a file
        sim::ZiConfig cfg;
        cfg.p0 = 15000;  // simulator ticks are cents: $150.00
        cfg.K = 8;
        sim::ZiMarket m(cfg);
        std::vector<sim::L3Event> log;
        m.log = &log;
        m.seed_book();
        m.run_until(6.5 * 3600);  // one trading day of simulated flow
        itch::Encoder enc;
        enc.system_event(0, 'O');
        enc.stock_directory(0, 1, "SIM");
        enc.system_event(1, 'Q');
        for (const auto& e : log) {
            const auto ts = static_cast<std::uint64_t>(e.ts) + 34'200'000'000'000ULL;  // 09:30
            const auto px4 = static_cast<std::uint32_t>(e.price * 100);                    // cents -> Price(4)
            switch (e.type) {
                case sim::L3Type::Add: enc.add_order(ts, 1, e.id, e.side, (std::uint32_t)e.qty, "SIM", px4); break;
                case sim::L3Type::Execute: enc.executed(ts, 1, e.id, (std::uint32_t)e.qty, e.match); break;
                case sim::L3Type::Cancel: enc.cancel(ts, 1, e.id, (std::uint32_t)e.qty); break;
                case sim::L3Type::Delete: enc.del(ts, 1, e.id); break;
                case sim::L3Type::Replace: enc.replace(ts, 1, e.id, e.new_id, (std::uint32_t)e.qty, px4); break;
            }
        }
        enc.system_event(57'600'000'000'000ULL, 'M');
        std::ofstream("sim.itch", std::ios::binary).write(reinterpret_cast<const char*>(enc.buf.data()),
                                                          static_cast<std::streamsize>(enc.buf.size()));
        std::printf("wrote sim.itch: %zu messages, %.1f MB\n", log.size() + 4, enc.buf.size() / 1e6);
        itch::BookBuilder bb;
        const auto t0 = now_ns();
        const auto n = itch::decode_stream(enc.buf.data(), enc.buf.size(), bb);
        const auto t1 = now_ns();
        std::printf("replayed %zu messages in %.1f ms (%.0f ns/msg)\n", n, (t1 - t0) / 1e6, double(t1 - t0) / n);
        std::printf("  adds %llu  execs %llu (%llu shares)  cancels %llu  deletes %llu  replaces %llu\n",
                    (unsigned long long)bb.adds, (unsigned long long)bb.execs, (unsigned long long)bb.executed_shares,
                    (unsigned long long)bb.cancels, (unsigned long long)bb.deletes, (unsigned long long)bb.replaces);
        const auto& book = bb.books.at(1);
        const bool same = book.order_count() == m.book.order_count() && *book.best_bid() == *m.book.best_bid() * 100 &&
                          *book.best_ask() == *m.book.best_ask() * 100;
        std::printf("  rebuilt book matches the exchange's book: %s\n\n  SIM close, top 5 levels ($):\n", same ? "yes" : "NO");
        print_book(book, 10000.0);
        return 0;
    }

    // ---- real file
    const std::size_t max_msgs = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : SIZE_MAX;
    const auto buf = read_file(argv[1], max_msgs == SIZE_MAX ? SIZE_MAX : max_msgs * 50);
    itch::BookBuilder bb;
    struct Counting : itch::Handler {
        itch::BookBuilder& b;
        std::unordered_map<std::uint16_t, std::uint64_t> per;
        std::uint64_t n = 0, max;
        explicit Counting(itch::BookBuilder& bb, std::uint64_t mx) : b(bb), max(mx) {}
        void on_system_event(const itch::SystemEvent& m) override { b.on_system_event(m); }
        void on_stock_directory(const itch::StockDirectory& m) override { b.on_stock_directory(m); }
        void on_add(const itch::AddOrder& m) override { b.on_add(m); ++per[m.h.locate]; }
        void on_executed(const itch::OrderExecuted& m) override { b.on_executed(m); ++per[m.h.locate]; }
        void on_cancel(const itch::OrderCancel& m) override { b.on_cancel(m); ++per[m.h.locate]; }
        void on_delete(const itch::OrderDelete& m) override { b.on_delete(m); ++per[m.h.locate]; }
        void on_replace(const itch::OrderReplace& m) override { b.on_replace(m); ++per[m.h.locate]; }
        void on_trade(const itch::TradeMsg& m) override { b.on_trade(m); }
    } h(bb, max_msgs);
    const auto t0 = now_ns();
    const auto n = itch::decode_stream(buf.data(), buf.size(), h);
    const auto t1 = now_ns();
    std::printf("%zu messages in %.2f s (%.0f ns/msg), %zu symbols\n", n, (t1 - t0) / 1e9, double(t1 - t0) / std::max<std::size_t>(n, 1),
                bb.symbols.size());
    std::vector<std::pair<std::uint64_t, std::uint16_t>> top;
    for (auto& [loc, c] : h.per) top.emplace_back(c, loc);
    std::sort(top.rbegin(), top.rend());
    for (std::size_t i = 0; i < std::min<std::size_t>(5, top.size()); ++i) {
        const auto loc = top[i].second;
        std::printf("\n  %-8s %llu book messages\n", bb.symbols[loc].c_str(), (unsigned long long)top[i].first);
        print_book(bb.books.at(loc), 10000.0, 3);
    }
    return 0;
}
