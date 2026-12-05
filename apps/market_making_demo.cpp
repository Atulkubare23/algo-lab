// Market making in a simulated limit order book.
//
// Runs a symmetric quoter and Avellaneda-Stoikov at several risk aversions in
// the same zero-intelligence market (same seeds), and writes mm_paths.csv with
// the P&L / inventory / mid paths of one run for plotting.
#include <cstdio>
#include <fstream>

#include "algo/analytics/metrics.hpp"
#include "algo/strategy/market_maker.hpp"

using namespace algo;

struct Agg {
    double pnl = 0, pnl_sd = 0, inv_sd = 0, fills = 0, capture = 0;
};

static strat::MmResult run_one(strat::MmConfig c, std::uint64_t seed) {
    sim::ZiConfig zc;
    zc.seed = seed;
    sim::ZiMarket m(zc);
    m.seed_book();
    m.run_until(30);
    strat::MarketMaker mm(m, c);
    return mm.run();
}

int main() {
    const int seeds = 6;
    strat::MmConfig base;
    base.duration_s = 6 * 3600;  // six hours of simulated trading
    base.sigma = 0.6;
    base.k = 0.6;
    base.tau = 120;

    std::printf("Zero-intelligence book: limit 1/s, market 0.25/s, cancel 4%%/s per order, K=8 ticks; 6h x %d seeds\n\n", seeds);
    std::printf("%-26s %10s %10s %12s %10s %12s\n", "quoter", "P&L/day", "P&L sd", "inv sd(lots)", "fills", "P&L/inv sd");
    auto report = [&](const char* name, strat::MmConfig c) {
        Agg a;
        Vec pnls;
        for (int s = 1; s <= seeds; ++s) {
            const auto r = run_one(c, 100 + s);
            pnls.push_back(r.final_pnl);
            a.inv_sd += r.inv_std() / seeds;
            a.fills += static_cast<double>(r.buys + r.sells) / seeds;
        }
        const double per_day = mean(pnls) * 6.5 / 6.0;
        std::printf("%-26s %10.0f %10.0f %12.2f %10.0f %12.0f\n", name, per_day, stdev(pnls), a.inv_sd, a.fills,
                    per_day / a.inv_sd);
    };
    for (double hs : {1.0, 2.0, 3.0}) {
        auto c = base;
        c.mode = strat::MmConfig::Mode::Symmetric;
        c.half_spread = hs;
        char n[64];
        std::snprintf(n, sizeof n, "symmetric +/-%.0f ticks", hs);
        report(n, c);
    }
    for (double g : {0.005, 0.02, 0.05, 0.1}) {
        auto c = base;
        c.mode = strat::MmConfig::Mode::AvellanedaStoikov;
        c.gamma = g;
        char n[64];
        std::snprintf(n, sizeof n, "Avellaneda-Stoikov g=%.3f", g);
        report(n, c);
    }
    std::printf("\nP&L in ticks x shares (1 tick = $0.01 -> divide by 100 for dollars).\n"
                "Higher gamma skews quotes harder against inventory: inventory risk falls, and so does edge per fill.\n");

    auto c = base;
    c.gamma = 0.02;
    c.duration_s = 3600;
    const auto r = run_one(c, 7);
    std::ofstream f("mm_paths.csv");
    f << "t,pnl,inventory_lots,mid\n";
    for (std::size_t i = 0; i < r.pnl.size(); ++i) f << i << ',' << r.pnl[i] << ',' << r.inventory[i] << ',' << r.mid[i] << '\n';
    std::printf("wrote mm_paths.csv (%zu rows)\n", r.pnl.size());
    return 0;
}
