// Microstructure research on the simulated book: what the book says about the next move.
//
//   * stylised facts of the zero-intelligence market (spread, depth, trade sign autocorrelation)
//   * OFI regression (Cont-Kukanov-Stoikov) at several horizons
//   * the fitted Stoikov micro-price adjustment table
//   * a Hawkes process fitted to the market-order arrival times
#include <cstdio>

#include "algo/signals/microstructure.hpp"
#include "algo/sim/hawkes.hpp"
#include "algo/sim/zi_market.hpp"
#include "algo/stats/regression.hpp"

using namespace algo;

int main() {
    sim::ZiConfig cfg;
    cfg.seed = 314;
    sim::ZiMarket m(cfg);
    m.seed_book();
    m.run_until(60);

    auto quote = [&] {
        return Quote{static_cast<double>(*m.book.best_bid()), static_cast<double>(*m.book.best_ask()),
                     static_cast<double>(m.book.best_bid_qty()), static_cast<double>(m.book.best_ask_qty())};
    };
    std::vector<Quote> qs;
    std::vector<double> qt;
    std::vector<double> mo_times;
    Vec spreads, depth1;
    std::vector<int> signs;
    const double T0 = m.t, T = 20000;
    while (m.t < T0 + T) {
        const int kind = m.step();
        if (!m.book.best_bid() || !m.book.best_ask()) continue;
        const Quote q = quote();
        qs.push_back(q);
        qt.push_back(m.t);
        spreads.push_back(q.spread());
        depth1.push_back(q.bid_qty + q.ask_qty);
        if (kind == 1 && !m.events.trades.empty()) {
            mo_times.push_back(m.t - T0);
            signs.push_back(m.events.trades.front().taker_side == Side::Buy ? 1 : -1);
        }
    }
    std::printf("Simulated %.0f s: %zu quote updates, %zu market orders\n", T, qs.size(), mo_times.size());
    std::printf("  mean spread %.2f ticks (1 tick %.0f%% of the time), mean top-of-book depth %.0f shares\n",
                mean(spreads), 100.0 * std::count_if(spreads.begin(), spreads.end(), [](double s) { return s == 1; }) / spreads.size(),
                mean(depth1));
    Vec sg(signs.begin(), signs.end());
    std::printf("  trade-sign autocorrelation lag 1: %.3f (ZI flow is memoryless; real markets ~0.3-0.6, long memory)\n\n",
                autocorr(sg, 1));

    // OFI regressions at several horizons
    std::printf("OFI regression  dMid = a + b * OFI  (Cont, Kukanov & Stoikov 2014)\n");
    std::printf("%10s %12s %8s %8s\n", "horizon s", "b (tick/sh)", "t-stat", "R2");
    for (double h : {1.0, 5.0, 10.0, 30.0}) {
        OfiTracker ofi;
        Vec x, y;
        double next = qt.front() + h, mid0 = qs.front().mid();
        ofi.update(qs.front());
        for (std::size_t i = 1; i < qs.size(); ++i) {
            ofi.update(qs[i]);
            if (qt[i] >= next) {
                x.push_back(ofi.take());
                y.push_back(qs[i].mid() - mid0);
                mid0 = qs[i].mid();
                next += h;
            }
        }
        const auto o = ols_simple(x, y);
        std::printf("%10.0f %12.5f %8.1f %8.2f\n", h, o.beta[1], o.tstat[1], o.r2);
    }

    // micro-price
    MicropriceModel mp(10, 2);
    for (std::size_t i = 1; i < qs.size(); ++i) mp.observe(qs[i - 1], qs[i], 1.0);
    mp.fit(6);
    std::printf("\nStoikov micro-price adjustment g(I) in ticks, spread = 1 tick:\n  I  ");
    for (int i = 0; i < 10; ++i) std::printf("%6.2f", (i + 0.5) / 10);
    std::printf("\n  g  ");
    for (int i = 0; i < 10; ++i) std::printf("%6.3f", mp.g()[i]);
    std::printf("\n  (weighted mid would give I - 0.5:");
    for (int i = 0; i < 10; ++i) std::printf("%6.2f", (i + 0.5) / 10 - 0.5);
    std::printf(")\n");

    // Hawkes fit to market order arrivals
    const auto hp = sim::hawkes_fit(mo_times, T, {0.3, 0.1, 1.0});
    std::printf("\nHawkes fit to market-order times: mu=%.3f alpha=%.3f beta=%.3f branching=%.3f\n", hp.mu, hp.alpha,
                hp.beta, hp.branching());
    std::printf("  (the ZI market sends market orders as a Poisson process at 0.5/s, so branching ~ 0 is the right answer)\n");
    Rng rng(1);
    const sim::HawkesParams truth{0.2, 0.6, 1.0};
    const auto ev = sim::hawkes_simulate(rng, truth, 20000);
    const auto fit = sim::hawkes_fit(ev, 20000, {0.5, 0.2, 2.0});
    std::printf("  on a simulated Hawkes (mu 0.2, alpha 0.6, beta 1.0): mu=%.3f alpha=%.3f beta=%.3f\n", fit.mu, fit.alpha, fit.beta);
    return 0;
}
