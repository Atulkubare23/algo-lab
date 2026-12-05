// Strategy research demo: every bar strategy, honest costs, overfitting statistics.
//
//   backtest_demo                synthetic markets with known structure
//   backtest_demo prices.csv     trend / mean-reversion / TSMOM on your own daily
//                                OHLCV file (Date,Open,High,Low,Close[,Adj Close],Volume)
#include <cstdio>
#include <string>

#include "algo/analytics/metrics.hpp"
#include "algo/backtest/csv.hpp"
#include "algo/backtest/engine.hpp"
#include "algo/sim/processes.hpp"
#include "algo/strategy/bar_strategies.hpp"

using namespace algo;
using bt::Bar;

static std::vector<Bar> to_bars(const Vec& c) {
    std::vector<Bar> b;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double o = i ? c[i - 1] : c[i];
        b.push_back({(std::int64_t)i, o, std::max(o, c[i]) * 1.002, std::min(o, c[i]) * 0.998, c[i], 1e6});
    }
    return b;
}

static void header() {
    std::printf("%-34s %7s %7s %7s %7s %7s %7s %8s\n", "strategy", "CAGR", "vol", "Sharpe", "Sortino", "maxDD", "PSR(0)",
                "turnover");
}
static void row(const char* name, const bt::Result& r, std::size_t skip = 0) {
    Vec rr(r.returns.begin() + static_cast<long>(std::min(skip, r.returns.size())), r.returns.end());
    const auto s = summarize(rr);
    std::printf("%-34s %6.1f%% %6.1f%% %7.2f %7.2f %6.1f%% %7.3f %7.1fx\n", name, 100 * s.cagr, 100 * s.vol, s.sharpe,
                s.sortino, 100 * s.max_dd, psr(rr), r.annual_turnover);
}

int main(int argc, char** argv) {
    bt::CostModel cost;
    cost.commission_bps = 0.5;
    cost.half_spread_bps = 2.0;
    cost.slippage_bps = 1.0;
    cost.borrow_bps_annual = 30;

    if (argc > 1) {
        std::vector<std::string> dates;
        const auto bars = bt::load_csv(argv[1], &dates);
        std::printf("%s: %zu bars", argv[1], bars.size());
        if (!dates.empty()) std::printf(" (%s .. %s)", dates.front().c_str(), dates.back().c_str());
        std::printf("\ncosts: 0.5bp commission + 2bp half-spread + 1bp slippage\n\n");
        header();
        struct BH : bt::Strategy { void on_bar(bt::Context& c) override { c.target_weight(0, 1.0); } } bh;
        { bt::Engine e({bars}, 1e6, cost); row("buy and hold", e.run(bh)); }
        { bt::Engine e({bars}, 1e6, cost); strat::MaCrossover s(50, 200); row("MA 50/200 long-only", e.run(s)); }
        { bt::Engine e({bars}, 1e6, cost); strat::DonchianBreakout s(55, 20, 0.01); row("Donchian 55/20 (ATR sized)", e.run(s)); }
        { bt::Engine e({bars}, 1e6, cost); strat::BollingerReversion s(20, 2.0); row("Bollinger 20/2 reversion", e.run(s)); }
        { bt::Engine e({bars}, 1e6, cost); strat::TimeSeriesMomentum s(252, 0.10, 21); row("TSMOM 12m, 10% vol target", e.run(s), 252); }
        return 0;
    }

    Rng rng(2026);
    std::printf("Synthetic markets (10 years daily); costs 0.5bp + 2bp half-spread + 1bp slippage, 30bp borrow\n\n");
    header();

    // 1. trending market (regime-switching drift)
    Vec trend{100};
    double mu = 0.35;
    for (int i = 0; i < 2520; ++i) {
        if (i % 300 == 0) mu = -mu;
        trend.push_back(trend.back() * std::exp(mu / 252 + 0.18 / std::sqrt(252.0) * rng.normal()));
    }
    { bt::Engine e({to_bars(trend)}, 1e6, cost); strat::MaCrossover s(20, 100, true); row("trend mkt: MA 20/100 long-short", e.run(s)); }
    { bt::Engine e({to_bars(trend)}, 1e6, cost); strat::DonchianBreakout s(20, 10, 0.01); row("trend mkt: Donchian 20/10", e.run(s)); }
    { bt::Engine e({to_bars(trend)}, 1e6, cost); strat::TimeSeriesMomentum s(126, 0.10, 5); row("trend mkt: TSMOM 6m 10% vol", e.run(s), 130); }
    { bt::Engine e({to_bars(trend)}, 1e6, cost); strat::BollingerReversion s(20, 2.0); row("trend mkt: Bollinger reversion", e.run(s)); }

    // 2. mean-reverting market
    Vec mr;
    for (double v : sim::ou(rng, 0, 0.1, 0, 0.015, 1.0, 2520)) mr.push_back(100 * std::exp(v));
    { bt::Engine e({to_bars(mr)}, 1e6, cost); strat::BollingerReversion s(20, 1.5); row("MR mkt: Bollinger 20/1.5", e.run(s)); }
    { bt::Engine e({to_bars(mr)}, 1e6, cost); strat::MaCrossover s(20, 100, true); row("MR mkt: MA 20/100 long-short", e.run(s)); }

    // 3. pairs
    const auto p = sim::cointegrated_pair(rng, 2520, 1.3, 0.2, 12, 0.012, 0.01);
    Vec yp, xp;
    for (std::size_t i = 0; i < p.y.size(); ++i) { yp.push_back(std::exp(p.y[i])); xp.push_back(std::exp(p.x[i])); }
    {
        strat::PairsTrading::Config c;
        strat::PairsTrading s(c);
        bt::Engine e({to_bars(yp), to_bars(xp)}, 1e6, cost);
        const auto r = e.run(s);
        char name[64];
        std::snprintf(name, sizeof name, "pairs: Engle-Granger (b=%.2f)", s.beta());
        row(name, r, 250);
    }
    {
        strat::PairsTrading::Config c;
        c.kalman = true;
        strat::PairsTrading s(c);
        bt::Engine e({to_bars(yp), to_bars(xp)}, 1e6, cost);
        row("pairs: Kalman hedge ratio", e.run(s), 30);
    }

    // 4. cross-section with a planted momentum premium
    const std::size_t N = 30;
    Vec mus(N);
    for (std::size_t i = 0; i < N; ++i) mus[i] = (static_cast<double>(i) - 14.5) * 0.00005;
    const auto panel = sim::factor_panel(rng, N, 2520, mus);
    std::vector<std::vector<Bar>> data;
    for (auto& s : panel) data.push_back(to_bars(s));
    { bt::Engine e(data, 1e6, cost); strat::CrossSectionalMomentum s(252, 21, 21, 0.2, 1.0); row("30 stocks: XS momentum 12-1", e.run(s), 260); }

    // 5. overfitting: best of 100 random MA parameter pairs on a driftless random walk
    std::printf("\nOverfitting check: 100 MA(fast, slow) pairs on a driftless random walk\n");
    const Vec rw = sim::gbm(rng, 100, 0.0, 0.2, 1.0 / 252, 2520);
    Vec srs;
    bt::Result best_r;
    double best = -1e9;
    int bf = 0, bs = 0;
    for (int f = 5; f <= 50; f += 5)
        for (int s = 60; s <= 240; s += 20) {
            bt::Engine e({to_bars(rw)}, 1e6, cost);
            strat::MaCrossover st(f, s, true);
            auto r = e.run(st);
            Vec rr(r.returns.begin() + 240, r.returns.end());
            const double sr = sharpe(rr);
            srs.push_back(sr);
            if (sr > best) { best = sr; best_r = r; bf = f; bs = s; }
        }
    Vec rr(best_r.returns.begin() + 240, best_r.returns.end());
    std::printf("  best: MA(%d,%d) annual Sharpe %.2f   PSR %.3f   DSR %.3f   (DSR < 0.95: not significant)\n", bf, bs,
                best * std::sqrt(252.0), psr(rr), dsr(rr, srs));
    return 0;
}
