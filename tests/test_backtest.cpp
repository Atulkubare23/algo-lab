#include "algo/analytics/metrics.hpp"
#include "algo/backtest/engine.hpp"
#include "algo/sim/processes.hpp"
#include "algo/strategy/bar_strategies.hpp"
#include "check.hpp"

using namespace algo;
using bt::Bar;

namespace {
std::vector<Bar> bars_from_closes(const Vec& c) {
    std::vector<Bar> b;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double o = i ? c[i - 1] : c[i];
        b.push_back({static_cast<std::int64_t>(i), o, std::max(o, c[i]), std::min(o, c[i]), c[i], 1e6});
    }
    return b;
}
struct BuyHold : bt::Strategy {
    void on_bar(bt::Context& c) override { if (c.bar() == 0) c.order(0, 100); }
};
// Cheater: decides with today's close, which a correct engine only lets it trade tomorrow.
struct Peeker : bt::Strategy {
    void on_bar(bt::Context& c) override {
        if (c.bar() + 1 >= 400) return;
        // "knows" nothing about the future; trades on today's up move
        const double r = c.bar() ? c.close(0) / c.close(0, 1) - 1 : 0;
        c.target_shares(0, r > 0 ? 100 : 0);
    }
};
}  // namespace

TEST(backtest_buy_and_hold_accounting) {
    const Vec c = {100, 101, 103, 102, 105, 110};
    bt::Engine e({bars_from_closes(c)}, 100000);
    BuyHold s;
    const auto r = e.run(s);
    // order at bar 0 fills at bar 1 open (= 100), then marked to closes
    CHECK(r.fills.size() == 1 && r.fills[0].bar == 1);
    CHECK_NEAR(r.fills[0].price, 100.0, 1e-12);
    CHECK_NEAR(r.equity.back(), 100000 + 100 * (110 - 100), 1e-9);
    CHECK_NEAR(r.equity[0], 100000, 1e-9);
}

TEST(backtest_costs_are_charged_exactly) {
    const Vec c = {100, 100, 100, 100};
    bt::CostModel cm;
    cm.commission_per_share = 0.01;
    cm.half_spread_bps = 5;
    cm.min_commission = 1.0;
    bt::Engine e({bars_from_closes(c)}, 100000, cm);
    BuyHold s;
    const auto r = e.run(s);
    // buy 100 @ 100 * (1 + 5bp) = 100.05, commission max(1.00, 1.0) = 1.0
    CHECK_NEAR(r.fills[0].price, 100.05, 1e-9);
    CHECK_NEAR(r.equity.back(), 100000 - 100 * 0.05 - 1.0, 1e-9);
    CHECK_NEAR(r.total_costs, 6.0, 1e-9);
}

// Look-ahead check 1 (deterministic): prices alternate 100, 101, 100, ... and each bar opens
// at the previous close. A one-bar momentum strategy that buys after an up bar can only
// trade at the NEXT open, so it buys at 101 and is out at 100: exactly -100 per round trip.
// An engine that filled at the decision bar's open would make +100 instead.
TEST(backtest_has_no_lookahead_sawtooth) {
    Vec c;
    for (int i = 0; i < 400; ++i) c.push_back(i % 2 ? 101 : 100);
    bt::Engine e({bars_from_closes(c)}, 1e6);
    Peeker p;
    const auto r = e.run(p);
    int buys = 0;
    for (auto& f : r.fills) if (f.qty > 0) { ++buys; CHECK_NEAR(f.price, 101, 1e-12); }
    CHECK(buys > 150);
    CHECK_NEAR(r.equity.back() - 1e6, -100.0 * buys, 1e-6);
}

// Look-ahead check 2 (statistical): on random walks the same rule has zero expected P&L.
TEST(backtest_has_no_lookahead_random_walk) {
    Rng rng(4);
    double avg = 0;
    const int runs = 200;
    for (int k = 0; k < runs; ++k) {
        const Vec px = sim::gbm(rng, 100, 0, 0.3, 1.0 / 252, 399);
        bt::Engine e({bars_from_closes(px)}, 1e6);
        Peeker p;
        avg += e.run(p).equity.back() - 1e6;
    }
    avg /= runs;
    CHECK(std::abs(avg) < 600);  // ~3 standard errors
}

TEST(backtest_limit_and_stop_fill_rules) {
    // bar1: o=100 h=101 l=95 c=96 ; bar2: gap down open 90
    std::vector<Bar> b = {{0, 100, 100, 100, 100, 1e6}, {1, 100, 101, 95, 96, 1e6}, {2, 90, 92, 89, 91, 1e6}};
    struct S : bt::Strategy {
        void on_bar(bt::Context& c) override {
            if (c.bar() == 0) {
                c.order(0, 10, bt::OType::Limit, 97);         // touched in bar 1 -> fills at 97
                c.order(0, -10, bt::OType::Stop, 98, true);   // sell stop, bar 1 low 95 -> fills at min(open 100, 98) = 98
            }
            if (c.bar() == 1) c.order(0, 10, bt::OType::Limit, 93);  // bar 2 opens 90 below limit -> fills at 90
        }
    } s;
    bt::Engine e({b}, 1e5);
    const auto r = e.run(s);
    CHECK(r.fills.size() == 3);
    CHECK_NEAR(r.fills[0].price, 97, 1e-12);
    CHECK_NEAR(r.fills[1].price, 98, 1e-12);
    CHECK_NEAR(r.fills[2].price, 90, 1e-12);
}

TEST(portfolio_average_cost_realized_pnl) {
    bt::Portfolio p(1, 0);
    p.apply(0, 100, 10, 0);
    p.apply(0, 100, 12, 0);
    CHECK_NEAR(p.pos[0].avg_cost, 11, 1e-12);
    p.apply(0, -150, 13, 0);
    CHECK_NEAR(p.pos[0].realized, 150 * 2, 1e-9);
    p.apply(0, -100, 9, 0);  // flips to -50 @ 9
    CHECK_NEAR(p.pos[0].realized, 300 + 50 * (9 - 11), 1e-9);
    CHECK_NEAR(p.pos[0].qty, -50, 1e-12);
    CHECK_NEAR(p.pos[0].avg_cost, 9, 1e-12);
}

TEST(trend_strategy_profits_only_with_planted_trend) {
    Rng rng(7);
    // regime-switching drift: long trends of +/- 40% annualised
    Vec px{100};
    double mu = 0.4;
    for (int i = 0; i < 3000; ++i) {
        if (i % 250 == 0) mu = -mu;
        px.push_back(px.back() * std::exp((mu - 0.02) / 252 + 0.2 / std::sqrt(252.0) * rng.normal()));
    }
    bt::Engine e({bars_from_closes(px)}, 1e6);
    strat::MaCrossover s(10, 50, true);
    const auto r = e.run(s);
    const auto sm = summarize(r.returns);
    CHECK(sm.sharpe > 0.5);
    // driftless random walk: no edge
    double sr_rw = 0;
    for (int k = 0; k < 10; ++k) {
        const Vec rw = sim::gbm(rng, 100, 0.0, 0.2, 1.0 / 252, 3000);
        bt::Engine e2({bars_from_closes(rw)}, 1e6);
        strat::MaCrossover s2(10, 50, true);
        sr_rw += summarize(e2.run(s2).returns).sharpe / 10;
    }
    CHECK(std::abs(sr_rw) < 0.35);
}

TEST(mean_reversion_profits_on_ou_prices) {
    Rng rng(15);
    const Vec x = sim::ou(rng, 0, 0.15, 0, 0.02, 1.0, 3000);
    Vec px;
    for (double v : x) px.push_back(100 * std::exp(v));
    bt::Engine e({bars_from_closes(px)}, 1e6);
    strat::BollingerReversion s(20, 1.5, 0.0);
    const auto r = e.run(s);
    CHECK(summarize(r.returns).sharpe > 1.0);
}

TEST(pairs_trading_static_and_kalman) {
    Rng rng(23);
    const auto p = sim::cointegrated_pair(rng, 2000, 1.2, 0.3, 8.0, 0.01, 0.01);
    std::vector<Bar> ya, xa;
    Vec yp, xp;
    for (std::size_t i = 0; i < p.y.size(); ++i) { yp.push_back(std::exp(p.y[i])); xp.push_back(std::exp(p.x[i])); }
    strat::PairsTrading::Config cfg;
    cfg.formation = 500;
    strat::PairsTrading s(cfg);
    bt::Engine e({bars_from_closes(yp), bars_from_closes(xp)}, 1e6);
    const auto r = e.run(s);
    CHECK(s.cointegrated());
    CHECK_NEAR(s.beta(), 1.2, 0.08);
    CHECK(summarize(r.returns).sharpe > 1.0);
    cfg.kalman = true;
    cfg.kalman_delta = 1e-7;  // hedge ratio drifts slowly...
    cfg.kalman_ve = 6e-4;     // ...relative to the spread's own variance
    strat::PairsTrading k(cfg);
    bt::Engine e2({bars_from_closes(yp), bars_from_closes(xp)}, 1e6);
    const auto r2 = e2.run(k);
    std::printf("    pairs Sharpe: static %.2f  Kalman %.2f (beta %.3f)\n", summarize(r.returns).sharpe,
                summarize(r2.returns).sharpe, k.beta());
    CHECK_NEAR(k.beta(), 1.2, 0.15);
    CHECK(summarize(r2.returns).sharpe > 0.5);
}

TEST(cross_sectional_momentum_captures_planted_dispersion) {
    Rng rng(41);
    const std::size_t N = 20;
    Vec mu(N);
    for (std::size_t i = 0; i < N; ++i) mu[i] = (static_cast<double>(i) - 9.5) * 0.00008;  // persistent drift spread
    const auto panel = sim::factor_panel(rng, N, 2520, mu);
    std::vector<std::vector<Bar>> data;
    for (auto& s : panel) data.push_back(bars_from_closes(s));
    bt::Engine e(data, 1e6);
    strat::CrossSectionalMomentum s(252, 21, 21, 0.2, 1.0);
    const auto r = e.run(s);
    Vec rr(r.returns.begin() + 260, r.returns.end());
    CHECK(summarize(rr).sharpe > 0.5);
}

TEST(time_series_momentum_vol_targets) {
    Rng rng(43);
    Vec px{100};
    double mu = 0.3;
    for (int i = 0; i < 3000; ++i) {
        if (i % 400 == 0) mu = -mu;
        px.push_back(px.back() * std::exp(mu / 252 + 0.25 / std::sqrt(252.0) * rng.normal()));
    }
    bt::Engine e({bars_from_closes(px)}, 1e6);
    strat::TimeSeriesMomentum s(126, 0.10, 5);
    const auto r = e.run(s);
    Vec rr(r.returns.begin() + 200, r.returns.end());
    const auto sm = summarize(rr);
    CHECK_NEAR(sm.vol, 0.10, 0.03);  // realised vol near target
    CHECK(sm.sharpe > 0.3);
}

TEST(donchian_breakout_runs_and_sizes_by_atr) {
    Rng rng(44);
    const auto bars = sim::bars_from_gbm(rng, 100, 0.3, 0.25, 1500);
    bt::Engine e({bars}, 1e6);
    strat::DonchianBreakout s(20, 10, 0.01);
    const auto r = e.run(s);
    CHECK(r.fills.size() > 10);
    // each entry risks ~1% of equity per ATR: |shares| * ATR ~ 1e4
    for (auto& f : r.fills) CHECK(std::abs(f.qty) * 100 * 0.25 / std::sqrt(252.0) < 2.0e5);
}
