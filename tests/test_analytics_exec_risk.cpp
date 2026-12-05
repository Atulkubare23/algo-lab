#include "algo/analytics/metrics.hpp"
#include "algo/execution/execution.hpp"
#include "algo/portfolio/sizing.hpp"
#include "algo/risk/risk.hpp"
#include "algo/sim/zi_market.hpp"
#include "algo/strategy/market_maker.hpp"
#include "check.hpp"

using namespace algo;

// ------------------------------------------------------------------ analytics
TEST(drawdown_and_summary_known_values) {
    const Vec eq = {100, 110, 99, 105, 121, 90, 95};
    const auto d = drawdown(eq);
    CHECK_NEAR(d.max_dd, 1 - 90.0 / 121, 1e-12);
    CHECK(d.peak == 4 && d.trough == 5 && d.recovery == eq.size());
    const Vec r = {0.01, -0.02, 0.03, 0.0, -0.01};
    const auto s = summarize(r, 252);
    CHECK_NEAR(s.total_return, 1.01 * 0.98 * 1.03 * 1.0 * 0.99 - 1, 1e-12);
    CHECK_NEAR(s.hit_rate, 0.4, 1e-12);
    CHECK_NEAR(s.profit_factor, 0.04 / 0.03, 1e-12);
    CHECK_NEAR(s.sharpe, mean(r) / stdev(r) * std::sqrt(252.0), 1e-12);
}

TEST(psr_dsr_mintrl_formulas) {
    // Normal returns (skew 0, kurt 3): PSR(0) = Phi(SR sqrt(n-1) / sqrt(1 + SR^2/2))
    CHECK_NEAR(psr(0.1, 0.0, 252), norm_cdf(0.1 * std::sqrt(251.0) / std::sqrt(1 + 0.005)), 1e-12);
    CHECK_NEAR(psr(0.1, 0.1, 252), 0.5, 1e-12);
    // negative skew and fat tails lower confidence
    CHECK(psr(0.1, 0.0, 252, -1.0, 6.0) < psr(0.1, 0.0, 252));
    // MinTRL inverts PSR: at n = MinTRL, PSR = conf
    const double n = min_track_record(0.08, 0.0, 0.95);
    CHECK_NEAR(psr(0.08, 0.0, static_cast<std::size_t>(std::ceil(n))), 0.95, 0.002);
    // expected max SR grows with trials
    CHECK(expected_max_sr(100, 0.01) > expected_max_sr(10, 0.01));
    CHECK_NEAR(expected_max_sr(1000, 1.0), 3.26, 0.05);  // ~ E[max of 1000 N(0,1)] ≈ 3.24
}

// The point of DSR: pick the best of many random strategies and its plain PSR looks great,
// its DSR does not.
TEST(dsr_deflates_best_of_many_noise_strategies) {
    Rng rng(77);
    const int trials = 200;
    const std::size_t n = 500;
    std::vector<Vec> rets(trials);
    Vec srs;
    std::size_t best = 0;
    for (int k = 0; k < trials; ++k) {
        rets[k].resize(n);
        for (auto& x : rets[k]) x = 0.01 * rng.normal();
        srs.push_back(sharpe(rets[k]));
        if (srs.back() > srs[best]) best = k;
    }
    const double p = psr(rets[best], 0.0);
    const double d = dsr(rets[best], srs);
    std::printf("    best of %d noise strategies: annual SR %.2f, PSR %.3f, DSR %.3f\n", trials,
                srs[best] * std::sqrt(252.0), p, d);
    CHECK(p > 0.95);
    CHECK(d < 0.8);
}

TEST(bootstrap_and_walk_forward) {
    Rng rng(3);
    Vec r(2000);
    for (auto& x : r) x = 0.0005 + 0.01 * rng.normal();
    const auto ci = bootstrap_sharpe(r, rng, 400, 10);
    const double sr = sharpe(r) * std::sqrt(252.0);
    CHECK(ci.lo < sr && sr < ci.hi);
    CHECK(ci.hi - ci.lo > 0.5 && ci.hi - ci.lo < 3.0);  // ~ 2 * 1.96 * sqrt(252/2000)
    // walk-forward on pure noise "parameters": in-sample best looks good, OOS does not
    std::vector<Vec> noise(20, Vec(2000));
    for (auto& v : noise) for (auto& x : v) x = 0.01 * rng.normal();
    const auto wf = walk_forward(2000, 250, 50, noise.size(), [&](std::size_t p, std::size_t a, std::size_t b) {
        return Vec(noise[p].begin() + static_cast<long>(a), noise[p].begin() + static_cast<long>(b));
    });
    CHECK(wf.is_sharpe_avg * std::sqrt(252.0) > 1.0);
    CHECK(std::abs(wf.oos_sharpe * std::sqrt(252.0)) < 1.0);
}

// ------------------------------------------------------------------ execution
TEST(almgren_chriss_closed_form_is_optimal) {
    exec::AlmgrenChriss ac;  // the paper's example parameters
    const Vec x = ac.holdings();
    CHECK_NEAR(x.front(), ac.X, 1e-6);
    CHECK_NEAR(x.back(), 0.0, 1e-9);
    // monotone decreasing for a sale
    for (std::size_t i = 1; i < x.size(); ++i) CHECK(x[i] < x[i - 1]);
    // any perturbation keeping endpoints worsens E + lambda V
    Rng rng(1);
    const double best = ac.objective(x);
    bool all_worse = true;
    for (int k = 0; k < 200; ++k) {
        Vec y = x;
        for (std::size_t j = 1; j + 1 < y.size(); ++j) y[j] += 2000 * rng.normal();
        all_worse &= ac.objective(y) > best;
    }
    CHECK(all_worse);
    // lambda -> 0 gives the linear (TWAP) trajectory
    exec::AlmgrenChriss lin = ac;
    lin.lambda = 1e-14;
    const Vec xl = lin.holdings();
    for (int j = 0; j <= lin.N; ++j) CHECK_NEAR(xl[j], lin.X * (1.0 - static_cast<double>(j) / lin.N), 1.0);
    // more risk aversion: sell faster -> lower variance, higher expected cost
    exec::AlmgrenChriss fast = ac;
    fast.lambda = 1e-5;
    CHECK(fast.variance(fast.holdings()) < ac.variance(x));
    CHECK(fast.expected_cost(fast.holdings()) > ac.expected_cost(x));
}

TEST(almgren_chriss_monte_carlo_matches_formulas) {
    exec::AlmgrenChriss ac;
    Rng rng(9);
    const Vec x = ac.holdings();
    const auto [m, sd] = ac.simulate(x, rng, 40000);
    CHECK_NEAR(m, ac.expected_cost(x), 0.01 * ac.expected_cost(x) + 3 * sd / 200);
    CHECK_NEAR(sd, std::sqrt(ac.variance(x)), 0.02 * sd);
}

TEST(vwap_tracks_market_vwap_better_than_twap) {
    Rng rng(19);
    const std::size_t B = 26;  // 15-minute buckets
    const Vec prof = sim::intraday_volume_profile(B);
    double te_v = 0, te_t = 0, te_p = 0;
    const int days = 400;
    for (int d = 0; d < days; ++d) {
        const auto day = exec::make_day(rng, B, 50, 0.02, 5e6, prof, 0.2);
        te_v += std::pow(exec::simulate_schedule(day, 1e5, exec::Algo::VWAP, prof).slip_vs_vwap_bps, 2);
        te_t += std::pow(exec::simulate_schedule(day, 1e5, exec::Algo::TWAP, prof).slip_vs_vwap_bps, 2);
        te_p += std::pow(exec::simulate_schedule(day, 5e5, exec::Algo::POV, prof, 0.1).slip_vs_vwap_bps, 2);
    }
    te_v = std::sqrt(te_v / days); te_t = std::sqrt(te_t / days); te_p = std::sqrt(te_p / days);
    std::printf("    tracking error vs market VWAP (bps): VWAP %.2f  TWAP %.2f  POV %.2f\n", te_v, te_t, te_p);
    CHECK(te_v < te_t);
    CHECK(te_p < te_t);
}

TEST(sqrt_impact_and_shortfall_identity) {
    CHECK_NEAR(exec::sqrt_impact(1e6, 1e7, 0.02, 1.0), 0.02 * std::sqrt(0.1), 1e-15);
    CHECK_NEAR(exec::sqrt_impact(4e6, 1e7, 0.02) / exec::sqrt_impact(1e6, 1e7, 0.02), 2.0, 1e-12);  // concave
    // buy 1000 decided at 100, arrival 100.2, fills 600 @ 100.5 and 200 @ 100.7, close 101, 200 unfilled
    const auto s = exec::implementation_shortfall(+1, 1000, 100, 100.2, {{600, 100.5}, {200, 100.7}}, 101, 5);
    CHECK_NEAR(s.delay, 800 * 0.2, 1e-9);
    CHECK_NEAR(s.execution, 600 * 0.3 + 200 * 0.5, 1e-9);
    CHECK_NEAR(s.opportunity, 200 * 1.0, 1e-9);
    // identity: total = paper P&L - real P&L
    const double paper = 1000 * (101 - 100);
    const double real = 600 * (101 - 100.5) + 200 * (101 - 100.7) - 5;
    CHECK_NEAR(s.total(), paper - real, 1e-9);
}

// ------------------------------------------------------------------ risk
TEST(pre_trade_risk_checks) {
    risk::Limits l;
    l.max_order_qty = 1000;
    l.max_order_notional = 50000;
    l.collar_bps = 100;
    l.max_position = 1500;
    l.max_msgs = 5;
    risk::PreTradeRisk r(l);
    r.set_reference("AAPL", 40);
    CHECK(r.check_new("AAPL", Side::Buy, 2000, 40, 0) == risk::Check::MaxOrderQty);
    CHECK(r.check_new("AAPL", Side::Buy, 1000, 60, 0) == risk::Check::MaxNotional);
    CHECK(r.check_new("AAPL", Side::Buy, 100, 41, 0) == risk::Check::PriceCollar);   // 250bp away
    CHECK(r.check_new("AAPL", Side::Buy, 1000, 40.2, 0) == risk::Check::Ok);
    CHECK(r.check_new("AAPL", Side::Buy, 600, 40.2, 1) == risk::Check::MaxPosition); // 1000 open + 600 > 1500
    CHECK(r.check_new("AAPL", Side::Sell, 600, 40, 2) == risk::Check::Ok);           // sells counted separately
    for (int i = 0; i < 3; ++i) CHECK(r.check_new("AAPL", Side::Sell, 1, 40, 3) == risk::Check::Ok);
    CHECK(r.check_new("AAPL", Side::Sell, 1, 40, 4) == risk::Check::Throttle);       // 6th msg in 1s
    CHECK(r.check_new("AAPL", Side::Sell, 1, 40, 2'000'000'000) == risk::Check::Ok); // window rolled
    r.on_fill("AAPL", Side::Buy, 1000);
    CHECK(r.sym("AAPL").pos == 1000 && r.sym("AAPL").open_buy == 0);
    r.kill();
    CHECK(r.check_new("AAPL", Side::Sell, 1, 40, 3'000'000'000) == risk::Check::KillSwitch);
}

TEST(position_keeper_fifo) {
    risk::PositionKeeper pk;
    pk.fill(Side::Buy, 100, 10);
    pk.fill(Side::Buy, 100, 12);
    pk.fill(Side::Sell, 150, 13);  // closes 100@10 (+300) and 50@12 (+50)
    CHECK_NEAR(pk.realized(), 350, 1e-9);
    CHECK(pk.position() == 50);
    CHECK_NEAR(pk.avg_price(), 12, 1e-12);
    pk.fill(Side::Sell, 100, 11, 2.0);  // closes 50@12 (-50), opens short 50@11
    CHECK_NEAR(pk.realized(), 300, 1e-9);
    CHECK(pk.position() == -50);
    CHECK_NEAR(pk.unrealized(10), 50, 1e-9);
    CHECK_NEAR(pk.total(10), 300 + 50 - 2, 1e-9);
}

TEST(var_es_estimators) {
    CHECK_NEAR(risk::var_normal(0, 1, 0.99), 2.326347874, 1e-8);
    CHECK_NEAR(risk::es_normal(0, 1, 0.975), 2.337802, 1e-5);  // ES 97.5% ~ VaR 99% (FRTB calibration)
    CHECK_NEAR(risk::var_cornish_fisher(0, 1, 0, 0, 0.99), risk::var_normal(0, 1, 0.99), 1e-12);
    CHECK(risk::var_cornish_fisher(0, 1, -0.5, 3, 0.99) > risk::var_normal(0, 1, 0.99));
    Rng rng(2);
    Vec pnl(200000);
    for (auto& x : pnl) x = rng.normal();
    CHECK_NEAR(risk::var_historical(pnl, 0.99), 2.326, 0.03);
    CHECK_NEAR(risk::es_historical(pnl, 0.99), 2.665, 0.04);
    risk::DrawdownGuard g(100);
    CHECK(g.update(50) && g.update(200) && g.update(120));
    CHECK(!g.update(99));  // 101 below peak
    CHECK(!g.update(300)); // stays tripped
}

// ------------------------------------------------------------------ sizing
TEST(kelly_and_risk_parity) {
    CHECK_NEAR(port::kelly_fraction(0.05, 0.2), 1.25, 1e-12);
    // growth is maximised at f*
    CHECK(port::kelly_growth(1.25, 0.05, 0.2) > port::kelly_growth(1.0, 0.05, 0.2));
    CHECK(port::kelly_growth(1.25, 0.05, 0.2) > port::kelly_growth(1.5, 0.05, 0.2));
    CHECK_NEAR(port::kelly_growth(2.5, 0.05, 0.2), 0.0, 1e-12);  // 2x Kelly: zero growth
    CHECK_NEAR(port::kelly_discrete(0.6, 1.0), 0.2, 1e-12);
    Mat S(3, 3);
    const double v[3] = {0.1, 0.2, 0.3}, rho = 0.3;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) S(i, j) = (i == j ? 1 : rho) * v[i] * v[j];
    const Vec w = port::risk_parity(S);
    const Vec rc = port::risk_contributions(S, w);
    CHECK_NEAR(rc[0], rc[1], 1e-9);
    CHECK_NEAR(rc[1], rc[2], 1e-9);
    CHECK_NEAR(w[0] + w[1] + w[2], 1.0, 1e-12);
    // equal correlation -> ERC = inverse vol
    const Vec iv = port::inverse_vol({0.1, 0.2, 0.3});
    for (int i = 0; i < 3; ++i) CHECK_NEAR(w[i], iv[i], 1e-9);
    const Vec mv = port::min_variance(S);
    double var_mv = dot(mv, S * mv), var_rp = dot(w, S * w);
    CHECK(var_mv <= var_rp + 1e-15);
}

// ------------------------------------------------------------------ market making
TEST(avellaneda_stoikov_quote_formulas) {
    sim::ZiMarket m;
    strat::MmConfig c;
    c.gamma = 0.1; c.sigma = 1.0; c.k = 1.5; c.tau = 1.0;
    strat::MarketMaker mm(m, c);
    const auto [b0, a0] = mm.quotes(100, 0);
    const double d = 0.1 * 1 * 1 + (2 / 0.1) * std::log(1 + 0.1 / 1.5);
    CHECK_NEAR(a0 - b0, d, 1e-12);
    CHECK_NEAR(0.5 * (a0 + b0), 100, 1e-12);
    const auto [b1, a1] = mm.quotes(100, 5);  // long inventory -> quotes skewed down
    CHECK_NEAR(0.5 * (a1 + b1), 100 - 5 * 0.1, 1e-12);
}

TEST(market_maker_in_zi_book_inventory_control) {
    auto run = [](strat::MmConfig::Mode mode, std::uint64_t seed) {
        sim::ZiConfig zc;
        zc.seed = seed;
        sim::ZiMarket m(zc);
        m.seed_book();
        m.run_until(30);
        strat::MmConfig c;
        c.mode = mode;
        c.duration_s = 4000;
        c.half_spread = 2;
        c.gamma = 0.02; c.sigma = 0.6; c.k = 0.6; c.tau = 120;  // A-S flat spread ~4.2 ticks vs symmetric 4
        strat::MarketMaker mm(m, c);
        return mm.run();
    };
    double inv_sym = 0, inv_as = 0, pnl_sym = 0, pnl_as = 0;
    std::int64_t fills = 0, fills_sym = 0;
    for (std::uint64_t s = 1; s <= 4; ++s) {
        const auto a = run(strat::MmConfig::Mode::Symmetric, s);
        const auto b = run(strat::MmConfig::Mode::AvellanedaStoikov, s);
        inv_sym += a.inv_std(); inv_as += b.inv_std();
        pnl_sym += a.final_pnl; pnl_as += b.final_pnl;
        fills += b.buys + b.sells;
        fills_sym += a.buys + a.sells;
    }
    std::printf("    inventory sd (lots): symmetric %.2f  A-S %.2f | P&L symmetric %.0f  A-S %.0f | fills sym %lld A-S %lld\n",
                inv_sym / 4, inv_as / 4, pnl_sym / 4, pnl_as / 4, (long long)fills_sym, (long long)fills);
    CHECK(fills > 400);
    CHECK(fills > fills_sym / 2);  // like-for-like: A-S still trades
    CHECK(inv_as < 0.8 * inv_sym);
}
