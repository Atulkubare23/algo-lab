#include "algo/core/rng.hpp"
#include "algo/signals/indicators.hpp"
#include "algo/signals/microstructure.hpp"
#include "algo/sim/processes.hpp"
#include "algo/sim/zi_market.hpp"
#include "check.hpp"

using namespace algo;

TEST(indicators_match_naive_recomputation) {
    Rng r(1);
    const Vec p = sim::gbm(r, 100, 0.05, 0.3, 1.0 / 252, 600);
    Sma sma(20);
    RollingStats rs(20);
    Donchian dc(20);
    bool ok_sma = true, ok_sd = true, ok_dc = true;
    for (std::size_t i = 0; i < p.size(); ++i) {
        sma.update(p[i]);
        rs.update(p[i]);
        dc.update(p[i], p[i]);
        if (i >= 19) {
            Vec w(p.begin() + static_cast<long>(i) - 19, p.begin() + static_cast<long>(i) + 1);
            ok_sma &= std::abs(sma.value() - mean(w)) < 1e-9;
            ok_sd &= std::abs(rs.stdev() - stdev(w)) < 1e-7;
            ok_dc &= dc.upper() == *std::max_element(w.begin(), w.end()) && dc.lower() == *std::min_element(w.begin(), w.end());
        }
    }
    CHECK(ok_sma);
    CHECK(ok_sd);
    CHECK(ok_dc);
}

TEST(ema_rsi_macd_atr_basic_properties) {
    Ema e(9);
    for (int i = 0; i < 200; ++i) e.update(10.0);
    CHECK_NEAR(e.value(), 10.0, 1e-12);
    Rsi up(14), dn(14);
    for (int i = 0; i < 50; ++i) { up.update(100 + i); dn.update(100 - i); }
    CHECK_NEAR(up.value(), 100.0, 1e-9);
    CHECK_NEAR(dn.value(), 0.0, 1e-9);
    // Wilder's textbook example would need his data; check the 50/50 alternating case instead
    Rsi alt(14);
    for (int i = 0; i < 400; ++i) alt.update(i % 2 ? 101 : 100);
    CHECK_NEAR(alt.value(), 50.0, 2.0);
    Macd m;
    for (int i = 0; i < 300; ++i) m.update(100 + 0.5 * i);  // steady uptrend -> MACD positive, converges
    CHECK(m.macd > 0);
    CHECK_NEAR(m.histogram(), 0.0, 1e-3);
    Atr atr(14);
    for (int i = 0; i < 100; ++i) atr.update(102, 98, 100);
    CHECK_NEAR(atr.value(), 4.0, 1e-9);
}

TEST(ofi_definition_cases) {
    OfiTracker o;
    o.update({100, 101, 500, 400});
    // bid size up at same price: +100 (e = q_b - q_b_prev)
    CHECK_NEAR(o.update({100, 101, 600, 400}), 100, 0);
    // bid price improves: + new bid size
    CHECK_NEAR(o.update({100.5, 101, 200, 400}), 200, 0);
    // ask depleted and moves up: + previous ask size
    CHECK_NEAR(o.update({100.5, 101.5, 200, 300}), 400, 0);
    // ask size grows at same price: -100
    CHECK_NEAR(o.update({100.5, 101.5, 200, 400}), -100, 0);
}

TEST(roll_spread_recovers_true_spread) {
    Rng r(3);
    const Vec p = sim::roll_prices(r, 200000, 0.10, 0.02);
    CHECK_NEAR(roll_spread(p), 0.10, 0.005);
}

TEST(realized_vs_bipower_with_jumps) {
    Rng r(6);
    const double sigma = 0.02;
    const int n = 23400;  // 1-second returns over a day
    Vec ret(n);
    for (int i = 0; i < n; ++i) ret[i] = sigma / std::sqrt(static_cast<double>(n)) * r.normal();
    CHECK_NEAR(realized_variance(ret), sigma * sigma, 0.05 * sigma * sigma);
    CHECK_NEAR(bipower_variation(ret), sigma * sigma, 0.06 * sigma * sigma);
    ret[n / 2] += 0.03;  // a 3% jump
    CHECK(realized_variance(ret) > sigma * sigma + 0.0008);   // RV absorbs jump^2 = 0.0009
    CHECK_NEAR(bipower_variation(ret), sigma * sigma, 0.1 * sigma * sigma);  // BV is robust
}

TEST(kyle_lambda_and_amihud) {
    Rng r(10);
    Vec dp, sv, ret, dv;
    for (int i = 0; i < 5000; ++i) {
        const double flow = r.normal(0, 1000);
        sv.push_back(flow);
        dp.push_back(2e-4 * flow + 0.05 * r.normal());
        ret.push_back(0.01 * r.normal());
        dv.push_back(1e6);
    }
    CHECK_NEAR(kyle_lambda(dp, sv), 2e-4, 1e-5);
    CHECK_NEAR(amihud(ret, dv), 0.01 * std::sqrt(2 / std::numbers::pi) / 1e6, 2e-10);
}

TEST(vpin_higher_for_one_sided_flow) {
    Rng r(14);
    Vec dp_bal, dp_tox, vol(4000, 1000.0);
    for (int i = 0; i < 4000; ++i) {
        dp_bal.push_back(r.normal());
        dp_tox.push_back(r.normal() + (i % 200 < 100 ? 1.5 : -1.5));  // persistent one-way pressure
    }
    const Vec a = vpin(dp_bal, vol, 10000, 50), b = vpin(dp_tox, vol, 10000, 50);
    CHECK(!a.empty() && !b.empty());
    CHECK(mean(b) > mean(a) + 0.1);
    for (double v : b) CHECK(v >= 0 && v <= 1);
}

// Microprice fitted on ZI book data: antisymmetric in imbalance, increasing in it,
// and a better predictor of the mid a few events ahead than the mid itself.
TEST(microprice_on_zero_intelligence_book) {
    sim::ZiConfig cfg;
    cfg.seed = 5;
    sim::ZiMarket m(cfg);
    m.seed_book();
    m.run_until(50);
    auto quote = [&] {
        return Quote{static_cast<double>(*m.book.best_bid()), static_cast<double>(*m.book.best_ask()),
                     static_cast<double>(m.book.best_bid_qty()), static_cast<double>(m.book.best_ask_qty())};
    };
    MicropriceModel mp(6, 2);
    std::vector<Quote> qs;
    for (int i = 0; i < 400000; ++i) {
        m.step();
        if (m.book.best_bid() && m.book.best_ask()) qs.push_back(quote());
    }
    const std::size_t half = qs.size() / 2;
    for (std::size_t i = 1; i < half; ++i) mp.observe(qs[i - 1], qs[i], 1.0);
    mp.fit(6);
    const Vec& g = mp.g();
    // spread-1 states: antisymmetric and increasing
    CHECK_NEAR(g[0] + g[5], 0.0, 1e-9);
    CHECK(g[0] < g[2] && g[2] < g[3] && g[3] < g[5]);
    CHECK(g[5] > 0.05);
    // out of sample: predict mid 20 quotes ahead
    double e_mid = 0, e_micro = 0, e_wmid = 0;
    int n = 0;
    for (std::size_t i = half; i + 20 < qs.size(); ++i) {
        if (qs[i].spread() > 2) continue;
        const double fut = qs[i + 20].mid();
        e_mid += std::pow(fut - qs[i].mid(), 2);
        e_micro += std::pow(fut - mp.microprice(qs[i], 1.0), 2);
        e_wmid += std::pow(fut - qs[i].weighted_mid(), 2);
        ++n;
    }
    std::printf("    MSE vs mid 20 quotes ahead: mid %.4f  weighted-mid %.4f  micro %.4f\n", e_mid / n, e_wmid / n, e_micro / n);
    CHECK(e_micro < e_mid);
}

// OFI explains contemporaneous mid changes on the simulated book (Cont-Kukanov-Stoikov).
TEST(ofi_explains_mid_changes_on_zi_book) {
    sim::ZiConfig cfg;
    cfg.seed = 8;
    sim::ZiMarket m(cfg);
    m.seed_book();
    m.run_until(20);
    OfiTracker ofi;
    auto q = [&] {
        return Quote{static_cast<double>(*m.book.best_bid()), static_cast<double>(*m.book.best_ask()),
                     static_cast<double>(m.book.best_bid_qty()), static_cast<double>(m.book.best_ask_qty())};
    };
    Vec x, y;
    ofi.update(q());
    double mid0 = q().mid(), next = m.t + 10;
    while (m.t < 20 + 20000) {
        m.step();
        if (!m.book.best_bid() || !m.book.best_ask()) continue;
        ofi.update(q());
        if (m.t >= next) {
            x.push_back(ofi.take());
            y.push_back(q().mid() - mid0);
            mid0 = q().mid();
            next += 10;
        }
    }
    const auto o = ols_simple(x, y);
    std::printf("    OFI regression: slope %.5f ticks/share, t %.1f, R2 %.2f (n=%zu)\n", o.beta[1], o.tstat[1], o.r2, x.size());
    CHECK(o.beta[1] > 0);
    CHECK(o.tstat[1] > 10);
    CHECK(o.r2 > 0.2);
}
