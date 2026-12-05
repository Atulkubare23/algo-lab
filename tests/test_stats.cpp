#include "algo/core/rng.hpp"
#include "algo/sim/hawkes.hpp"
#include "algo/sim/processes.hpp"
#include "algo/stats/regression.hpp"
#include "algo/stats/timeseries.hpp"
#include "check.hpp"

using namespace algo;

TEST(ols_recovers_coefficients_and_se) {
    Rng r(5);
    const std::size_t n = 5000;
    Mat X(n, 3);
    Vec y(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = r.normal(), b = r.normal();
        X(i, 0) = 1; X(i, 1) = a; X(i, 2) = b;
        y[i] = 0.5 + 2.0 * a - 1.0 * b + 0.3 * r.normal();
    }
    const auto o = ols(X, y);
    CHECK_NEAR(o.beta[0], 0.5, 0.02);
    CHECK_NEAR(o.beta[1], 2.0, 0.02);
    CHECK_NEAR(o.beta[2], -1.0, 0.02);
    CHECK_NEAR(std::sqrt(o.sigma2), 0.3, 0.01);
    CHECK_NEAR(o.se[1], 0.3 / std::sqrt(static_cast<double>(n)), 0.001);  // se ~ sigma/sqrt(n) for unit-variance regressor
    CHECK(o.r2 > 0.97);
}

TEST(welford_and_ewma) {
    Rng r(2);
    Welford w;
    Vec v;
    for (int i = 0; i < 10000; ++i) { const double x = r.normal(3, 2); w.add(x); v.push_back(x); }
    CHECK_NEAR(w.mean(), mean(v), 1e-10);
    CHECK_NEAR(w.variance(), variance(v), 1e-8);
    Ewma e = Ewma::from_halflife(10);
    CHECK_NEAR(e.alpha, 1 - std::pow(0.5, 0.1), 1e-15);
    for (int i = 0; i < 500; ++i) e.add(5.0);
    CHECK_NEAR(e.mean(), 5.0, 1e-12);
}

TEST(adf_rejects_stationary_accepts_random_walk) {
    Rng r(8);
    const Vec ar = sim::ou(r, 0, 0.2, 0, 1, 1.0, 1000);  // strongly mean reverting
    const auto a = adf(ar);
    CHECK(a.reject1());
    Vec rw(1000, 0.0);
    for (std::size_t i = 1; i < rw.size(); ++i) rw[i] = rw[i - 1] + r.normal();
    const auto b = adf(rw);
    CHECK(!b.reject5());
    CHECK_NEAR(mackinnon_cv(100000).cv5, -2.8615, 1e-3);  // asymptotic DF 5% value
}

// Size check: under the null (random walk) the 5% test should reject about 5% of the time.
TEST(adf_size_under_null_is_about_5pct) {
    Rng r(12);
    int rej = 0;
    const int trials = 600;
    for (int k = 0; k < trials; ++k) {
        Vec rw(250, 0.0);
        for (std::size_t i = 1; i < rw.size(); ++i) rw[i] = rw[i - 1] + r.normal();
        if (adf(rw, 0).reject5()) ++rej;
    }
    const double rate = static_cast<double>(rej) / trials;
    CHECK(rate > 0.025 && rate < 0.085);
}

TEST(engle_granger_finds_planted_cointegration) {
    Rng r(21);
    const auto p = sim::cointegrated_pair(r, 1500, 1.5, 0.5, 10.0);
    const auto eg = engle_granger(p.y, p.x);
    CHECK(eg.cointegrated5());
    CHECK_NEAR(eg.beta, 1.5, 0.03);
    // two independent random walks: usually not cointegrated
    int false_pos = 0;
    for (int k = 0; k < 40; ++k) {
        Vec a(500, 0.0), b(500, 0.0);
        for (std::size_t i = 1; i < 500; ++i) { a[i] = a[i - 1] + r.normal(); b[i] = b[i - 1] + r.normal(); }
        if (engle_granger(a, b, 0).cointegrated5()) ++false_pos;
    }
    CHECK(false_pos <= 6);  // nominal 5% -> 2 expected
}

TEST(ou_fit_recovers_half_life) {
    Rng r(4);
    const double hl = 15.0;
    const Vec x = sim::ou(r, 0, std::log(2.0) / hl, 1.0, 0.5, 1.0, 20000);
    const auto p = ou_fit(x);
    CHECK_NEAR(p.half_life, hl, 1.5);
    CHECK_NEAR(p.mu, 1.0, 0.1);
    CHECK_NEAR(p.sigma, 0.5, 0.02);
}

TEST(hurst_and_variance_ratio_classify_regimes) {
    Rng r(9);
    Vec rw(20000, 0.0);
    for (std::size_t i = 1; i < rw.size(); ++i) rw[i] = rw[i - 1] + r.normal();
    CHECK_NEAR(hurst(rw), 0.5, 0.05);
    const Vec ou = sim::ou(r, 0, 0.05, 0, 1, 1.0, 20000);
    CHECK(hurst(ou) < 0.35);
    const auto vr_rw = variance_ratio(rw, 10);
    CHECK(std::abs(vr_rw.z) < 3.0);
    const auto vr_ou = variance_ratio(ou, 10);
    CHECK(vr_ou.vr < 0.9 && vr_ou.z < -3.0);
}

TEST(kalman_tracks_moving_hedge_ratio) {
    Rng r(17);
    const std::size_t n = 3000;
    KalmanRegression kf(1e-4, 1e-4);
    double x = 3.0, err_late = 0;
    int cnt = 0;
    for (std::size_t t = 0; t < n; ++t) {
        x += 0.01 * r.normal();
        const double beta = 1.0 + 0.5 * std::sin(static_cast<double>(t) / 500.0);  // slowly varying truth
        const double y = 0.2 + beta * x + 0.01 * r.normal();
        kf.update(x, y);
        if (t > 500) { err_late += std::abs(kf.beta() - beta); ++cnt; }
    }
    CHECK(err_late / cnt < 0.1);
}

TEST(hawkes_simulation_mean_rate_and_mle) {
    Rng r(31);
    const sim::HawkesParams p{0.5, 0.8, 1.2};  // branching 2/3 -> mean rate 1.5
    const double T = 20000;
    const auto ev = sim::hawkes_simulate(r, p, T);
    CHECK_NEAR(ev.size() / T, p.mean_rate(), 0.08);
    const auto f = sim::hawkes_fit(ev, T, {1.0, 0.5, 2.0});
    CHECK_NEAR(f.mu, p.mu, 0.06);
    CHECK_NEAR(f.branching(), p.branching(), 0.04);
    CHECK_NEAR(f.beta, p.beta, 0.15);
    // time-rescaling: compensator increments ~ Exp(1): mean 1, var 1
    const auto inc = sim::hawkes_compensator_increments(ev, p);
    CHECK_NEAR(mean(inc), 1.0, 0.03);
    CHECK_NEAR(variance(inc), 1.0, 0.06);
    CHECK(sim::hawkes_log_likelihood(ev, T, p) > sim::hawkes_log_likelihood(ev, T, {1.5, 0.0001, 1.0}));  // beats Poisson
}
