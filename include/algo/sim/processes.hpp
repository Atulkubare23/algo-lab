// Synthetic price generators used for tests, demos and strategy research.
//
// Real data would make results look more impressive, but synthetic data with
// KNOWN properties is what lets a test say "the estimator recovered the true
// half-life" or "the strategy earns money only when the planted edge exists".
#pragma once
#include <cmath>
#include <vector>

#include "algo/core/rng.hpp"
#include "algo/stats/linalg.hpp"

namespace algo::sim {

struct Bar {
    std::int64_t t = 0;  // bar index or timestamp
    double open = 0, high = 0, low = 0, close = 0, volume = 0;
};

// Geometric Brownian motion, n steps of dt (years).
inline Vec gbm(Rng& rng, double s0, double mu, double sigma, double dt, std::size_t n) {
    Vec p(n + 1);
    p[0] = s0;
    const double drift = (mu - 0.5 * sigma * sigma) * dt, vol = sigma * std::sqrt(dt);
    for (std::size_t i = 1; i <= n; ++i) p[i] = p[i - 1] * std::exp(drift + vol * rng.normal());
    return p;
}

// Merton jump diffusion: GBM plus Poisson(lambda dt) jumps with log size N(mj, sj).
inline Vec jump_diffusion(Rng& rng, double s0, double mu, double sigma, double lambda, double mj, double sj,
                          double dt, std::size_t n) {
    Vec p(n + 1);
    p[0] = s0;
    const double k = std::exp(mj + 0.5 * sj * sj) - 1;  // compensator
    for (std::size_t i = 1; i <= n; ++i) {
        double x = (mu - lambda * k - 0.5 * sigma * sigma) * dt + sigma * std::sqrt(dt) * rng.normal();
        const auto nj = rng.poisson(lambda * dt);
        for (std::int64_t j = 0; j < nj; ++j) x += rng.normal(mj, sj);
        p[i] = p[i - 1] * std::exp(x);
    }
    return p;
}

// Exact Ornstein-Uhlenbeck discretisation.
inline Vec ou(Rng& rng, double x0, double theta, double mu, double sigma, double dt, std::size_t n) {
    Vec x(n + 1);
    x[0] = x0;
    const double b = std::exp(-theta * dt);
    const double sd = sigma * std::sqrt((1 - b * b) / (2 * theta));
    for (std::size_t i = 1; i <= n; ++i) x[i] = mu + (x[i - 1] - mu) * b + sd * rng.normal();
    return x;
}

// Two log-price series cointegrated with hedge ratio beta:
// x is a random walk, y = alpha + beta x + spread, spread an OU with half-life hl (steps).
struct Pair {
    Vec x, y, spread;
};
inline Pair cointegrated_pair(Rng& rng, std::size_t n, double beta = 1.5, double alpha = 0.5, double hl = 10.0,
                              double sigma_x = 0.01, double sigma_s = 0.01) {
    Pair p;
    const double theta = std::log(2.0) / hl;
    p.spread = ou(rng, 0.0, theta, 0.0, sigma_s, 1.0, n - 1);
    p.x.resize(n);
    p.y.resize(n);
    double lx = std::log(50.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (i) lx += sigma_x * rng.normal();
        p.x[i] = lx;
        p.y[i] = alpha + beta * lx + p.spread[i];
    }
    return p;
}

// Daily OHLCV bars from a GBM with intrabar path (n_sub steps) and lognormal volume.
inline std::vector<Bar> bars_from_gbm(Rng& rng, double s0, double mu, double sigma, std::size_t n_bars,
                                      int n_sub = 16, double dt = 1.0 / 252) {
    std::vector<Bar> out;
    out.reserve(n_bars);
    double s = s0;
    const double h = dt / n_sub;
    for (std::size_t b = 0; b < n_bars; ++b) {
        Bar bar;
        bar.t = static_cast<std::int64_t>(b);
        bar.open = bar.high = bar.low = s;
        for (int k = 0; k < n_sub; ++k) {
            s *= std::exp((mu - 0.5 * sigma * sigma) * h + sigma * std::sqrt(h) * rng.normal());
            bar.high = std::max(bar.high, s);
            bar.low = std::min(bar.low, s);
        }
        bar.close = s;
        bar.volume = std::round(1e6 * std::exp(0.3 * rng.normal()));
        out.push_back(bar);
    }
    return out;
}

// A panel of N assets: r_i = mu_i + beta_i f + eps_i (one market factor).
// mu_i can carry a planted cross-sectional edge. Returns prices [asset][t].
inline std::vector<Vec> factor_panel(Rng& rng, std::size_t n_assets, std::size_t n, const Vec& mu_daily,
                                     double market_vol = 0.01, double idio_vol = 0.015) {
    std::vector<Vec> px(n_assets, Vec(n + 1, 100.0));
    Vec beta(n_assets);
    for (auto& b : beta) b = 0.7 + 0.6 * rng.uniform();
    for (std::size_t t = 1; t <= n; ++t) {
        const double f = market_vol * rng.normal();
        for (std::size_t i = 0; i < n_assets; ++i) {
            const double r = mu_daily[i] + beta[i] * f + idio_vol * rng.normal();
            px[i][t] = px[i][t - 1] * std::exp(r);
        }
    }
    return px;
}

// Roll (1984) model: efficient price m_t random walk, trades at m_t + q_t s/2 with q_t = +/-1 iid.
// Observed price changes have autocovariance -s^2/4, so s = 2 sqrt(-cov).
inline Vec roll_prices(Rng& rng, std::size_t n, double spread, double sigma, double m0 = 100.0) {
    Vec p(n);
    double m = m0;
    for (std::size_t i = 0; i < n; ++i) {
        m += sigma * rng.normal();
        p[i] = m + (rng.bernoulli(0.5) ? 0.5 : -0.5) * spread;
    }
    return p;
}

// U-shaped intraday volume profile over n buckets (heavier at open and close), sums to 1.
inline Vec intraday_volume_profile(std::size_t n) {
    Vec w(n);
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (i + 0.5) / static_cast<double>(n);
        w[i] = 1.0 + 3.0 * std::pow(2 * x - 1, 4) + 1.5 * std::exp(-x * 20) + 1.0 * std::exp(-(1 - x) * 25);
        s += w[i];
    }
    for (auto& v : w) v /= s;
    return w;
}

}  // namespace algo::sim
