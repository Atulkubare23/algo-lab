// Performance measurement and backtest-overfitting statistics.
//
//   summarize()       CAGR, vol, Sharpe, Sortino, max drawdown (+ duration), Calmar,
//                     hit rate, profit factor, skew, kurtosis, VaR/ES
//   psr()             Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012):
//                     P(true SR > SR*) given track length, skew and kurtosis
//   min_track_record  length needed for PSR >= confidence
//   expected_max_sr   E[max SR] of N unskilled trials (False Strategy Theorem)
//   dsr()             Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014):
//                     PSR against the expected max SR of all trials tried
//   bootstrap_sharpe  stationary block bootstrap CI (Politis & Romano 1994)
//   walk_forward      rolling in-sample optimisation, out-of-sample evaluation
// Sharpe ratios inside psr/dsr are PER PERIOD (not annualised), as in the papers.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <vector>

#include "algo/core/rng.hpp"
#include "algo/stats/regression.hpp"

namespace algo {

struct Drawdown {
    double max_dd = 0;          // as a positive fraction
    std::size_t peak = 0, trough = 0, recovery = 0;  // indices; recovery = size if never
    std::size_t longest = 0;    // longest time under water, in periods
};

inline Drawdown drawdown(const Vec& equity) {
    Drawdown d;
    double peak = equity.empty() ? 0 : equity[0];
    std::size_t peak_i = 0, under_start = 0;
    bool under = false;
    for (std::size_t i = 0; i < equity.size(); ++i) {
        if (equity[i] >= peak) {
            if (under) d.longest = std::max(d.longest, i - under_start);
            peak = equity[i];
            peak_i = i;
            under = false;
        } else {
            if (!under) { under = true; under_start = peak_i; }
            const double dd = 1.0 - equity[i] / peak;
            if (dd > d.max_dd) { d.max_dd = dd; d.peak = peak_i; d.trough = i; }
        }
    }
    if (under) d.longest = std::max(d.longest, equity.size() - 1 - under_start);
    d.recovery = equity.size();
    for (std::size_t i = d.trough; i < equity.size(); ++i)
        if (d.max_dd > 0 && equity[i] >= equity[d.peak]) { d.recovery = i; break; }
    return d;
}

inline Vec equity_from_returns(const Vec& r, double start = 1.0) {
    Vec e{start};
    for (double x : r) e.push_back(e.back() * (1 + x));
    return e;
}

struct Summary {
    double total_return = 0, cagr = 0, vol = 0, sharpe = 0, sortino = 0, max_dd = 0, calmar = 0;
    double hit_rate = 0, profit_factor = 0, skew = 0, kurt = 0, var95 = 0, es95 = 0;
    std::size_t n = 0, longest_dd = 0;
};

// r: simple per-period returns; ppy: periods per year; rf: per-period risk-free rate.
inline Summary summarize(const Vec& r, double ppy = 252, double rf = 0.0) {
    Summary s;
    s.n = r.size();
    if (r.size() < 2) return s;
    Vec ex(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) ex[i] = r[i] - rf;
    const double m = mean(ex), sd = stdev(ex);
    const Vec eq = equity_from_returns(r);
    s.total_return = eq.back() - 1;
    s.cagr = std::pow(eq.back(), ppy / static_cast<double>(r.size())) - 1;
    s.vol = sd * std::sqrt(ppy);
    s.sharpe = sd > 0 ? m / sd * std::sqrt(ppy) : 0;
    double dn = 0;
    for (double x : ex) if (x < 0) dn += x * x;
    dn = std::sqrt(dn / static_cast<double>(ex.size()));
    s.sortino = dn > 0 ? m / dn * std::sqrt(ppy) : 0;
    const Drawdown d = drawdown(eq);
    s.max_dd = d.max_dd;
    s.longest_dd = d.longest;
    s.calmar = d.max_dd > 0 ? s.cagr / d.max_dd : 0;
    double wins = 0, gp = 0, gl = 0;
    for (double x : r) {
        if (x > 0) { ++wins; gp += x; }
        else gl -= x;
    }
    s.hit_rate = wins / static_cast<double>(r.size());
    s.profit_factor = gl > 0 ? gp / gl : 0;
    s.skew = skewness(r);
    s.kurt = kurtosis(r);
    s.var95 = -quantile(r, 0.05);
    double es = 0;
    int k = 0;
    for (double x : r) if (x <= -s.var95) { es += x; ++k; }
    s.es95 = k ? -es / k : 0;
    return s;
}

// Per-period Sharpe.
inline double sharpe(const Vec& r) {
    const double sd = stdev(r);
    return sd > 0 ? mean(r) / sd : 0.0;
}

// PSR(SR*) = Phi( (SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) ), g4 non-excess kurtosis.
inline double psr(double sr, double sr_star, std::size_t n, double skew = 0.0, double kurt = 3.0) {
    const double den = std::sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr);
    return norm_cdf((sr - sr_star) * std::sqrt(static_cast<double>(n) - 1.0) / den);
}
inline double psr(const Vec& r, double sr_star = 0.0) {
    return psr(sharpe(r), sr_star, r.size(), skewness(r), kurtosis(r));
}

// MinTRL = 1 + (1 - g3 SR + (g4-1)/4 SR^2) (z_alpha / (SR - SR*))^2.
inline double min_track_record(double sr, double sr_star, double conf = 0.95, double skew = 0.0, double kurt = 3.0) {
    const double z = norm_inv(conf);
    return 1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) * std::pow(z / (sr - sr_star), 2);
}

// E[max of N iid N(0, V) Sharpe estimates] ~ sqrt(V) ((1-g) Z^{-1}(1 - 1/N) + g Z^{-1}(1 - 1/(N e))).
inline double expected_max_sr(std::size_t n_trials, double var_sr) {
    const double g = 0.5772156649015329;  // Euler-Mascheroni
    const double N = static_cast<double>(n_trials);
    return std::sqrt(var_sr) * ((1 - g) * norm_inv(1 - 1 / N) + g * norm_inv(1 - 1 / (N * std::numbers::e)));
}

// DSR = PSR(SR*) with SR* = expected max SR across the trials (per-period Sharpes).
inline double dsr(const Vec& r, const Vec& trial_sharpes) {
    const double sr_star = expected_max_sr(trial_sharpes.size(), variance(trial_sharpes));
    return psr(r, sr_star);
}

struct BootstrapCI {
    double lo = 0, hi = 0, median = 0;
};
// Stationary bootstrap of the annualised Sharpe: random-length blocks (mean block_len) keep autocorrelation.
inline BootstrapCI bootstrap_sharpe(const Vec& r, Rng& rng, int n_boot = 1000, double block_len = 10,
                                    double ppy = 252, double alpha = 0.05) {
    const std::size_t n = r.size();
    Vec sr;
    sr.reserve(n_boot);
    Vec s(n);
    for (int b = 0; b < n_boot; ++b) {
        std::size_t i = static_cast<std::size_t>(rng.uniform_int(0, static_cast<std::int64_t>(n) - 1));
        for (std::size_t k = 0; k < n; ++k) {
            s[k] = r[i];
            i = rng.bernoulli(1.0 / block_len) ? static_cast<std::size_t>(rng.uniform_int(0, static_cast<std::int64_t>(n) - 1))
                                                : (i + 1) % n;
        }
        sr.push_back(sharpe(s) * std::sqrt(ppy));
    }
    return {quantile(sr, alpha / 2), quantile(sr, 1 - alpha / 2), quantile(sr, 0.5)};
}

// Walk-forward: for each window, pick the parameter with the best in-sample score,
// then record its out-of-sample returns. evaluate(param, start, end) -> per-period returns on [start, end).
struct WalkForwardResult {
    Vec oos_returns;
    std::vector<std::size_t> chosen;  // index into params, per fold
    double is_sharpe_avg = 0, oos_sharpe = 0;
};
inline WalkForwardResult walk_forward(std::size_t n, std::size_t train, std::size_t test, std::size_t n_params,
                                      const std::function<Vec(std::size_t, std::size_t, std::size_t)>& evaluate) {
    WalkForwardResult w;
    int folds = 0;
    for (std::size_t s = 0; s + train + test <= n; s += test) {
        double best = -1e100;
        std::size_t bi = 0;
        for (std::size_t p = 0; p < n_params; ++p) {
            const double sc = sharpe(evaluate(p, s, s + train));
            if (sc > best) { best = sc; bi = p; }
        }
        w.is_sharpe_avg += best;
        ++folds;
        w.chosen.push_back(bi);
        const Vec o = evaluate(bi, s + train, s + train + test);
        w.oos_returns.insert(w.oos_returns.end(), o.begin(), o.end());
    }
    if (folds) w.is_sharpe_avg /= folds;
    w.oos_sharpe = sharpe(w.oos_returns);
    return w;
}

}  // namespace algo
