// Position sizing and portfolio construction.
//
//   kelly_fraction     f* = mu / sigma^2 (continuous Kelly for log-utility);
//                      growth g(f) = r + f mu - f^2 sigma^2 / 2
//   kelly_discrete     f* = p - q / b for a bet paying b:1 with win prob p
//   vol_target_scale   leverage to hit a target volatility from an EWMA estimate
//   inverse_vol        weights proportional to 1/sigma_i
//   risk_parity        equal risk contribution (Maillard, Roncalli & Teiletche 2010)
//                      by cyclical coordinate descent on the convex formulation
//   min_variance       w = S^-1 1 / 1' S^-1 1
//   mean_variance      w = S^-1 mu / gamma (unconstrained)
#pragma once
#include <cmath>
#include <vector>

#include "algo/stats/linalg.hpp"

namespace algo::port {

inline double kelly_fraction(double mu_excess, double sigma) { return mu_excess / (sigma * sigma); }
inline double kelly_growth(double f, double mu_excess, double sigma, double r = 0.0) {
    return r + f * mu_excess - 0.5 * f * f * sigma * sigma;
}
inline double kelly_discrete(double p, double b) { return p - (1 - p) / b; }

inline double vol_target_scale(double est_vol, double target_vol, double max_leverage = 3.0) {
    if (est_vol <= 0) return 0.0;
    return std::min(max_leverage, target_vol / est_vol);
}

inline Vec inverse_vol(const Vec& vols) {
    Vec w(vols.size());
    double s = 0;
    for (std::size_t i = 0; i < w.size(); ++i) { w[i] = 1.0 / vols[i]; s += w[i]; }
    for (auto& x : w) x /= s;
    return w;
}

// Risk contributions RC_i = w_i (S w)_i / sigma_p.
inline Vec risk_contributions(const Mat& S, const Vec& w) {
    const Vec Sw = S * w;
    const double var = dot(w, Sw);
    Vec rc(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) rc[i] = w[i] * Sw[i] / std::sqrt(var);
    return rc;
}

// ERC: minimise 1/2 y'Sy - b' log y, then w = y / sum y. Each coordinate step solves
// S_ii y_i^2 + (Sy)_{-i} y_i - b_i = 0 exactly (positive root).
inline Vec risk_parity(const Mat& S, Vec budget = {}, int iters = 500, double tol = 1e-12) {
    const std::size_t n = S.r;
    if (budget.empty()) budget.assign(n, 1.0 / static_cast<double>(n));
    Vec y(n);
    for (std::size_t i = 0; i < n; ++i) y[i] = 1.0 / std::sqrt(S(i, i));
    for (int it = 0; it < iters; ++it) {
        double change = 0;
        for (std::size_t i = 0; i < n; ++i) {
            double c = 0;
            for (std::size_t j = 0; j < n; ++j) if (j != i) c += S(i, j) * y[j];
            const double a = S(i, i);
            const double yi = (-c + std::sqrt(c * c + 4 * a * budget[i])) / (2 * a);
            change = std::max(change, std::abs(yi - y[i]));
            y[i] = yi;
        }
        if (change < tol) break;
    }
    double s = 0;
    for (double v : y) s += v;
    for (auto& v : y) v /= s;
    return y;
}

inline Vec min_variance(const Mat& S) {
    Vec ones(S.r, 1.0);
    Vec x = solve_spd(S, ones);
    double s = 0;
    for (double v : x) s += v;
    for (auto& v : x) v /= s;
    return x;
}

inline Vec mean_variance(const Mat& S, const Vec& mu, double gamma) {
    Vec x = solve_spd(S, mu);
    for (auto& v : x) v /= gamma;
    return x;
}

}  // namespace algo::port
