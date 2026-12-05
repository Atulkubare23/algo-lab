// Execution algorithms: how to work a large parent order into child orders.
//
//   AlmgrenChriss     optimal liquidation trajectory trading off impact cost
//                     against price risk (Almgren & Chriss 2000), with the
//                     efficient frontier of (E, V)
//   twap/vwap/pov     the standard broker schedules
//   sqrt_impact       square-root law: I = Y sigma sqrt(Q / ADV)
//                     (Torre/Barra; Toth et al. 2011; Bouchaud et al. 2018)
//   simulate_schedule run a schedule against a synthetic intraday market
//   Shortfall         Perold (1988) implementation shortfall, split into delay,
//                     execution (impact + timing), opportunity cost and fees
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "algo/core/rng.hpp"
#include "algo/sim/processes.hpp"
#include "algo/stats/linalg.hpp"

namespace algo::exec {

// ---------------------------------------------------------------- Almgren-Chriss
// Sell X shares over T, N equal intervals of tau = T/N. Arithmetic price
//   S_k = S_{k-1} + sigma sqrt(tau) xi_k - tau g(n_k / tau),   g(v) = gamma v   (permanent)
// and child k executes at S_{k-1} - h(n_k / tau),               h(v) = eps sgn(v) + eta v (temporary).
// With eta_tilde = eta - gamma tau / 2:
//   E[shortfall] = gamma X^2 / 2 + eps sum|n_k| + (eta_tilde / tau) sum n_k^2
//   Var          = sigma^2 tau sum_{k=1..N} x_k^2      (x_k = holdings after trade k)
// Minimising E + lambda Var gives x_j = X sinh(kappa (T - t_j)) / sinh(kappa T),
// cosh(kappa tau) = 1 + kappa_tilde^2 tau^2 / 2, kappa_tilde^2 = lambda sigma^2 / eta_tilde.
struct AlmgrenChriss {
    // Defaults: the worked example in Almgren & Chriss (2000), section 3.
    double X = 1e6;       // shares to sell
    double T = 5.0;       // horizon (days)
    int N = 5;            // intervals (tau = 1 day)
    double sigma = 0.95;  // $/share/sqrt(day)
    double gamma = 2.5e-7;  // permanent impact $/share per share
    double eta = 2.5e-6;    // temporary impact $/share per (share/day)
    double eps = 0.0625;    // fixed cost $/share (half spread + fees)
    double lambda = 1e-6;   // risk aversion ($^-1)

    double tau() const { return T / N; }
    double eta_tilde() const { return eta - 0.5 * gamma * tau(); }
    double kappa() const {
        const double kt2 = lambda * sigma * sigma / eta_tilde();
        return std::acosh(1.0 + 0.5 * kt2 * tau() * tau()) / tau();
    }
    // Holdings x_0..x_N.
    Vec holdings() const {
        Vec x(N + 1);
        const double k = kappa();
        for (int j = 0; j <= N; ++j) {
            const double tj = j * tau();
            x[j] = (k * T < 1e-10) ? X * (1.0 - tj / T) : X * std::sinh(k * (T - tj)) / std::sinh(k * T);
        }
        x[N] = 0.0;
        return x;
    }
    // Trade list n_1..n_N.
    Vec trades() const { return trades_from(holdings()); }
    static Vec trades_from(const Vec& x) {
        Vec n;
        for (std::size_t j = 1; j < x.size(); ++j) n.push_back(x[j - 1] - x[j]);
        return n;
    }
    double expected_cost(const Vec& x) const {
        double s1 = 0, s2 = 0;
        for (std::size_t j = 1; j < x.size(); ++j) {
            const double n = x[j - 1] - x[j];
            s1 += std::abs(n);
            s2 += n * n;
        }
        return 0.5 * gamma * X * X + eps * s1 + eta_tilde() / tau() * s2;
    }
    double variance(const Vec& x) const {
        double s = 0;
        for (std::size_t j = 1; j < x.size(); ++j) s += x[j] * x[j];
        return sigma * sigma * tau() * s;
    }
    double objective(const Vec& x) const { return expected_cost(x) + lambda * variance(x); }

    // Monte Carlo implementation shortfall (X S0 - capture) under the model dynamics.
    std::pair<double, double> simulate(const Vec& x, Rng& rng, int paths, double S0 = 50.0) const {
        double m = 0, m2 = 0;
        const Vec n = trades_from(x);
        for (int p = 0; p < paths; ++p) {
            double S = S0, capture = 0;
            for (int k = 0; k < N; ++k) {
                const double v = n[k] / tau();
                const double h = (n[k] != 0 ? eps * (n[k] > 0 ? 1 : -1) : 0.0) + eta * v;
                capture += n[k] * (S - h);
                S += sigma * std::sqrt(tau()) * rng.normal() - tau() * gamma * v;
            }
            const double is = X * S0 - capture;
            m += is;
            m2 += is * is;
        }
        m /= paths;
        return {m, std::sqrt(m2 / paths - m * m)};
    }
};

// ---------------------------------------------------------------- schedules
// Fractions of the parent per bucket (sum to 1).
inline Vec twap(std::size_t buckets) { return Vec(buckets, 1.0 / static_cast<double>(buckets)); }
inline Vec vwap(const Vec& volume_profile) {
    double s = 0;
    for (double v : volume_profile) s += v;
    Vec w(volume_profile.size());
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = volume_profile[i] / s;
    return w;
}

// Square-root impact in price-return units: Y sigma_daily sqrt(Q / ADV).
inline double sqrt_impact(double Q, double adv, double sigma_daily, double Y = 0.7) {
    return Y * sigma_daily * std::sqrt(std::abs(Q) / adv);
}

struct ScheduleResult {
    double avg_px = 0;         // our average execution price
    double market_vwap = 0;    // full-day market VWAP
    double arrival = 0;        // price at start
    double filled = 0;
    double slip_vs_arrival_bps = 0;  // + = cost (for a buy)
    double slip_vs_vwap_bps = 0;
    Vec child;                 // shares per bucket
};

enum class Algo { TWAP, VWAP, POV };

// One synthetic day: per-bucket price (GBM) and market volume (profile x ADV x noise).
// A buy of Q shares follows the chosen algorithm; each child pays bucket VWAP plus
// square-root temporary impact on its own bucket participation.
struct IntradayDay {
    Vec px, vol;  // per bucket
};
inline IntradayDay make_day(Rng& rng, std::size_t buckets, double S0, double sigma_daily, double adv,
                            const Vec& profile, double vol_noise = 0.3) {
    IntradayDay d;
    d.px.resize(buckets);
    d.vol.resize(buckets);
    double s = S0;
    const double sd = sigma_daily / std::sqrt(static_cast<double>(buckets));
    for (std::size_t i = 0; i < buckets; ++i) {
        s *= std::exp(sd * rng.normal() - 0.5 * sd * sd);
        d.px[i] = s;
        d.vol[i] = adv * profile[i] * std::exp(vol_noise * rng.normal() - 0.5 * vol_noise * vol_noise);
    }
    return d;
}

inline ScheduleResult simulate_schedule(const IntradayDay& d, double Q, Algo algo, const Vec& profile,
                                        double pov_rate = 0.1, double sigma_daily = 0.02, double impact_Y = 0.0) {
    const std::size_t B = d.px.size();
    ScheduleResult r;
    r.arrival = d.px[0];
    r.child.assign(B, 0.0);
    double mv = 0, mvol = 0, cost = 0, left = Q;
    const Vec w = algo == Algo::TWAP ? twap(B) : vwap(profile);
    for (std::size_t i = 0; i < B && left > 0; ++i) {
        double q;
        if (algo == Algo::POV) q = std::min(left, pov_rate * d.vol[i]);
        else q = std::min(left, Q * w[i]);
        if (i == B - 1 && algo != Algo::POV) q = left;  // clean up
        // temporary impact of this child relative to its own bucket's volume, scaled to daily units
        const double px = d.px[i] * (1.0 + impact_Y * sigma_daily *
                                               std::sqrt(q / (d.vol[i] * static_cast<double>(B))));
        cost += q * px;
        left -= q;
        r.child[i] = q;
        r.filled += q;
    }
    for (std::size_t i = 0; i < B; ++i) { mv += d.px[i] * d.vol[i]; mvol += d.vol[i]; }
    r.market_vwap = mv / mvol;
    r.avg_px = r.filled > 0 ? cost / r.filled : 0;
    r.slip_vs_arrival_bps = 1e4 * (r.avg_px / r.arrival - 1.0);
    r.slip_vs_vwap_bps = 1e4 * (r.avg_px / r.market_vwap - 1.0);
    return r;
}

// ---------------------------------------------------------------- shortfall
// Paper portfolio: buy X at the decision price. Real portfolio: the fills.
// side = +1 buy, -1 sell. All costs positive = bad.
struct ShortfallFill {
    double qty, px;
};
struct Shortfall {
    double delay = 0, execution = 0, opportunity = 0, fees = 0;
    double total() const { return delay + execution + opportunity + fees; }
};
inline Shortfall implementation_shortfall(int side, double X, double decision_px, double arrival_px,
                                          const std::vector<ShortfallFill>& fills, double final_px, double fees = 0.0) {
    Shortfall s;
    double q = 0;
    for (const auto& f : fills) {
        s.execution += side * f.qty * (f.px - arrival_px);
        q += f.qty;
    }
    s.delay = side * q * (arrival_px - decision_px);
    s.opportunity = side * (X - q) * (final_px - decision_px);
    s.fees = fees;
    return s;
}

}  // namespace algo::exec
