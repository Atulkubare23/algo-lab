// Univariate Hawkes process with exponential kernel: self-exciting order flow.
//
//   lambda(t) = mu + sum_{t_i < t} alpha exp(-beta (t - t_i))
//
// Trades and order arrivals cluster: each event raises the intensity, which
// decays back to the baseline mu. The branching ratio n = alpha/beta is the
// expected number of "children" per event; n < 1 is needed for stationarity,
// and then the mean rate is mu / (1 - n). Estimates on equity order flow
// typically find n of 0.7-0.9 (Bacry, Mastromatteo & Muzy 2015).
//
//   simulate()        Ogata (1981) thinning
//   log_likelihood()  O(n) recursion (Ozaki 1979)
//   fit()             MLE by Nelder-Mead on log-parameters
//   compensator()     Lambda(t_i) - Lambda(t_{i-1}); iid Exp(1) under the
//                     true model (random time change), the goodness-of-fit test
#pragma once
#include <cmath>
#include <vector>

#include "algo/core/rng.hpp"
#include "algo/stats/optimize.hpp"

namespace algo::sim {

struct HawkesParams {
    double mu = 1.0, alpha = 0.5, beta = 1.0;
    double branching() const { return alpha / beta; }
    double mean_rate() const { return mu / (1.0 - branching()); }
};

inline std::vector<double> hawkes_simulate(Rng& rng, const HawkesParams& p, double T) {
    std::vector<double> ev;
    double t = 0.0;
    double excite = 0.0;  // sum alpha exp(-beta (t - t_i)) at current t
    while (true) {
        const double lam_bar = p.mu + excite;  // intensity only decays until next event: valid bound
        const double w = rng.exponential(lam_bar);
        t += w;
        if (t > T) break;
        excite *= std::exp(-p.beta * w);
        const double lam_t = p.mu + excite;
        if (rng.uniform() * lam_bar <= lam_t) {
            ev.push_back(t);
            excite += p.alpha;
        }
    }
    return ev;
}

inline double hawkes_log_likelihood(const std::vector<double>& t, double T, const HawkesParams& p) {
    double ll = 0.0, A = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (i) A = std::exp(-p.beta * (t[i] - t[i - 1])) * (1.0 + A);
        ll += std::log(p.mu + p.alpha * A);
    }
    double comp = p.mu * T;
    for (double ti : t) comp += (p.alpha / p.beta) * (1.0 - std::exp(-p.beta * (T - ti)));
    return ll - comp;
}

inline std::vector<double> hawkes_compensator_increments(const std::vector<double>& t, const HawkesParams& p) {
    std::vector<double> out;
    double A = 0.0;  // sum exp(-beta (t_{i-1} - t_j)) over j < i-1 ... tracked as excitation at t_{i-1}+
    double prev = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double dt = t[i] - prev;
        // integral of mu + alpha*A*exp(-beta s) over (prev, t_i]
        out.push_back(p.mu * dt + (p.alpha / p.beta) * A * (1.0 - std::exp(-p.beta * dt)));
        A = A * std::exp(-p.beta * dt) + 1.0;
        prev = t[i];
    }
    return out;
}

inline HawkesParams hawkes_fit(const std::vector<double>& t, double T, HawkesParams guess = {}) {
    auto nll = [&](const std::vector<double>& x) {
        HawkesParams p{std::exp(x[0]), std::exp(x[1]), std::exp(x[2])};
        if (p.alpha >= p.beta) return 1e100;  // keep stationary
        return -hawkes_log_likelihood(t, T, p);
    };
    auto r = nelder_mead(nll, {std::log(guess.mu), std::log(guess.alpha), std::log(guess.beta)}, 0.3, 4000, 1e-12);
    return {std::exp(r.x[0]), std::exp(r.x[1]), std::exp(r.x[2])};
}

}  // namespace algo::sim
