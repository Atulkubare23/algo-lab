// Market microstructure signals and estimators.
//
//   imbalance, weighted mid    the simplest short-horizon fair-value signals
//   OfiTracker                 order flow imbalance (Cont, Kukanov & Stoikov 2014):
//                              e_n = q^b_n 1{P^b_n >= P^b_{n-1}} - q^b_{n-1} 1{P^b_n <= P^b_{n-1}}
//                                  - q^a_n 1{P^a_n <= P^a_{n-1}} + q^a_{n-1} 1{P^a_n >= P^a_{n-1}}
//                              summed over an interval; dMid ~ OFI / depth
//   MicropriceModel            Stoikov (2018) micro-price: mid + g(imbalance, spread),
//                              estimated from a Markov chain of (imbalance, spread) states
//   tick_rule / lee_ready      trade sign classification
//   roll_spread                effective spread from negative autocovariance (Roll 1984)
//   kyle_lambda                price impact per unit signed volume (Kyle 1985)
//   amihud                     |return| / dollar volume illiquidity (Amihud 2002)
//   vpin                       volume-synchronised probability of informed trading
//                              with bulk volume classification (Easley, Lopez de Prado & O'Hara 2012)
//   realized_variance, bipower realised variance and jump-robust bipower variation (Barndorff-Nielsen & Shephard 2004)
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <tuple>
#include <vector>

#include "algo/core/rng.hpp"
#include "algo/core/types.hpp"
#include "algo/stats/linalg.hpp"
#include "algo/stats/regression.hpp"

namespace algo {

struct Quote {
    double bid = 0, ask = 0, bid_qty = 0, ask_qty = 0;
    double mid() const { return 0.5 * (bid + ask); }
    double spread() const { return ask - bid; }
    // I = Qb / (Qb + Qa): 1 means all size on the bid (buy pressure).
    double imbalance() const { return bid_qty + ask_qty > 0 ? bid_qty / (bid_qty + ask_qty) : 0.5; }
    // Weighted mid: leans toward the side with LESS size (it is likely to be eaten first).
    double weighted_mid() const { const double I = imbalance(); return I * ask + (1 - I) * bid; }
};

// Order flow imbalance at the top of book, one call per quote update.
class OfiTracker {
public:
    double update(const Quote& q) {
        double e = 0.0;
        if (has_) {
            if (q.bid >= p_.bid) e += q.bid_qty;
            if (q.bid <= p_.bid) e -= p_.bid_qty;
            if (q.ask <= p_.ask) e -= q.ask_qty;
            if (q.ask >= p_.ask) e += p_.ask_qty;
        }
        p_ = q;
        has_ = true;
        acc_ += e;
        return e;
    }
    double take() { const double a = acc_; acc_ = 0; return a; }  // OFI since last take()

private:
    Quote p_{};
    bool has_ = false;
    double acc_ = 0;
};

// Stoikov micro-price, discrete version.
// State x = (imbalance bucket i, spread s in ticks). After each observation the
// mid either stays (transition to another state) or moves by dM. With
//   Q  = transitions among states with no mid change,
//   T  = transitions with a mid change (to the post-move state),
//   R  = expected mid change on a move from each state,
// the first-order adjustment is G1 = (I - Q)^{-1} R and higher orders follow
// G_{k+1} = B G_k with B = (I - Q)^{-1} T. micro = mid + sum_k G_k.
// The chain is symmetrised (imbalance i <-> n-1-i, dM -> -dM) as in the paper,
// so the adjustment is antisymmetric around I = 0.5 by construction.
class MicropriceModel {
public:
    MicropriceModel(int n_imb = 10, int max_spread = 2) : nI_(n_imb), nS_(max_spread) {}

    int state(const Quote& q, double tick) const {
        int s = static_cast<int>(std::lround(q.spread() / tick));
        if (s < 1 || s > nS_) return -1;
        int i = std::min(nI_ - 1, static_cast<int>(q.imbalance() * nI_));
        return (s - 1) * nI_ + i;
    }

    // Feed consecutive quote observations (e.g. sampled each event).
    void observe(const Quote& prev, const Quote& next, double tick) {
        const int a = state(prev, tick), b = state(next, tick);
        if (a < 0 || b < 0) return;
        const double dM = (next.mid() - prev.mid()) / tick;
        add(a, b, dM);
        // mirror: imbalance flipped, mid move negated
        add(mirror(a), mirror(b), -dM);
    }

    void fit(int orders = 6) {
        const int n = nI_ * nS_;
        Mat Q(n, n), T(n, n);
        Vec R(n, 0.0);
        for (int a = 0; a < n; ++a) {
            double tot = 0;
            for (auto& [key, c] : cnt_) if (key.a == a) tot += c;
            if (tot == 0) { Q(a, a) = 0.0; continue; }
            for (auto& [key, c] : cnt_) {
                if (key.a != a) continue;
                const double p = c / tot;
                if (key.dm == 0) Q(a, key.b) += p;
                else { T(a, key.b) += p; R[a] += p * key.dm * 0.5; }
            }
        }
        // (I - Q) solve via Gaussian elimination
        Mat IQ = Mat::identity(n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) IQ(i, j) -= Q(i, j);
        auto solve = [&](Mat A, Vec b) {  // partial pivoting
            const int m = n;
            for (int c = 0; c < m; ++c) {
                int piv = c;
                for (int r = c + 1; r < m; ++r) if (std::abs(A(r, c)) > std::abs(A(piv, c))) piv = r;
                if (std::abs(A(piv, c)) < 1e-14) continue;
                if (piv != c) { for (int k = 0; k < m; ++k) std::swap(A(c, k), A(piv, k)); std::swap(b[c], b[piv]); }
                for (int r = 0; r < m; ++r) {
                    if (r == c) continue;
                    const double f = A(r, c) / A(c, c);
                    if (f == 0) continue;
                    for (int k = c; k < m; ++k) A(r, k) -= f * A(c, k);
                    b[r] -= f * b[c];
                }
            }
            for (int c = 0; c < m; ++c) b[c] = std::abs(A(c, c)) < 1e-14 ? 0.0 : b[c] / A(c, c);
            return b;
        };
        Vec G = solve(IQ, R);
        g_ = G;
        for (int k = 1; k < orders; ++k) {
            Vec TG = T * G;
            G = solve(IQ, TG);
            for (int i = 0; i < n; ++i) g_[i] += G[i];
        }
    }

    // Adjustment in ticks for a quote; micro = mid + adjustment * tick.
    double adjustment(const Quote& q, double tick) const {
        const int s = state(q, tick);
        return s < 0 || g_.empty() ? 0.0 : g_[s];
    }
    double microprice(const Quote& q, double tick) const { return q.mid() + adjustment(q, tick) * tick; }
    const Vec& g() const { return g_; }
    int n_imbalance() const { return nI_; }

private:
    struct Key {
        int a, b;
        int dm;  // mid change in half ticks
        bool operator<(const Key& o) const { return std::tie(a, b, dm) < std::tie(o.a, o.b, o.dm); }
    };
    int mirror(int st) const {
        const int s = st / nI_, i = st % nI_;
        return s * nI_ + (nI_ - 1 - i);
    }
    void add(int a, int b, double dM) {
        const int half = static_cast<int>(std::lround(dM * 2));
        if (std::abs(half) > 4) return;  // ignore jumps beyond 2 ticks
        cnt_[{a, b, half}] += 1.0;
    }
    int nI_, nS_;
    std::map<Key, double> cnt_;
    Vec g_;
};

// Tick rule: +1 if price rose versus the last different price, -1 if it fell.
inline std::vector<int> tick_rule(const Vec& px) {
    std::vector<int> s(px.size(), 0);
    int last = 0;
    for (std::size_t i = 1; i < px.size(); ++i) {
        if (px[i] > px[i - 1]) last = 1;
        else if (px[i] < px[i - 1]) last = -1;
        s[i] = last;
    }
    return s;
}
// Lee-Ready: quote rule (above mid = buy) and tick rule at the mid.
inline int lee_ready(double trade_px, double mid, int tick_sign) {
    if (trade_px > mid) return 1;
    if (trade_px < mid) return -1;
    return tick_sign;
}

// Roll (1984): s = 2 sqrt(-Cov(dp_t, dp_{t-1})), 0 if the covariance is positive.
inline double roll_spread(const Vec& px) {
    const Vec d = diff(px);
    Vec a(d.begin() + 1, d.end()), b(d.begin(), d.end() - 1);
    const double c = covariance(a, b);
    return c < 0 ? 2.0 * std::sqrt(-c) : 0.0;
}

// Kyle's lambda: slope of price change on signed order flow.
inline double kyle_lambda(const Vec& dprice, const Vec& signed_volume) {
    return ols_simple(signed_volume, dprice).beta[1];
}

// Amihud illiquidity: mean |r| / dollar volume.
inline double amihud(const Vec& returns, const Vec& dollar_volume) {
    double s = 0;
    for (std::size_t i = 0; i < returns.size(); ++i) s += std::abs(returns[i]) / dollar_volume[i];
    return s / static_cast<double>(returns.size());
}

inline double realized_variance(const Vec& r) {
    double s = 0;
    for (double x : r) s += x * x;
    return s;
}
// (pi/2) sum |r_i||r_{i-1}|: converges to integrated variance even with jumps.
inline double bipower_variation(const Vec& r) {
    double s = 0;
    for (std::size_t i = 1; i < r.size(); ++i) s += std::abs(r[i]) * std::abs(r[i - 1]);
    return std::numbers::pi / 2.0 * s;
}

// VPIN with bulk volume classification. Input: per-time-bar price changes and volumes.
// Bars are poured into equal-volume buckets; within a bar, the buy share is
// Phi(dP / sigma_dP). VPIN = mean over the last n buckets of |V_buy - V_sell| / V_bucket.
inline Vec vpin(const Vec& dprice, const Vec& volume, double bucket_volume, std::size_t window = 50) {
    const double sd = stdev(dprice);
    Vec imbal;  // per bucket |B - S| / V
    double b = 0, s = 0, filled = 0;
    for (std::size_t i = 0; i < dprice.size(); ++i) {
        const double z = sd > 0 ? dprice[i] / sd : 0.0;
        const double pb = norm_cdf(z);
        double v = volume[i];
        while (v > 0) {
            const double take = std::min(v, bucket_volume - filled);
            b += take * pb;
            s += take * (1 - pb);
            filled += take;
            v -= take;
            if (filled >= bucket_volume - 1e-9) {
                imbal.push_back(std::abs(b - s) / bucket_volume);
                b = s = filled = 0;
            }
        }
    }
    Vec out;
    double acc = 0;
    for (std::size_t i = 0; i < imbal.size(); ++i) {
        acc += imbal[i];
        if (i >= window) acc -= imbal[i - window];
        if (i + 1 >= window) out.push_back(acc / static_cast<double>(window));
    }
    return out;
}

}  // namespace algo
