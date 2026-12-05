// Descriptive statistics, streaming estimators and least squares.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "algo/stats/linalg.hpp"

namespace algo {

inline double mean(const Vec& x) {
    return x.empty() ? 0.0 : std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
}
inline double variance(const Vec& x, int ddof = 1) {
    if (x.size() <= static_cast<std::size_t>(ddof)) return 0.0;
    const double m = mean(x);
    double s = 0;
    for (double v : x) s += (v - m) * (v - m);
    return s / static_cast<double>(x.size() - ddof);
}
inline double stdev(const Vec& x, int ddof = 1) { return std::sqrt(variance(x, ddof)); }
inline double covariance(const Vec& x, const Vec& y, int ddof = 1) {
    const double mx = mean(x), my = mean(y);
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) s += (x[i] - mx) * (y[i] - my);
    return s / static_cast<double>(x.size() - ddof);
}
inline double correlation(const Vec& x, const Vec& y) { return covariance(x, y) / (stdev(x) * stdev(y)); }
inline double skewness(const Vec& x) {
    const double m = mean(x), s = stdev(x, 0);
    double a = 0;
    for (double v : x) a += std::pow((v - m) / s, 3);
    return a / static_cast<double>(x.size());
}
// Non-excess kurtosis (normal = 3).
inline double kurtosis(const Vec& x) {
    const double m = mean(x), s = stdev(x, 0);
    double a = 0;
    for (double v : x) a += std::pow((v - m) / s, 4);
    return a / static_cast<double>(x.size());
}
inline double quantile(Vec x, double q) {
    if (x.empty()) return 0.0;
    std::sort(x.begin(), x.end());
    const double pos = q * static_cast<double>(x.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = std::min(lo + 1, x.size() - 1);
    return x[lo] + (pos - static_cast<double>(lo)) * (x[hi] - x[lo]);
}
inline double autocorr(const Vec& x, std::size_t lag) {
    const double m = mean(x);
    double num = 0, den = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        den += (x[i] - m) * (x[i] - m);
        if (i >= lag) num += (x[i] - m) * (x[i - lag] - m);
    }
    return num / den;
}
inline Vec diff(const Vec& x) {
    Vec d;
    for (std::size_t i = 1; i < x.size(); ++i) d.push_back(x[i] - x[i - 1]);
    return d;
}
inline Vec log_returns(const Vec& p) {
    Vec r;
    for (std::size_t i = 1; i < p.size(); ++i) r.push_back(std::log(p[i] / p[i - 1]));
    return r;
}
inline Vec simple_returns(const Vec& p) {
    Vec r;
    for (std::size_t i = 1; i < p.size(); ++i) r.push_back(p[i] / p[i - 1] - 1.0);
    return r;
}

// Welford's online mean/variance: one pass, numerically stable.
struct Welford {
    std::size_t n = 0;
    double m = 0, m2 = 0;
    void add(double x) {
        ++n;
        const double d = x - m;
        m += d / static_cast<double>(n);
        m2 += d * (x - m);
    }
    double mean() const { return m; }
    double variance() const { return n > 1 ? m2 / static_cast<double>(n - 1) : 0.0; }
    double stdev() const { return std::sqrt(variance()); }
};

// Exponentially weighted mean and variance (RiskMetrics style), alpha = 1 - lambda.
struct Ewma {
    double alpha;
    double m = 0, v = 0;
    bool init = false;
    explicit Ewma(double a) : alpha(a) {}
    static Ewma from_halflife(double hl) { return Ewma(1.0 - std::exp(std::log(0.5) / hl)); }
    void add(double x) {
        if (!init) { m = x; v = 0; init = true; return; }
        const double d = x - m;
        m += alpha * d;
        v = (1 - alpha) * (v + alpha * d * d);
    }
    double mean() const { return m; }
    double variance() const { return v; }
    double stdev() const { return std::sqrt(v); }
};

// Ordinary least squares y = X b + e.
struct OlsResult {
    Vec beta, se, tstat, resid;
    double sigma2 = 0, r2 = 0;
    std::size_t n = 0, k = 0;
};

// X is n x k (caller adds a column of ones for an intercept).
inline OlsResult ols(const Mat& X, const Vec& y) {
    OlsResult r;
    r.n = X.r;
    r.k = X.c;
    const Mat Xt = transpose(X);
    const Mat XtX = Xt * X;
    const Vec Xty = Xt * y;
    r.beta = solve_spd(XtX, Xty);
    const Vec fit = X * r.beta;
    r.resid.resize(r.n);
    double sse = 0;
    for (std::size_t i = 0; i < r.n; ++i) {
        r.resid[i] = y[i] - fit[i];
        sse += r.resid[i] * r.resid[i];
    }
    r.sigma2 = sse / static_cast<double>(r.n - r.k);
    const Mat inv = inverse_spd(XtX);
    r.se.resize(r.k);
    r.tstat.resize(r.k);
    for (std::size_t j = 0; j < r.k; ++j) {
        r.se[j] = std::sqrt(r.sigma2 * inv(j, j));
        r.tstat[j] = r.beta[j] / r.se[j];
    }
    const double my = mean(y);
    double sst = 0;
    for (double v : y) sst += (v - my) * (v - my);
    r.r2 = sst > 0 ? 1.0 - sse / sst : 0.0;
    return r;
}

// Simple regression y = a + b x.
inline OlsResult ols_simple(const Vec& x, const Vec& y, bool intercept = true) {
    Mat X(x.size(), intercept ? 2 : 1);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (intercept) { X(i, 0) = 1.0; X(i, 1) = x[i]; }
        else X(i, 0) = x[i];
    }
    return ols(X, y);
}

}  // namespace algo
