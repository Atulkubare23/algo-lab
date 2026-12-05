// Stationarity, cointegration and mean-reversion statistics.
//
//   adf()            augmented Dickey-Fuller test with AIC lag choice and
//                    MacKinnon (2010) response-surface critical values
//   engle_granger()  two-step cointegration test (OLS hedge ratio, then ADF
//                    on the residual with the Engle-Granger critical values)
//   ou_fit()         Ornstein-Uhlenbeck parameters and half-life from AR(1)
//   hurst()          Hurst exponent by the variance of lagged differences
//   variance_ratio() Lo-MacKinlay variance ratio with its z-statistic
//   KalmanRegression dynamic hedge ratio: y_t = a_t + b_t x_t + e_t with
//                    (a_t, b_t) a random walk
#pragma once
#include <cmath>
#include <limits>
#include <vector>

#include "algo/stats/regression.hpp"

namespace algo {

// MacKinnon (2010), Table 1: tau_c (constant, no trend). Coefficients beta_inf, beta_1, beta_2, beta_3
// with cv(T) = b_inf + b1/T + b2/T^2 + b3/T^3.
struct AdfCriticalValues {
    double cv1, cv5, cv10;
};
inline AdfCriticalValues mackinnon_cv(std::size_t T, int n_vars = 1) {
    const double t = static_cast<double>(T);
    auto cv = [t](double b0, double b1, double b2, double b3) { return b0 + b1 / t + b2 / (t * t) + b3 / (t * t * t); };
    if (n_vars <= 1)  // Dickey-Fuller with constant
        return {cv(-3.43035, -6.5393, -16.786, -79.433), cv(-2.86154, -2.8903, -4.234, -40.040),
                cv(-2.56677, -1.5384, -2.809, 0.0)};
    if (n_vars == 2)  // Engle-Granger, two variables, constant
        return {cv(-3.89644, -10.9519, -22.527, 0.0), cv(-3.33613, -6.1101, -6.823, 0.0),
                cv(-3.04445, -4.2412, -2.720, 0.0)};
    // three variables
    return {cv(-4.29374, -14.4354, -33.195, 47.433), cv(-3.74066, -8.5632, -10.852, 27.982),
            cv(-3.45218, -6.2143, -3.718, 0.0)};
}

struct AdfResult {
    double stat = 0;   // t-statistic on gamma
    double gamma = 0;  // coefficient on y_{t-1}
    int lags = 0;
    std::size_t nobs = 0;
    AdfCriticalValues cv{};
    bool reject5() const { return stat < cv.cv5; }
    bool reject1() const { return stat < cv.cv1; }
};

// dy_t = c + gamma y_{t-1} + sum_{i=1..p} phi_i dy_{t-i} + e_t.  H0: gamma = 0 (unit root).
// max_lags < 0 uses Schwert's rule 12 (T/100)^{1/4}; lags chosen by AIC on a common sample.
inline AdfResult adf(const Vec& y, int max_lags = -1, int n_vars = 1) {
    const std::size_t T = y.size();
    if (max_lags < 0) max_lags = static_cast<int>(std::floor(12.0 * std::pow(T / 100.0, 0.25)));
    const Vec dy = diff(y);
    auto fit = [&](int p, std::size_t start) {
        // rows t = start .. T-2 in dy indexing (dy[t] = y[t+1]-y[t])
        const std::size_t n = dy.size() - start;
        Mat X(n, 2 + p);
        Vec Y(n);
        for (std::size_t r = 0; r < n; ++r) {
            const std::size_t t = start + r;
            Y[r] = dy[t];
            X(r, 0) = 1.0;
            X(r, 1) = y[t];
            for (int i = 1; i <= p; ++i) X(r, 1 + i) = dy[t - i];
        }
        return ols(X, Y);
    };
    int best_p = 0;
    double best_aic = std::numeric_limits<double>::infinity();
    const std::size_t common = static_cast<std::size_t>(max_lags);
    for (int p = 0; p <= max_lags; ++p) {
        const OlsResult r = fit(p, common);
        const double n = static_cast<double>(r.n);
        const double aic = n * std::log(r.sigma2 * (n - r.k) / n) + 2.0 * static_cast<double>(r.k);
        if (aic < best_aic) { best_aic = aic; best_p = p; }
    }
    const OlsResult r = fit(best_p, static_cast<std::size_t>(best_p));
    AdfResult a;
    a.gamma = r.beta[1];
    a.stat = r.tstat[1];
    a.lags = best_p;
    a.nobs = r.n;
    a.cv = mackinnon_cv(r.n, n_vars);
    return a;
}

struct EngleGrangerResult {
    double alpha = 0, beta = 0;  // y = alpha + beta x + spread
    Vec spread;
    AdfResult adf;
    bool cointegrated5() const { return adf.reject5(); }
};

inline EngleGrangerResult engle_granger(const Vec& y, const Vec& x, int max_lags = -1) {
    const OlsResult r = ols_simple(x, y);
    EngleGrangerResult e;
    e.alpha = r.beta[0];
    e.beta = r.beta[1];
    e.spread = r.resid;
    e.adf = adf(e.spread, max_lags, 2);
    return e;
}

// dX = theta (mu - X) dt + sigma dW, sampled every dt. Fit X_{t+1} = a + b X_t + e:
// b = exp(-theta dt), mu = a / (1 - b), sigma^2 = var(e) 2 theta / (1 - b^2).
struct OuParams {
    double theta = 0, mu = 0, sigma = 0, half_life = 0;  // half-life in units of dt
};
inline OuParams ou_fit(const Vec& x, double dt = 1.0) {
    Vec x0(x.begin(), x.end() - 1), x1(x.begin() + 1, x.end());
    const OlsResult r = ols_simple(x0, x1);
    const double a = r.beta[0], b = r.beta[1];
    OuParams p;
    if (b <= 0 || b >= 1) {
        p.half_life = std::numeric_limits<double>::infinity();
        return p;
    }
    p.theta = -std::log(b) / dt;
    p.mu = a / (1 - b);
    p.sigma = std::sqrt(r.sigma2 * 2 * p.theta / (1 - b * b));
    p.half_life = std::log(2.0) / p.theta;
    return p;
}

// Hurst exponent: Var(x_{t+k} - x_t) ~ k^{2H}. H = 0.5 random walk, < 0.5 mean reverting, > 0.5 trending.
inline double hurst(const Vec& x, std::size_t max_lag = 100) {
    Vec lx, ly;
    for (std::size_t k = 2; k <= max_lag && k < x.size() / 2; ++k) {
        Vec d;
        d.reserve(x.size() - k);
        for (std::size_t i = k; i < x.size(); ++i) d.push_back(x[i] - x[i - k]);
        lx.push_back(std::log(static_cast<double>(k)));
        ly.push_back(std::log(std::sqrt(variance(d))));
    }
    return ols_simple(lx, ly).beta[1];
}

// Lo-MacKinlay (1988) variance ratio VR(q) of log prices with the homoskedastic z-stat.
struct VarianceRatio {
    double vr = 1, z = 0;
};
inline VarianceRatio variance_ratio(const Vec& logp, std::size_t q) {
    const std::size_t n = logp.size() - 1;
    const double mu = (logp.back() - logp.front()) / static_cast<double>(n);
    double s1 = 0, sq = 0;
    for (std::size_t i = 1; i <= n; ++i) s1 += std::pow(logp[i] - logp[i - 1] - mu, 2);
    for (std::size_t i = q; i <= n; ++i) sq += std::pow(logp[i] - logp[i - q] - q * mu, 2);
    s1 /= static_cast<double>(n - 1);
    const double m = static_cast<double>(q) * (n - q + 1) * (1.0 - static_cast<double>(q) / n);
    sq /= m;
    VarianceRatio v;
    v.vr = sq / s1;
    const double phi = 2.0 * (2.0 * q - 1) * (q - 1) / (3.0 * q * n);
    v.z = (v.vr - 1) / std::sqrt(phi);
    return v;
}

// Kalman filter for a time-varying regression y_t = H_t s_t + e_t, H_t = [1, x_t],
// s_t = s_{t-1} + w_t, w ~ N(0, delta/(1-delta) I), e ~ N(0, Ve).
// (Chan, "Algorithmic Trading", ch. 3; the standard dynamic-hedge-ratio filter.)
class KalmanRegression {
public:
    explicit KalmanRegression(double delta = 1e-4, double ve = 1e-3) : ve_(ve) {
        const double w = delta / (1 - delta);
        Vw_[0] = w; Vw_[1] = 0; Vw_[2] = 0; Vw_[3] = w;
    }
    // Returns the one-step forecast error e_t and its variance Q_t (before updating).
    struct Step { double err, var, alpha, beta; };
    Step update(double x, double y) {
        // predict: R = P + Vw
        double R[4] = {P_[0] + Vw_[0], P_[1] + Vw_[1], P_[2] + Vw_[2], P_[3] + Vw_[3]};
        const double yhat = s_[0] + s_[1] * x;
        const double e = y - yhat;
        // Q = H R H' + Ve
        const double RH0 = R[0] + R[1] * x, RH1 = R[2] + R[3] * x;  // R H'
        const double Q = RH0 + x * RH1 + ve_;
        const double K0 = RH0 / Q, K1 = RH1 / Q;
        s_[0] += K0 * e;
        s_[1] += K1 * e;
        // P = R - K H R
        const double HR0 = R[0] + x * R[2], HR1 = R[1] + x * R[3];
        P_[0] = R[0] - K0 * HR0; P_[1] = R[1] - K0 * HR1;
        P_[2] = R[2] - K1 * HR0; P_[3] = R[3] - K1 * HR1;
        return {e, Q, s_[0], s_[1]};
    }
    double alpha() const { return s_[0]; }
    double beta() const { return s_[1]; }

private:
    double s_[2] = {0, 0};
    double P_[4] = {0, 0, 0, 0};
    double Vw_[4];
    double ve_;
};

}  // namespace algo
