// Nelder-Mead simplex minimiser: derivative-free, used for Hawkes MLE and
// small calibration problems.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace algo {

struct NmResult {
    std::vector<double> x;
    double f = 0;
    int iters = 0;
};

inline NmResult nelder_mead(const std::function<double(const std::vector<double>&)>& f, std::vector<double> x0,
                            double step = 0.1, int max_iter = 5000, double tol = 1e-10) {
    const std::size_t n = x0.size();
    std::vector<std::vector<double>> s(n + 1, x0);
    for (std::size_t i = 0; i < n; ++i) s[i + 1][i] += (x0[i] != 0 ? step * std::abs(x0[i]) : step);
    std::vector<double> fv(n + 1);
    for (std::size_t i = 0; i <= n; ++i) fv[i] = f(s[i]);
    int it = 0;
    std::vector<std::size_t> idx(n + 1);
    for (; it < max_iter; ++it) {
        for (std::size_t i = 0; i <= n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return fv[a] < fv[b]; });
        const std::size_t best = idx[0], worst = idx[n], second = idx[n - 1];
        if (std::abs(fv[worst] - fv[best]) < tol * (std::abs(fv[best]) + tol)) break;
        std::vector<double> c(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& p = s[idx[i]];
            for (std::size_t j = 0; j < n; ++j) c[j] += p[j] / static_cast<double>(n);
        }
        auto along = [&](double t) {
            std::vector<double> p(n);
            for (std::size_t j = 0; j < n; ++j) p[j] = c[j] + t * (s[worst][j] - c[j]);
            return p;
        };
        auto xr = along(-1.0);
        const double fr = f(xr);
        if (fr < fv[best]) {
            auto xe = along(-2.0);
            const double fe = f(xe);
            if (fe < fr) { s[worst] = xe; fv[worst] = fe; }
            else { s[worst] = xr; fv[worst] = fr; }
        } else if (fr < fv[second]) {
            s[worst] = xr; fv[worst] = fr;
        } else {
            const bool outside = fr < fv[worst];
            auto xc = along(outside ? -0.5 : 0.5);
            const double fc = f(xc);
            if (fc < (outside ? fr : fv[worst])) {
                s[worst] = xc; fv[worst] = fc;
            } else {  // shrink toward best
                for (std::size_t i = 0; i <= n; ++i) {
                    if (i == best) continue;
                    for (std::size_t j = 0; j < n; ++j) s[i][j] = s[best][j] + 0.5 * (s[i][j] - s[best][j]);
                    fv[i] = f(s[i]);
                }
            }
        }
    }
    const auto b = static_cast<std::size_t>(std::min_element(fv.begin(), fv.end()) - fv.begin());
    return {s[b], fv[b], it};
}

}  // namespace algo
