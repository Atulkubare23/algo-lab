// Small dense linear algebra: enough for OLS, Kalman filters and risk parity.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace algo {

using Vec = std::vector<double>;

struct Mat {
    std::size_t r = 0, c = 0;
    std::vector<double> a;
    Mat() = default;
    Mat(std::size_t rows, std::size_t cols, double v = 0.0) : r(rows), c(cols), a(rows * cols, v) {}
    static Mat identity(std::size_t n) {
        Mat m(n, n);
        for (std::size_t i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }
    double& operator()(std::size_t i, std::size_t j) { return a[i * c + j]; }
    double operator()(std::size_t i, std::size_t j) const { return a[i * c + j]; }
};

inline Mat transpose(const Mat& m) {
    Mat t(m.c, m.r);
    for (std::size_t i = 0; i < m.r; ++i)
        for (std::size_t j = 0; j < m.c; ++j) t(j, i) = m(i, j);
    return t;
}
inline Mat operator*(const Mat& x, const Mat& y) {
    Mat z(x.r, y.c);
    for (std::size_t i = 0; i < x.r; ++i)
        for (std::size_t k = 0; k < x.c; ++k) {
            const double v = x(i, k);
            for (std::size_t j = 0; j < y.c; ++j) z(i, j) += v * y(k, j);
        }
    return z;
}
inline Vec operator*(const Mat& x, const Vec& v) {
    Vec z(x.r, 0.0);
    for (std::size_t i = 0; i < x.r; ++i)
        for (std::size_t j = 0; j < x.c; ++j) z[i] += x(i, j) * v[j];
    return z;
}
inline double dot(const Vec& x, const Vec& y) {
    double s = 0;
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

// Solves A x = b for symmetric positive-definite A by Cholesky.
inline Vec solve_spd(Mat A, Vec b) {
    const std::size_t n = A.r;
    for (std::size_t j = 0; j < n; ++j) {
        double d = A(j, j);
        for (std::size_t k = 0; k < j; ++k) d -= A(j, k) * A(j, k);
        if (d <= 0) throw std::runtime_error("solve_spd: matrix not positive definite");
        A(j, j) = std::sqrt(d);
        for (std::size_t i = j + 1; i < n; ++i) {
            double s = A(i, j);
            for (std::size_t k = 0; k < j; ++k) s -= A(i, k) * A(j, k);
            A(i, j) = s / A(j, j);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {  // L y = b
        for (std::size_t k = 0; k < i; ++k) b[i] -= A(i, k) * b[k];
        b[i] /= A(i, i);
    }
    for (std::size_t i = n; i-- > 0;) {  // L^T x = y
        for (std::size_t k = i + 1; k < n; ++k) b[i] -= A(k, i) * b[k];
        b[i] /= A(i, i);
    }
    return b;
}

// Inverse of an SPD matrix (column by column).
inline Mat inverse_spd(const Mat& A) {
    const std::size_t n = A.r;
    Mat inv(n, n);
    for (std::size_t j = 0; j < n; ++j) {
        Vec e(n, 0.0);
        e[j] = 1.0;
        Vec x = solve_spd(A, e);
        for (std::size_t i = 0; i < n; ++i) inv(i, j) = x[i];
    }
    return inv;
}

}  // namespace algo
