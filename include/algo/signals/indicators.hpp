// Streaming technical indicators: O(1) per update, no history re-scan.
//
// A live strategy sees one bar or tick at a time, so indicators are state
// machines with update(x). Each is checked in tests against a naive
// recomputation over the full window.
#pragma once
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <vector>

namespace algo {

// Simple moving average over a fixed window (ring buffer + running sum).
class Sma {
public:
    explicit Sma(std::size_t n) : n_(n), buf_(n, 0.0) {}
    double update(double x) {
        sum_ += x - buf_[i_];
        buf_[i_] = x;
        i_ = (i_ + 1) % n_;
        if (count_ < n_) ++count_;
        return value();
    }
    bool ready() const { return count_ == n_; }
    double value() const { return count_ ? sum_ / static_cast<double>(count_) : 0.0; }

private:
    std::size_t n_, i_ = 0, count_ = 0;
    std::vector<double> buf_;
    double sum_ = 0;
};

// Exponential moving average, alpha = 2/(n+1); seeded with the first value.
class Ema {
public:
    explicit Ema(double n) : a_(2.0 / (n + 1.0)) {}
    static Ema with_alpha(double a) { Ema e(1); e.a_ = a; return e; }
    double update(double x) {
        v_ = init_ ? v_ + a_ * (x - v_) : x;
        init_ = true;
        return v_;
    }
    double value() const { return v_; }
    bool ready() const { return init_; }

private:
    double a_, v_ = 0;
    bool init_ = false;
};

// Rolling mean and standard deviation (sample) over a window.
class RollingStats {
public:
    explicit RollingStats(std::size_t n) : n_(n) {}
    void update(double x) {
        q_.push_back(x);
        s_ += x;
        s2_ += x * x;
        if (q_.size() > n_) {
            const double o = q_.front();
            q_.pop_front();
            s_ -= o;
            s2_ -= o * o;
        }
    }
    bool ready() const { return q_.size() == n_; }
    double mean() const { return q_.empty() ? 0.0 : s_ / static_cast<double>(q_.size()); }
    double stdev() const {
        const double k = static_cast<double>(q_.size());
        if (k < 2) return 0.0;
        return std::sqrt(std::max(0.0, (s2_ - s_ * s_ / k) / (k - 1)));
    }
    double zscore(double x) const {
        const double sd = stdev();
        return sd > 0 ? (x - mean()) / sd : 0.0;
    }

private:
    std::size_t n_;
    std::deque<double> q_;
    double s_ = 0, s2_ = 0;
};

// Bollinger bands: mean +/- k sd.
struct Bollinger {
    RollingStats rs;
    double k;
    Bollinger(std::size_t n, double kk = 2.0) : rs(n), k(kk) {}
    void update(double x) { rs.update(x); }
    double mid() const { return rs.mean(); }
    double upper() const { return rs.mean() + k * rs.stdev(); }
    double lower() const { return rs.mean() - k * rs.stdev(); }
    double percent_b(double x) const { return (x - lower()) / (upper() - lower()); }
};

// Wilder's RSI (smoothing alpha = 1/n), seeded with the simple average of the first n changes.
class Rsi {
public:
    explicit Rsi(std::size_t n) : n_(n) {}
    double update(double px) {
        if (!has_prev_) { prev_ = px; has_prev_ = true; return 50.0; }
        const double ch = px - prev_;
        prev_ = px;
        const double g = std::max(ch, 0.0), l = std::max(-ch, 0.0);
        ++k_;
        if (k_ <= n_) {
            ag_ += g / static_cast<double>(n_);
            al_ += l / static_cast<double>(n_);
        } else {
            ag_ = (ag_ * (n_ - 1) + g) / static_cast<double>(n_);
            al_ = (al_ * (n_ - 1) + l) / static_cast<double>(n_);
        }
        return value();
    }
    bool ready() const { return k_ >= n_; }
    double value() const {
        if (al_ == 0) return ag_ == 0 ? 50.0 : 100.0;
        return 100.0 - 100.0 / (1.0 + ag_ / al_);
    }

private:
    std::size_t n_, k_ = 0;
    double prev_ = 0, ag_ = 0, al_ = 0;
    bool has_prev_ = false;
};

// MACD = EMA(fast) - EMA(slow); signal = EMA(signal) of MACD.
struct Macd {
    Ema fast, slow, sig;
    double macd = 0, signal = 0;
    Macd(double f = 12, double s = 26, double g = 9) : fast(f), slow(s), sig(g) {}
    void update(double x) {
        macd = fast.update(x) - slow.update(x);
        signal = sig.update(macd);
    }
    double histogram() const { return macd - signal; }
};

// Average true range (Wilder).
class Atr {
public:
    explicit Atr(std::size_t n) : n_(n) {}
    double update(double high, double low, double close) {
        const double tr = has_prev_ ? std::max({high - low, std::abs(high - pc_), std::abs(low - pc_)}) : high - low;
        pc_ = close;
        has_prev_ = true;
        ++k_;
        atr_ = k_ <= n_ ? atr_ + (tr - atr_) / static_cast<double>(k_) : (atr_ * (n_ - 1) + tr) / static_cast<double>(n_);
        return atr_;
    }
    double value() const { return atr_; }
    bool ready() const { return k_ >= n_; }

private:
    std::size_t n_, k_ = 0;
    double pc_ = 0, atr_ = 0;
    bool has_prev_ = false;
};

// Rolling max/min in amortised O(1) with monotonic deques (Donchian channel).
class Donchian {
public:
    explicit Donchian(std::size_t n) : n_(n) {}
    void update(double high, double low) {
        ++t_;
        while (!mx_.empty() && mx_.back().second <= high) mx_.pop_back();
        mx_.emplace_back(t_, high);
        while (!mn_.empty() && mn_.back().second >= low) mn_.pop_back();
        mn_.emplace_back(t_, low);
        while (mx_.front().first + n_ <= t_) mx_.pop_front();
        while (mn_.front().first + n_ <= t_) mn_.pop_front();
    }
    bool ready() const { return t_ >= n_; }
    double upper() const { return mx_.front().second; }
    double lower() const { return mn_.front().second; }

private:
    std::size_t n_, t_ = 0;
    std::deque<std::pair<std::size_t, double>> mx_, mn_;
};

}  // namespace algo
