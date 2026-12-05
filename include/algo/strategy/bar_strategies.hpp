// Classic systematic strategies on bars, written against the backtest engine.
//
//   MaCrossover          trend: long when fast MA > slow MA (optionally short below)
//   DonchianBreakout     trend: "turtle" N-day breakout entry, M-day exit,
//                        position sized so one ATR move = risk_frac of equity
//   BollingerReversion   mean reversion: fade moves beyond k sd, exit at the mean
//   TimeSeriesMomentum   sign of the trailing L-bar return, volatility-scaled to a
//                        target (Moskowitz, Ooi & Pedersen 2012)
//   CrossSectionalMomentum  rank assets on trailing return skipping the last month,
//                        long top / short bottom quantile, rebalance every H bars
//                        (Jegadeesh & Titman 1993)
//   PairsTrading         trade the spread y - beta x of two cointegrated assets
//                        on its z-score; static (Engle-Granger on a formation
//                        window) or dynamic (Kalman) hedge ratio
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "algo/backtest/engine.hpp"
#include "algo/signals/indicators.hpp"
#include "algo/stats/regression.hpp"
#include "algo/stats/timeseries.hpp"

namespace algo::strat {

using bt::Context;

class MaCrossover : public bt::Strategy {
public:
    MaCrossover(std::size_t fast, std::size_t slow, bool allow_short = false, double weight = 1.0)
        : fast_(fast), slow_(slow), short_(allow_short), w_(weight) {}
    void on_bar(Context& c) override {
        const double px = c.close(0);
        fast_.update(px);
        slow_.update(px);
        if (!slow_.ready()) return;
        double target = 0;
        if (fast_.value() > slow_.value()) target = w_;
        else if (short_) target = -w_;
        c.target_weight(0, target);
    }

private:
    Sma fast_, slow_;
    bool short_;
    double w_;
};

class DonchianBreakout : public bt::Strategy {
public:
    DonchianBreakout(std::size_t entry = 20, std::size_t exit = 10, double risk_frac = 0.01)
        : entry_(entry), exit_(exit), atr_(20), risk_(risk_frac) {}
    void on_bar(Context& c) override {
        const auto& b = c.bar_of(0);
        // compare against channels built from PRIOR bars, then update
        if (entry_.ready() && atr_.ready()) {
            const double pos = c.position(0);
            const double units = std::floor(risk_ * c.equity() / std::max(atr_.value(), 1e-9));
            if (pos == 0) {
                if (b.close > entry_.upper()) c.target_shares(0, units);
                else if (b.close < entry_.lower()) c.target_shares(0, -units);
            } else if (pos > 0 && b.close < exit_.lower()) {
                c.target_shares(0, 0);
            } else if (pos < 0 && b.close > exit_.upper()) {
                c.target_shares(0, 0);
            }
        }
        entry_.update(b.high, b.low);
        exit_.update(b.high, b.low);
        atr_.update(b.high, b.low, b.close);
    }

private:
    Donchian entry_, exit_;
    Atr atr_;
    double risk_;
};

class BollingerReversion : public bt::Strategy {
public:
    BollingerReversion(std::size_t n = 20, double entry_k = 2.0, double exit_k = 0.0, double weight = 1.0)
        : rs_(n), ek_(entry_k), xk_(exit_k), w_(weight) {}
    void on_bar(Context& c) override {
        const double px = c.close(0);
        rs_.update(px);
        if (!rs_.ready()) return;
        const double z = rs_.zscore(px);
        const double pos = c.position(0);
        if (pos == 0) {
            if (z > ek_) c.target_weight(0, -w_);
            else if (z < -ek_) c.target_weight(0, w_);
        } else if ((pos > 0 && z >= -xk_) || (pos < 0 && z <= xk_)) {
            c.target_shares(0, 0);
        }
    }

private:
    RollingStats rs_;
    double ek_, xk_, w_;
};

class TimeSeriesMomentum : public bt::Strategy {
public:
    TimeSeriesMomentum(std::size_t lookback = 252, double target_vol = 0.10, std::size_t rebalance = 21)
        : L_(lookback), tv_(target_vol), H_(rebalance), vol_(Ewma::from_halflife(30)) {}
    void on_bar(Context& c) override {
        const std::size_t n = c.n_assets();
        if (vols_.size() != n) vols_.assign(n, Ewma::from_halflife(30));
        for (std::size_t a = 0; a < n; ++a)
            if (c.bar() > 0) vols_[a].add(std::log(c.close(a) / c.close(a, 1)));
        if (c.bar() < L_ || c.bar() % H_ != 0) return;
        for (std::size_t a = 0; a < n; ++a) {
            const double r = std::log(c.close(a) / c.close(a, L_));
            const double vol = std::sqrt(vols_[a].variance() * 252);
            const double w = vol > 0 ? (r > 0 ? 1 : -1) * tv_ / vol / static_cast<double>(n) : 0.0;
            c.target_weight(static_cast<int>(a), std::clamp(w, -2.0, 2.0));
        }
    }

private:
    std::size_t L_;
    double tv_;
    std::size_t H_;
    Ewma vol_;
    std::vector<Ewma> vols_;
};

class CrossSectionalMomentum : public bt::Strategy {
public:
    CrossSectionalMomentum(std::size_t formation = 252, std::size_t skip = 21, std::size_t hold = 21,
                           double quantile = 0.2, double gross = 1.0)
        : F_(formation), S_(skip), H_(hold), q_(quantile), g_(gross) {}
    void on_bar(Context& c) override {
        if (c.bar() < F_ || c.bar() % H_ != 0) return;
        const std::size_t n = c.n_assets();
        std::vector<std::pair<double, int>> score;
        for (std::size_t a = 0; a < n; ++a)
            score.emplace_back(c.close(a, S_) / c.close(a, F_) - 1.0, static_cast<int>(a));
        std::sort(score.begin(), score.end());
        const std::size_t k = std::max<std::size_t>(1, static_cast<std::size_t>(q_ * n));
        std::vector<double> w(n, 0.0);
        for (std::size_t i = 0; i < k; ++i) {
            w[score[i].second] = -g_ / (2.0 * k);          // losers short
            w[score[n - 1 - i].second] = g_ / (2.0 * k);   // winners long
        }
        for (std::size_t a = 0; a < n; ++a) c.target_weight(static_cast<int>(a), w[a]);
    }

private:
    std::size_t F_, S_, H_;
    double q_, g_;
};

// Asset 0 = y, asset 1 = x (prices). Trades log-price spread s = log y - beta log x.
// Units: long spread = long 1 unit of y notional, short beta units of x notional.
class PairsTrading : public bt::Strategy {
public:
    struct Config {
        std::size_t formation = 250;  // bars for the Engle-Granger fit (static mode)
        bool kalman = false;
        double kalman_delta = 1e-7, kalman_ve = 6e-4;  // state drift vs spread variance (scale to your data)
        std::size_t z_window = 60;    // rolling window for spread z-score (static mode)
        double entry_z = 2.0, exit_z = 0.5, stop_z = 4.0;
        double gross = 1.0;           // fraction of equity on the y leg
    };
    explicit PairsTrading(Config cfg) : cfg_(cfg), rs_(cfg.z_window), kf_(cfg.kalman_delta, cfg.kalman_ve) {}

    double beta() const { return beta_; }
    bool cointegrated() const { return coint_; }

    void on_bar(Context& c) override {
        const double ly = std::log(c.close(0)), lx = std::log(c.close(1));
        double z = 0;
        if (cfg_.kalman) {
            const auto st = kf_.update(lx, ly);
            beta_ = kf_.beta();
            if (c.bar() < 30) return;  // let the filter converge
            z = st.err / std::sqrt(st.var);
        } else {
            if (c.bar() + 1 < cfg_.formation) return;
            if (c.bar() + 1 == cfg_.formation) {
                Vec y, x;
                for (double p : c.closes(0, cfg_.formation)) y.push_back(std::log(p));
                for (double p : c.closes(1, cfg_.formation)) x.push_back(std::log(p));
                const auto eg = engle_granger(y, x);
                alpha_ = eg.alpha;
                beta_ = eg.beta;
                coint_ = eg.cointegrated5();
                for (std::size_t i = y.size() - std::min(y.size(), cfg_.z_window); i < y.size(); ++i)
                    rs_.update(y[i] - alpha_ - beta_ * x[i]);
                return;
            }
            if (!coint_) return;
            const double s = ly - alpha_ - beta_ * lx;
            z = rs_.zscore(s);
            rs_.update(s);
        }
        const int pos = state_;
        int next = pos;
        if (pos == 0) {
            if (z > cfg_.entry_z) next = -1;        // spread rich: short y, long x
            else if (z < -cfg_.entry_z) next = +1;  // spread cheap
        } else {
            if (std::abs(z) < cfg_.exit_z || std::abs(z) > cfg_.stop_z) next = 0;
        }
        if (next != pos) {
            state_ = next;
            const double wy = next * cfg_.gross;
            c.target_weight(0, wy);
            c.target_weight(1, -next * cfg_.gross * beta_ * 1.0);
        }
    }

private:
    Config cfg_;
    RollingStats rs_;
    KalmanRegression kf_;
    double alpha_ = 0, beta_ = 1;
    bool coint_ = true;
    int state_ = 0;
};

}  // namespace algo::strat
