// Execution research: Almgren-Chriss frontier and broker algos against a synthetic day.
#include <cstdio>

#include "algo/execution/execution.hpp"
#include "algo/stats/regression.hpp"

using namespace algo;

int main() {
    // ---- Almgren-Chriss with the paper's example parameters
    exec::AlmgrenChriss ac;
    std::printf("Almgren-Chriss (2000) example: sell %.0f shares over %.0f days in %d intervals\n", ac.X, ac.T, ac.N);
    std::printf("sigma=%.2f $/sh/day^0.5  gamma=%.1e  eta=%.1e  eps=%.4f\n\n", ac.sigma, ac.gamma, ac.eta, ac.eps);
    std::printf("%10s %8s %14s %14s %10s   %s\n", "lambda", "kappa", "E[cost] $", "sd(cost) $", "half-life",
                "holdings (% of X) at t = 0..N");
    for (double lam : {1e-9, 1e-7, 1e-6, 2e-6, 1e-5, 1e-4}) {
        auto a = ac;
        a.lambda = lam;
        const Vec x = a.holdings();
        const double k = a.kappa();
        std::printf("%10.0e %8.3f %14.0f %14.0f %10.2f   ", lam, k, a.expected_cost(x), std::sqrt(a.variance(x)),
                    k > 1e-9 ? 1.0 / k : INFINITY);
        for (double h : x) std::printf("%3.0f ", 100 * h / a.X);
        std::printf("\n");
    }
    std::printf("\nlambda -> 0 recovers TWAP (straight line); higher risk aversion front-loads the sale.\n\n");

    // ---- broker algos on synthetic days
    Rng rng(5);
    const std::size_t B = 26;
    const Vec prof = sim::intraday_volume_profile(B);
    std::printf("Buy 2%% of ADV over one day (26 x 15-min buckets, U-shaped volume, 2%% daily vol, sqrt impact Y=0.7)\n");
    std::printf("%-8s %22s %22s\n", "algo", "vs arrival: mean/sd bps", "vs VWAP: mean/sd bps");
    for (auto [algo, name] : {std::pair{exec::Algo::TWAP, "TWAP"}, {exec::Algo::VWAP, "VWAP"}, {exec::Algo::POV, "POV 5%"}}) {
        Vec arr, vw;
        for (int d = 0; d < 2000; ++d) {
            const auto day = exec::make_day(rng, B, 50, 0.02, 5e6, prof, 0.25);
            const auto r = exec::simulate_schedule(day, 1e5, algo, prof, 0.05, 0.02, 0.7);
            arr.push_back(r.slip_vs_arrival_bps);
            vw.push_back(r.slip_vs_vwap_bps);
        }
        std::printf("%-8s %12.2f / %6.2f %14.2f / %6.2f\n", name, mean(arr), stdev(arr), mean(vw), stdev(vw));
    }
    std::printf("\nsqrt impact: trading 1%% / 4%% / 16%% of ADV at 2%% vol costs %.1f / %.1f / %.1f bps (Y=0.7)\n",
                1e4 * exec::sqrt_impact(0.01, 1, 0.02), 1e4 * exec::sqrt_impact(0.04, 1, 0.02),
                1e4 * exec::sqrt_impact(0.16, 1, 0.02));

    // ---- implementation shortfall example
    const auto s = exec::implementation_shortfall(+1, 10000, 100.00, 100.05, {{4000, 100.10}, {3000, 100.18}, {2000, 100.25}},
                                                  100.40, 9000 * 0.003);
    std::printf("\nImplementation shortfall, buy 10,000 decided @100.00, arrival 100.05, 9,000 filled, close 100.40:\n");
    std::printf("  delay $%.0f + execution $%.0f + opportunity $%.0f + fees $%.0f = $%.0f (%.1f bps of paper notional)\n",
                s.delay, s.execution, s.opportunity, s.fees, s.total(), 1e4 * s.total() / (10000 * 100.0));
    return 0;
}
