# algo-lab

An algorithmic trading stack in modern C++ (C++20, header-only, no dependencies):
- a price-time-priority matching engine;
- an ITCH 5.0 feed handler and FIX 4.4 order entry;
- lock-free low-latency plumbing;
- a zero-intelligence market simulator;
- microstructure signals;
- the classic strategy families;
- market making inside a live simulated book;
- optimal execution;
- an event-driven backtester with overfitting statistics;
- pre-trade risk controls.

Every module is checked against a closed form, a planted parameter, a reference implementation or a
published value. **[docs/CONCEPTS.md](docs/CONCEPTS.md)** is the companion field guide. It explains
each concept, gives the formula, and points to the code and the test.

```
cmake -S . -B build -G Ninja && cmake --build build
./build/algo_tests                 # 67 tests, under 1 s
./build/trading_pipeline           # feed -> strategy -> risk -> FIX, tick-to-trade histogram
./build/bench_lowlat               # order book / ITCH / SPSC latency
./build/backtest_demo [prices.csv] # every strategy, costs, PSR/DSR overfitting check
./build/market_making_demo         # symmetric vs Avellaneda-Stoikov in a simulated book
./build/execution_demo             # Almgren-Chriss frontier, TWAP/VWAP/POV, shortfall
./build/microstructure_demo        # OFI, micro-price, Hawkes on the simulated book
./build/itch_replay [file.itch]    # rebuild books from an ITCH 5.0 file (simulated or Nasdaq's)
```

You need GCC 11+ or Clang 14+ and CMake 3.20+. On Windows, WinLibs GCC works; `source env.sh` puts
it on the PATH in Git Bash.

| Module | What it does | Built after | Checked against |
|---|---|---|---|
| `book/order_book` | L3 limit order book and matching engine. Price-time priority; limit and market orders; GTC, IOC and FOK; post-only; self-trade prevention; modify that keeps priority on a size decrease; queue position. Passive L3 operations for feed replay. Pooled orders and intrusive FIFO levels | Liquibook, CppTrader, exchange rulebooks | 50,000 random operations against a brute-force reference; invariant checker; hand cases for every order type |
| `feed/itch` | Nasdaq TotalView-ITCH 5.0: big-endian encoder and decoder for S, R, A, F, E, C, X, D, U and P messages; multi-symbol L3 book builder | Nasdaq ITCH 5.0 spec | **A simulated session encoded as ITCH, decoded and rebuilt equals the exchange's book order for order, including FIFO within each level**; message lengths per spec |
| `feed/fix` | FIX 4.4 builder and parser with BodyLength and CheckSum validation. NewOrderSingle, cancel, ExecutionReport. An allocation-free hot-path encoder | FIX 4.4 spec, QuickFIX | Tampered bytes fail the checksum and a dropped byte fails BodyLength; the fast encoder is byte-identical to the builder |
| `lowlat/*` | SPSC lock-free ring (cache-line padded, cached indices, acquire/release), object pool, log-linear latency histogram, `rdtsc` clock | Rigtorp SPSCQueue, LMAX Disruptor, HdrHistogram | 2M messages across threads in order; pool reuse; percentile error < 1% |
| `sim/zi_market` | Zero-intelligence order book market (random limit, market and cancel flow, partial cancels, replaces). Strategies trade in the same book. Logs L3 events | Smith, Farmer, Gillemot & Krishnamurthy (2003) | Book reproduced exactly from its own ITCH log |
| `sim/hawkes` | Exponential Hawkes process: Ogata thinning, O(n) log-likelihood, MLE, time-rescaling compensator | Ogata (1981), Bacry et al. (2015) | Mean rate μ/(1−n); MLE recovers (0.5, 0.8, 1.2); compensator increments Exp(1) |
| `sim/processes` | GBM, Merton jumps, exact OU, cointegrated pairs, factor panels, Roll model, U-shaped intraday volume | | Used as ground truth by the tests |
| `stats/*` | OLS with standard errors, ADF (AIC lags, MacKinnon 2010 critical values), Engle-Granger, OU fit and half-life, Hurst, Lo-MacKinlay variance ratio, Kalman regression, Welford, EWMA, Nelder-Mead | MacKinnon (2010), Chan (2013) | ADF size about 5% under the null (Monte Carlo); recovers a planted half-life and hedge ratio; Kalman tracks a moving β |
| `signals/microstructure` | Imbalance, weighted mid, **Stoikov micro-price** (Markov chain estimator), **order flow imbalance**, tick rule, Lee-Ready, Roll spread, Kyle's λ, Amihud, VPIN (bulk volume classification), realised and bipower variation | Stoikov (2018), Cont, Kukanov & Stoikov (2014), Easley, López de Prado & O'Hara (2012) | OFI definition cases; OFI explains mid changes in the simulated book (t > 30); micro-price is antisymmetric, monotone and beats the mid out of sample; Roll recovers a planted spread; BV ignores a jump |
| `signals/indicators` | Streaming SMA, EMA, rolling stats, Bollinger, Wilder RSI, MACD, ATR, Donchian (monotonic deques) | | Naive full-window recomputation |
| `backtest/engine` | Multi-asset event-driven backtester. Market, limit, stop and market-on-close orders with gap rules. Commission, spread, slippage, square-root impact, borrow, cash rate. Average-cost accounting; CSV loader | Zipline, Backtrader event loops | Exact cost arithmetic; **no-look-ahead tests (deterministic sawtooth and random walks)**; limit and stop fill prices |
| `strategy/bar_strategies` | MA crossover, Donchian breakout (ATR sizing), Bollinger reversion, time-series momentum (vol target), cross-sectional momentum (12-1), pairs trading (Engle-Granger or Kalman) | Moskowitz, Ooi & Pedersen (2012), Jegadeesh & Titman (1993), Chan (2013) | Each profits on synthetic data with its structure planted and not on random walks |
| `strategy/market_maker` | Symmetric and **Avellaneda-Stoikov** quoting inside the simulated book: post-only, inventory limits, re-quote latency, queue priority kept when the price is unchanged | Avellaneda & Stoikov (2008), Guéant, Lehalle & Fernandez-Tapia (2013) | Closed-form quotes; A-S cuts inventory sd by 4x or more at a similar fill count |
| `execution/execution` | Almgren-Chriss trajectory, cost, variance, frontier and Monte Carlo; TWAP, VWAP and POV against a synthetic intraday market; square-root impact; Perold implementation shortfall | Almgren & Chriss (2000), Perold (1988), Bouchaud et al. (2018) | Closed form beats random perturbations; MC mean and sd match the formulas; λ → 0 gives TWAP; shortfall parts add to the total |
| `analytics/metrics` | Sharpe, Sortino, Calmar, drawdowns, VaR and ES, **PSR, MinTRL, Deflated Sharpe**, stationary bootstrap, walk-forward | Bailey & López de Prado (2012, 2014), Politis & Romano (1994) | PSR formula and its MinTRL inverse; the best of 200 noise strategies passes PSR (0.996) and fails DSR (0.52) |
| `risk/risk` | Pre-trade risk: fat-finger, notional, price collar, position and gross limits counting open orders, throttle, kill switch. FIFO position keeper; historical, normal and Cornish-Fisher VaR and ES; drawdown guard | SEC 15c3-5, MiFID II RTS 6 | Each check fires on its own; FIFO P&L through a flip; normal VaR and ES closed forms |
| `portfolio/sizing` | Kelly (continuous and discrete), volatility targeting, inverse vol, equal risk contribution, minimum variance, mean-variance | Maillard, Roncalli & Teiletche (2010) | Kelly growth peak and the 2x-Kelly zero; ERC contributions equal; ERC = inverse vol under equal correlation |

## Results worth knowing

From the demo apps on this machine (a Windows laptop, GCC 16 -O2, threads not pinned).

- **Latency:**
  - Order book: add / cancel / match p50 about 150 / 150 / 180 ns, p99 about 0.3–0.6 µs, with 17k
    resting orders.
  - ITCH: decode 30–40 ns per message; decode plus L3 book build about 170–200 ns per message.
  - SPSC: ping-pong round trip 125 ns at p50 (about 60 ns one way); throughput 33–45M messages/s.
  - **Tick-to-trade through three threads** (ITCH in → book → signal → risk → FIX out): **about
    0.9 µs at p50**, with the feed paced at 1M messages/s.
  - The FIX encoder went from 2.8 µs to 0.22 µs by removing heap allocation from the hot path.
- **Simulated book:**
  - The mean spread is 1.7 ticks.
  - OFI regressions have slope ≈ 1/depth and R² from 0.19 (1 s) to 0.46 (30 s), the
    Cont-Kukanov-Stoikov pattern.
  - The fitted micro-price adjustment runs from −0.34 to +0.34 ticks across imbalance deciles. The
    weighted mid gives ±0.45, which over-reacts.
- **Market making** (6 hours × 6 seeds): symmetric ±2 ticks has inventory sd 5.4 lots; A-S with
  γ = 0.02 has 0.56 lots, with 8 times the P&L per unit of inventory risk.
- **Execution:**
  - Almgren-Chriss (the paper's parameters, λ = 1e-6): κ = 0.61 per day. Expected cost is $0.91m
    with sd $0.60m, against $0.66m and $1.04m for TWAP.
  - VWAP tracks the market VWAP with a tracking error of about 4–5 bps; TWAP's is 16–17 bps.
- **Overfitting:** the best of 100 MA crossovers on a driftless random walk has PSR 0.87 but DSR 0.30.

## Conventions and limits

- Prices are integer ticks inside the book and simulator. ITCH uses Price(4); FIX prints decimals.
- The backtester fills market orders at the next bar's open. Limit fills get no slippage beyond the
  limit price. There is no partial-fill model at bar level; use the book simulator for that.
- The market maker's P&L is in ticks × shares, against zero-intelligence (uninformed) flow. Real
  adverse selection is harsher.
- There is no real venue connectivity: no multicast or MoldUDP64, no FIX session layer, no kernel
  bypass. See CONCEPTS.md §13 for the full list.
- The matching engine uses a `std::map` per side. A production engine with a known price band would
  use a flat price-indexed array.
- The MacKinnon three-variable critical values are transcribed from the 2010 tables. The one- and
  two-variable values, which the tests use, are checked against their asymptotic limits.

## Layout

```
include/algo/
  core/        types, RNG (xoshiro256**), normal CDF/inverse, rdtsc clock
  lowlat/      SPSC queue, object pool, latency histogram
  book/        order book + matching engine
  feed/        ITCH 5.0, FIX 4.4
  sim/         price processes, Hawkes, zero-intelligence market
  stats/       linear algebra, OLS, ADF/cointegration/OU/Kalman, Nelder-Mead
  signals/     indicators, microstructure signals
  backtest/    event-driven engine, CSV loader
  strategy/    bar strategies, market maker
  execution/   Almgren-Chriss, schedules, impact, shortfall
  risk/        pre-trade risk, position keeping, VaR/ES
  portfolio/   Kelly, vol targeting, risk parity
  analytics/   performance metrics, PSR/DSR, bootstrap, walk-forward
apps/          demos and benchmarks (one executable each)
tests/         67 tests, self-registering harness, no dependencies
docs/          CONCEPTS.md
```

Related repositories: [quant-lab](https://github.com/Atulkubare23/quant-lab) (pricing, xVA and
capital models in Python).
