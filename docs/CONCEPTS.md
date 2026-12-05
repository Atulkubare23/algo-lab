# Algorithmic trading: the concepts, and where each one lives in the code

This is the field guide behind `algo-lab`. Each section explains a concept, gives the formula where
there is one, and names the file that implements it and the test that checks it. Read it top to
bottom for a course, or jump to a section from the index.

1. [The trading stack](#1-the-trading-stack)
2. [Market microstructure: orders, books, matching](#2-market-microstructure-orders-books-matching)
3. [Market data and order entry protocols](#3-market-data-and-order-entry-protocols)
4. [Low-latency engineering](#4-low-latency-engineering)
5. [Microstructure signals and estimators](#5-microstructure-signals-and-estimators)
6. [Statistics for trading](#6-statistics-for-trading)
7. [Alpha families](#7-alpha-families)
8. [Market making](#8-market-making)
9. [Optimal execution and transaction cost analysis](#9-optimal-execution-and-transaction-cost-analysis)
10. [Backtesting without fooling yourself](#10-backtesting-without-fooling-yourself)
11. [Risk management and controls](#11-risk-management-and-controls)
12. [Position sizing and portfolio construction](#12-position-sizing-and-portfolio-construction)
13. [What this project leaves out](#13-what-this-project-leaves-out)
14. [References](#14-references)

---

## 1. The trading stack

Every automated trading system, from a daily rebalancer to an HFT market maker, has the same parts:

```
 exchange ──market data──▶ feed handler ──▶ book builder ──▶ signals ──▶ strategy
    ▲                       (decode ITCH)    (L3 → L2/L1)    (OFI,       (decide)
    │                                                         micro-       │
    │                                                         price)       ▼
    └──────order entry───── gateway ◀──── pre-trade risk ◀──── order manager
                            (FIX/OUCH)    (limits, kill)      (state, P&L)
```

What separates the styles is the time budget. A daily strategy has hours, an execution algorithm has
seconds, and a market maker has microseconds. The code here implements every box. The pipeline demo
(`apps/trading_pipeline.cpp`) wires them together across three threads and measures **tick-to-trade**:
the time from a market-data message arriving to the order message being ready to send.

| Box | File |
|---|---|
| Simulated exchange | `sim/zi_market.hpp` (book: `book/order_book.hpp`) |
| Feed handler, book builder | `feed/itch.hpp` |
| Signals | `signals/microstructure.hpp`, `signals/indicators.hpp` |
| Strategy | `strategy/*.hpp` |
| Pre-trade risk, position keeping | `risk/risk.hpp` |
| Gateway | `feed/fix.hpp` |
| Thread hand-off | `lowlat/spsc_queue.hpp` |

---

## 2. Market microstructure: orders, books, matching

### Order types and time in force
- **Limit order:** buy or sell up to a quantity at a stated price or better. If it does not cross,
  it *rests* in the book and supplies liquidity. That makes it a **maker** order.
- **Market order:** trade now at the best available prices. It takes liquidity, so it is a
  **taker** order. In practice venues protect market orders with a price collar.
- **Time in force:**
  - GTC (good till cancelled) rests until filled or cancelled.
  - IOC (immediate or cancel) fills what it can now and cancels the rest.
  - FOK (fill or kill) fills everything immediately or does nothing.
- **Post-only:** a limit order that is rejected rather than allowed to take. Market makers use it
  to guarantee maker fees and rebates.
- **Others not modelled here:** stop orders (`backtest/engine.hpp` has them at bar level), iceberg
  and reserve orders (show part of the size), pegged orders (follow the best price or the mid), and
  auction-only orders.

### The limit order book (LOB)
The book is two queues of resting orders: bids sorted high to low and asks sorted low to high. The
**best bid and offer** (BBO, or L1) is the top of each side.
- **Spread** = ask − bid.
- **Mid** = (bid + ask) / 2.
- **Depth** is the size at each price. L2 is depth aggregated by price; L3 is every individual order.

**Price-time priority (FIFO)** is the rule on most equity venues. Better prices trade first, and at
the same price, earlier orders trade first. Your **queue position**, meaning the shares ahead of you
at your price, decides whether your passive order fills before the price moves away. That makes
queue position central to market making. `OrderBook::queue_ahead()` measures it.

Some futures venues, notably CME's short-term interest rate contracts, use **pro-rata** matching
instead: fills are split by size, which rewards large resting orders. This book is FIFO only.

### Matching engine rules (`book/order_book.hpp`)
1. An incoming order trades against the opposite side while prices cross.
2. Each fill happens at the **resting** order's price, so a crossing limit order gets price
   improvement.
3. The remainder rests (GTC) or is cancelled (IOC, FOK, market).
4. **Self-trade prevention (STP)** stops a firm trading with itself, which looks like wash trading.
   This engine cancels the resting order ("cancel resting"). Other modes cancel the newest order or
   both.
5. **Modify** follows the venue convention. A quantity *decrease* keeps queue priority. A price
   change or a quantity increase is a cancel/replace and goes to the back of the queue.

**Data structure.** Each side is a sorted map from price to level. Each level is an intrusive doubly
linked FIFO of orders. A hash map from id to order makes cancel O(1). An object pool means the hot
path never calls `new`. A production engine with a known price band replaces the map with an array
indexed by price tick, so every operation is O(1) with no pointer chasing.

*Tests:* `test_book.cpp` covers price-time priority, every TIF, post-only, STP and modify priority.
It also runs 50,000 random operations checked against a brute-force reference.

### Tick size, fees and why they matter
- **Tick size.** Prices sit on a tick grid. Prices are integers in ticks everywhere in this code, so
  two equal prices are always the same map key. A one-tick spread is *tick-constrained*: the queue,
  not the spread, is what market makers compete on.
- **Maker-taker fees.** Venues pay makers a rebate (about $0.002 per share in US equities) and
  charge takers. For a market maker, rebates can be most of the P&L.

### The zero-intelligence market (`sim/zi_market.hpp`)
Smith, Farmer, Gillemot & Krishnamurthy (2003) showed that random order flow reproduces much of what
real books do: spread, depth profile and price diffusion. In this simulator:
- limit orders arrive at a rate per side, a random 1..K ticks behind the opposite best price;
- market orders arrive at a rate per side;
- each resting order is cancelled at a constant rate.

It is the test exchange for everything that needs a book. Strategies trade in the *same* book as
the background flow, so their fills come from real queue position and real adverse selection rather
than from a fill-probability formula.

---

## 3. Market data and order entry protocols

### Feed levels
- **L1:** the BBO and the last trade.
- **L2 (market by price):** aggregated depth.
- **L3 (market by order):** every add, cancel, modify and execution. A full book can be rebuilt from
  L3 alone. Nasdaq TotalView-ITCH is the reference L3 feed.

### ITCH 5.0 (`feed/itch.hpp`)
ITCH messages are binary, fixed length and big-endian, delivered over UDP multicast (MoldUDP64). The
header is type (1 byte), stock locate (2), tracking number (2), then a 48-bit nanosecond timestamp
(6). Prices are `uint32` with 4 implied decimals. Each message updates the book as follows:

| Type | Message | Length | Book effect |
|---|---|---|---|
| A / F | Add order (F with market participant id) | 36 / 40 | new resting order |
| E | Order executed | 31 | reduce size by the shares executed |
| C | Executed with price | 36 | same, at a different price (e.g. auction) |
| X | Order cancel | 23 | reduce size (partial cancel) |
| D | Order delete | 19 | remove the order |
| U | Order replace | 35 | delete the old reference, add a new one (priority lost) |
| P | Trade (non-displayed) | 44 | none: a hidden order traded |

**Real feed handler concerns** (not simulated here):
- **A/B line arbitration:** the same feed arrives on two multicast lines; take whichever copy comes
  first.
- **Gap detection:** sequence numbers reveal lost packets, which are recovered from a retransmit
  server.
- **Snapshots:** a client joining late starts from a snapshot (GLIMPSE) rather than replaying the
  whole day.

*Headline test:* `itch_replay_rebuilds_simulated_book_exactly`. It runs the simulated exchange for
60,000 events and logs every book change as ITCH. It then decodes the stream, rebuilds the book, and
requires every order to match the exchange's own book, including the FIFO order inside each level.

### FIX 4.4 (`feed/fix.hpp`)
FIX is the text order-entry standard between the buy side, brokers and venues. A message is a run of
`tag=value` fields separated by SOH (0x01):
- The message starts `8=FIX.4.4|9=<BodyLength>|35=<MsgType>`.
- **BodyLength** counts the bytes from after the `9=` field to the SOH before `10=`.
- **CheckSum** (`10=`) is the byte sum mod 256, written as three digits.
- Main message types: `D` NewOrderSingle, `F` cancel request, `G` cancel/replace, `8`
  ExecutionReport.

The session layer (Logon, heartbeats, sequence numbers, resend requests) is what a FIX engine such as
QuickFIX adds on top. HFT venues use binary protocols instead: OUCH, iLink 3 (SBE), BOE.

The module has two encoders:
- A readable `Builder` built on `std::string`.
- An **allocation-free encoder** (`encode_new_order_fast`) that writes into a caller's buffer.

A test checks they produce identical bytes. In the pipeline demo, switching from one to the other
cuts FIX encoding from about 2.8 µs to about 0.2 µs. This is the low-latency lesson in miniature:
the hot path does no allocation.

---

## 4. Low-latency engineering

- **Measure percentiles, not means.** Report p50, p99, p99.9 and max. A system that is fast on
  average but stalls once per thousand messages loses on exactly the busy moments that matter.
  `lowlat/latency_histogram.hpp` keeps log-linear buckets, the idea behind HdrHistogram, with under
  1% relative error at any magnitude.
- **Coordinated omission.** If the load generator waits for each response before sending the next
  request, slow responses delay the requests that would have exposed them. The pipeline demo paces
  its feed at a fixed rate instead.
- **Timestamps.**
  - `rdtsc` reads the CPU cycle counter in about 7 ns, against about 25 ns for `steady_clock`.
  - It is not serialising, so tiny negative intervals across cores happen; clamp them.
  - Production systems timestamp packets on the NIC in hardware.
- **Lock-free hand-off** (`lowlat/spsc_queue.hpp`). One producer and one consumer share a ring
  buffer:
  - the capacity is a power of two, so the index wrap is a mask;
  - head and tail sit on separate cache lines, avoiding *false sharing*, where two cores fight over
    one 64-byte line;
  - each side caches the other side's index, cutting cross-core cache traffic;
  - stores use release ordering and loads use acquire, the minimum that makes the data visible
    before the index moves.

  This is the LMAX Disruptor and Rigtorp design.
- **No allocation on the hot path** (`lowlat/object_pool.hpp`). `malloc` can take locks and touch
  new pages. A pool preallocates all its memory and reuses slots LIFO, so the most recently freed
  slot, which is still in cache, is handed out first.
- **What the code does not do** (it needs root or special hardware):
  - pin threads to isolated cores (`isolcpus`, `taskset`);
  - disable frequency scaling and hyper-threading siblings;
  - use huge pages;
  - bypass the kernel network stack (Solarflare/AMD Onload, DPDK, `ef_vi`);
  - move the hot path onto FPGAs.

*Measured on this laptop:* ~150 ns order-book add, cancel or match; ~30 ns ITCH decode; ~60 ns
one-way SPSC hand-off; ~0.9 µs median tick-to-trade through three threads.

---

## 5. Microstructure signals and estimators

All are in `signals/microstructure.hpp`.

| Signal | Formula | What it says | Test |
|---|---|---|---|
| Imbalance | I = Q_b / (Q_b + Q_a) | Thin ask side: price likely to tick up | used by micro-price |
| Weighted mid | I·ask + (1−I)·bid | Leans toward the thin side | |
| **Micro-price** (Stoikov 2018) | mid + g(I, spread). g is solved from a Markov chain of (imbalance, spread) states: G₁ = (1−Q)⁻¹R, G_{k+1} = B G_k, B = (1−Q)⁻¹T | Martingale-corrected fair price; less noisy than the weighted mid | antisymmetric, increasing in I; beats the mid out of sample |
| **OFI** (Cont, Kukanov & Stoikov 2014) | e_n = q^b_n·1{P^b_n ≥ P^b_{n−1}} − q^b_{n−1}·1{P^b_n ≤ P^b_{n−1}} − q^a_n·1{P^a_n ≤ P^a_{n−1}} + q^a_{n−1}·1{P^a_n ≥ P^a_{n−1}}; ΔMid ≈ OFI / depth | Net pressure at the top of book drives short-term price changes, linearly | t-stat > 30, R² 0.2–0.5 on the simulated book |
| Tick rule / Lee-Ready | sign of the price change; trade vs mid | Classifies trades as buyer- or seller-initiated | |
| **Roll spread** (1984) | s = 2√(−Cov(Δp_t, Δp_{t−1})) | Bid-ask bounce makes price changes negatively autocorrelated | recovers a planted 10¢ spread |
| **Kyle's λ** (1985) | ΔP = λ · signed volume | Price impact per share; inverse of market depth | recovers the planted λ |
| Amihud (2002) | mean of \|r\| / dollar volume | Low-frequency illiquidity | closed form |
| **VPIN** (Easley, López de Prado & O'Hara 2012) | volume buckets; buy share Φ(ΔP/σ) (bulk classification); mean of \|V_B − V_S\| / V over n buckets | Order-flow toxicity | higher for one-sided flow |
| Realised variance, bipower variation | Σr², (π/2)Σ\|r_t\|\|r_{t−1}\| | RV includes jumps; BV is robust to them | BV ignores a 3% jump |

**Hawkes processes** (`sim/hawkes.hpp`). Order arrivals cluster: each event raises the intensity
λ(t) = μ + Σ α·e^{−β(t−tᵢ)}.
- The **branching ratio** n = α/β is the share of events triggered by earlier events. Equity order
  flow typically has n ≈ 0.7–0.9.
- The code simulates by Ogata thinning and fits by maximum likelihood, using an O(n) recursion.
- It checks the fit by the **time-rescaling theorem**: the compensator increments must be Exp(1).

---

## 6. Statistics for trading

All are in `stats/`.

- **OLS** with standard errors: hedge ratios, impact regressions, signal research.
- **Augmented Dickey-Fuller.**
  - The regression is Δy_t = c + γy_{t−1} + Σφᵢ Δy_{t−i} + ε, testing H₀: γ = 0 (a unit root,
    i.e. no mean reversion).
  - Lags are chosen by AIC.
  - Critical values come from MacKinnon's (2010) response surfaces. They are **not** Student-t.
  - A Monte Carlo test checks the empirical size is about 5%.
- **Engle-Granger cointegration.**
  1. Regress y on x by OLS to get the hedge ratio.
  2. Run ADF on the residual, with the two-variable critical values, which are stricter (5%: −3.34
     against −2.86) because the residual was fitted.
- **Ornstein-Uhlenbeck** process dX = θ(μ − X)dt + σdW.
  - Fit as an AR(1), X_{t+1} = a + bX_t: then θ = −ln b, μ = a / (1 − b), and the half-life is
    ln 2 / θ.
  - Rule of thumb: trade a spread only if its half-life is well inside your holding horizon.
- **Hurst exponent** (Var(x_{t+k} − x_t) ~ k^{2H}) and the **variance ratio** VR(q) (Lo-MacKinlay):
  - H < 0.5 or VR < 1: mean reverting;
  - H > 0.5 or VR > 1: trending.
- **Kalman filter regression.**
  - Observation y_t = α_t + β_t x_t + ε_t, with (α, β) a random walk.
  - The forecast error e_t over its variance √Q_t is the z-score of the spread.
  - The hedge ratio adapts without a fixed lookback window (Chan, *Algorithmic Trading*, ch. 3).
- **Welford, EWMA:** streaming mean and variance. Nelder-Mead: derivative-free optimiser, used for
  the Hawkes MLE.

---

## 7. Alpha families

All of these are bar strategies in `strategy/bar_strategies.hpp`, run through the event-driven
backtester. The tests plant a known structure in synthetic data and require each strategy to profit
*only* when its structure is present.

- **Trend: moving-average crossover and Donchian breakout.**
  - Go long when the fast MA is above the slow MA, or when price breaks the N-day high (the
    "Turtle" rules).
  - Donchian positions are sized so that a one-ATR move costs a fixed fraction of equity.
  - Trend following earns from autocorrelated returns. It loses on random walks and in
    mean-reverting markets.
- **Time-series momentum** (Moskowitz, Ooi & Pedersen 2012).
  - Position = sign of the trailing 12-month return × (target vol / realised vol).
  - Volatility targeting gives each asset an equal risk budget, and it is the reason TSMOM's
    drawdowns are controlled.
  - A test checks realised vol lands near the target.
- **Cross-sectional momentum** (Jegadeesh & Titman 1993). Rank stocks on their return from month −12
  to month −1 (skipping the most recent month, which tends to reverse). Buy the winners, sell the
  losers, rebalance monthly.
- **Mean reversion: Bollinger bands.** Fade moves beyond k standard deviations and exit at the mean.
  It is the mirror image of trend following: profitable on Ornstein-Uhlenbeck prices, ruinous in
  trends.
- **Statistical arbitrage: pairs trading.**
  1. Find a cointegrated pair (Engle-Granger on a formation window).
  2. Trade the spread s = log y − β log x on its z-score: enter at ±2, exit at ±0.5, stop at ±4.
  3. Choose between a static β and a Kalman filter that adapts it.
  The risks are that the relationship breaks (a regime change) and that the hedge ratio drifts. The
  stop-loss and the Kalman filter address those two risks in turn.

What these strategies earn, and why:
- trend and momentum are compensation for risk and for behavioural under-reaction;
- mean reversion is payment for providing liquidity;
- stat arb monetises relative mispricing.

None of the strategies is an edge on real markets by itself. They are the templates that real edges
are built on.

---

## 8. Market making

The market maker earns the spread and pays two costs:
- **Inventory risk:** holding a position while the price moves.
- **Adverse selection:** being filled by traders who know more than you. You get filled exactly when
  the price is about to move against you.

**Avellaneda-Stoikov (2008)** (`strategy/market_maker.hpp`):
- reservation price r = s − q·γσ²(T − t), shifted against your inventory q;
- optimal total spread δ_a + δ_b = γσ²(T − t) + (2/γ)·ln(1 + γ/k);
- quotes = r ± spread/2.

Here γ is risk aversion, σ the mid volatility, and k how fast the fill rate decays with distance from
the mid. Guéant, Lehalle & Fernandez-Tapia (2013) solved the version with an inventory cap. Desks
use the stationary form, with a fixed horizon.

In `algo-lab` the market maker quotes inside the zero-intelligence book (post-only, re-quoting every
0.5 s) against random flow:

| Quoter | Inventory sd | P&L / inventory sd |
|---|---|---|
| Symmetric ±2 ticks | 5.4 lots | 12k |
| Avellaneda-Stoikov, γ = 0.02 | **0.56 lots** | **101k** |

Higher γ cuts inventory risk further, but also the number of fills. In this simulation, quoting at
the touch is very profitable, because zero-intelligence market orders carry no information. On real
markets adverse selection eats much of that, which is why real market makers lean on short-term
signals such as micro-price and OFI to skew their quotes.

---

## 9. Optimal execution and transaction cost analysis

All are in `execution/execution.hpp`.

**Benchmarks:**
- **arrival price**, used for implementation shortfall;
- **VWAP**, the market's volume-weighted average price;
- **close**.

The benchmark you are judged on decides the algorithm you use.

**Schedules:**
- **TWAP:** equal slices in time.
- **VWAP:** slices follow the historical intraday volume curve, which is U-shaped. It tracks the
  market's VWAP closely: about 4 bps tracking error here, against 16 for TWAP.
- **POV (participation):** trade a fixed share of realised volume. It adapts to the actual volume,
  but its finish time is uncertain.
- **Implementation shortfall:** front-load the order to cut price risk, at the cost of more impact.

**Almgren-Chriss (2000).** Sell X shares in N intervals of length τ.
- Permanent impact is g(v) = γv and temporary impact h(v) = ε·sgn(v) + ηv, with η̃ = η − γτ/2.
- E[cost] = ½γX² + εΣ|n_k| + (η̃/τ)Σn_k².
- Var = σ²τ Σ x_k², where x_k is the holding after trade k.
- Minimising E + λVar gives x_j = X·sinh(κ(T − t_j)) / sinh(κT), where cosh(κτ) = 1 + κ̃²τ²/2 and
  κ̃² = λσ²/η̃.
- As λ → 0 this becomes TWAP. The tests check three things: the closed form beats random
  perturbations, Monte Carlo reproduces both the mean and the variance formula, and λ → 0 gives the
  straight line.

**Square-root impact law:** I = Y·σ·√(Q/V). Impact is concave in size: four times the size costs
twice as much. The law holds across assets and decades (Tóth et al. 2011; Bouchaud et al.,
*Trades, Quotes and Prices*, 2018), with Y of order 1.

**Implementation shortfall** (Perold 1988). Paper portfolio minus real portfolio, which splits into:
- **delay cost:** decision price → arrival price;
- **execution cost:** arrival price → fill prices (impact plus timing);
- **opportunity cost:** the unfilled shares × the move to the close;
- **fees.**

A test checks the parts add up to the total exactly.

---

## 10. Backtesting without fooling yourself

The engine is in `backtest/engine.hpp`; the statistics are in `analytics/metrics.hpp`.

**Event-driven, in this order on each bar:**
1. fill the orders placed on the previous bar, at this bar's open, limit or stop price;
2. mark to the close;
3. let the strategy decide.

A strategy therefore can never trade at a price it used to make its decision.

**The bugs that make backtests lie:**
- **Look-ahead.** Using information not available at decision time: same-bar fills, restated data,
  full-sample normalisation. Two tests catch it:
  - On a deterministic sawtooth, a correct engine must lose exactly 100 per round trip.
  - On random walks, a one-bar momentum rule must make nothing.
- **Survivorship bias.** Testing only on today's index members leaves out the companies that went
  bust. Fix it with point-in-time universes.
- **Unrealistic fills and costs.**
  - Model commission, half-spread, slippage and impact (`CostModel`: per-share and bps commission,
    with a minimum; half-spread; slippage; square-root impact; borrow; cash rate).
  - Limit orders fill only when touched, with gap handling. A buy limit fills at
    min(open, limit).
  - In the book simulator, passive fills depend on queue position.
- **Overfitting (multiple testing).** Try 100 parameter sets and the best will look good by chance.
  The tools against it:
  - **Probabilistic Sharpe Ratio** (Bailey & López de Prado 2012):
    PSR = Φ((SR − SR*)√(n−1) / √(1 − γ₃SR + (γ₄−1)/4·SR²)). This is the probability that the true
    Sharpe beats SR*, corrected for track length, skew and fat tails.
  - **Minimum track record length:** how long you must observe a strategy before believing it.
  - **Deflated Sharpe Ratio** (2014). PSR measured against the *expected maximum* Sharpe of N
    unskilled trials, E[max SR] ≈ √V·((1−γ)Φ⁻¹(1 − 1/N) + γΦ⁻¹(1 − 1/(Ne))). In the demo, the best
    of 100 MA pairs on a random walk shows PSR 0.87 but DSR 0.30. A test shows the best of 200 noise
    strategies passes PSR (0.996) and fails DSR (0.52).
  - **Walk-forward:** optimise on a window, test on the next window, roll forward. In-sample Sharpe
    is inflated; the out-of-sample number is the honest one.
  - **Stationary bootstrap:** a confidence interval for Sharpe that keeps autocorrelation.

**Metrics** (`summarize()`): CAGR, volatility, Sharpe, Sortino, maximum drawdown and its duration,
Calmar, hit rate, profit factor, skew, kurtosis, VaR and ES, turnover.

---

## 11. Risk management and controls

All are in `risk/risk.hpp`.

- **Pre-trade checks.** Every order passes these before it leaves:
  - fat-finger limits: maximum quantity and maximum notional;
  - a **price collar** around a reference price;
  - position and gross-exposure limits that count **open orders as if they all fill**;
  - a message-rate **throttle**;
  - a **kill switch**.

  US broker-dealers must have these under SEC Rule 15c3-5 (the Market Access Rule); in Europe,
  MiFID II RTS 6 sets the equivalent.
- **Knight Capital, 1 August 2012.** A dormant code path was reactivated by a bad deployment. It sent
  millions of child orders and lost about $440m in 45 minutes. Exposure limits that counted open
  orders, plus a working kill switch, would have stopped it.
- **Position keeping.** FIFO lots, realised and unrealised P&L, flips through zero, and fees
  (`PositionKeeper`; the backtester uses average cost).
- **VaR and ES:** historical, parametric normal, and Cornish-Fisher (skew and kurtosis adjusted).
  FRTB replaced 99% VaR with 97.5% ES. For a normal distribution the two are almost equal
  (2.338σ against 2.326σ), and a test checks this.
- **Drawdown guard:** stops trading when P&L falls a set amount below its peak, and stays stopped.

---

## 12. Position sizing and portfolio construction

All are in `portfolio/sizing.hpp`.

- **Kelly criterion.** f* = μ/σ² maximises long-run growth g(f) = fμ − ½f²σ².
  - At twice Kelly the growth is zero; beyond that, ruin.
  - Practitioners bet half Kelly or less, because μ is uncertain.
  - The discrete form is f* = p − q/b.
- **Volatility targeting:** scale exposure by target vol / forecast vol (EWMA). It is the main driver
  of risk-adjusted returns in trend and TSMOM strategies.
- **Risk parity / equal risk contribution** (Maillard, Roncalli & Teiletche 2010).
  - Choose weights so that each asset's RC_i = w_i(Σw)_i / σ_p is equal.
  - The code solves the convex form, ½y'Σy − b'ln y, by coordinate descent.
  - With equal correlations it reduces to inverse-volatility weights, and a test checks this.
- **Minimum variance** w ∝ Σ⁻¹1 and **mean-variance** w = Σ⁻¹μ/γ. Mean-variance is notorious for
  amplifying estimation error, which is why practitioners shrink Σ (Ledoit-Wolf) and constrain the
  weights.

---

## 13. What this project leaves out

- **Real venue connectivity:** multicast feeds, session-level FIX, binary order-entry protocols,
  colocation, kernel bypass.
- **Some order types:** pro-rata matching, auctions (open, close, volatility halts), hidden and
  iceberg orders, pegs.
- **Learning:** machine-learning alpha (gradient boosting and deep models on LOB features), and
  reinforcement learning for execution or market making.
- **Options market making:** vol surfaces, Greeks hedging. See the sibling repos `quant-lab` and
  `greeks-vol-surface`.
- **Multi-venue routing:** smart order routing and venue toxicity analysis.
- **Data:** corporate-action and survivorship-free databases. The CSV loader takes adjusted closes,
  but the data is yours to supply.

---

## 14. References

- Almgren, R. & Chriss, N. (2000). Optimal execution of portfolio transactions. *Journal of Risk*, 3.
- Amihud, Y. (2002). Illiquidity and stock returns. *Journal of Financial Markets*, 5.
- Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3).
- Bacry, E., Mastromatteo, I. & Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity*, 1.
- Bailey, D. & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2).
- Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*, 40(5).
- Barndorff-Nielsen, O. & Shephard, N. (2004). Power and bipower variation. *Journal of Financial Econometrics*, 2.
- Bouchaud, J.-P., Bonart, J., Donier, J. & Gould, M. (2018). *Trades, Quotes and Prices*. Cambridge.
- Cartea, Á., Jaimungal, S. & Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge.
- Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- Cont, R., Kukanov, A. & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1).
- Easley, D., López de Prado, M. & O'Hara, M. (2012). Flow toxicity and liquidity in a high-frequency world. *Review of Financial Studies*, 25(5).
- Engle, R. & Granger, C. (1987). Co-integration and error correction. *Econometrica*, 55.
- Guéant, O., Lehalle, C.-A. & Fernandez-Tapia, J. (2013). Dealing with the inventory risk. *Mathematics and Financial Economics*, 7.
- Hasbrouck, J. (2007). *Empirical Market Microstructure*. Oxford.
- Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*, 48.
- Kyle, A. (1985). Continuous auctions and insider trading. *Econometrica*, 53.
- Lo, A. & MacKinlay, C. (1988). Stock market prices do not follow random walks. *Review of Financial Studies*, 1.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- MacKinnon, J. (2010). Critical values for cointegration tests. Queen's University Working Paper 1227.
- Maillard, S., Roncalli, T. & Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4).
- Moskowitz, T., Ooi, Y. H. & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104.
- Nasdaq. *TotalView-ITCH 5.0 Specification*.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory*, 27.
- Perold, A. (1988). The implementation shortfall. *Journal of Portfolio Management*, 14(3).
- Roll, R. (1984). A simple implicit measure of the effective bid-ask spread. *Journal of Finance*, 39.
- Smith, E., Farmer, J. D., Gillemot, L. & Krishnamurthy, S. (2003). Statistical theory of the continuous double auction. *Quantitative Finance*, 3.
- Stoikov, S. (2018). The micro-price. *Quantitative Finance*, 18(12).
- Tóth, B. et al. (2011). Anomalous price impact and the critical nature of liquidity. *Physical Review X*, 1.
- Open-source designs consulted: Liquibook (OCI), CppTrader (chronoxor), hftbacktest (nkaz001), Rigtorp's SPSCQueue, the LMAX Disruptor, QuickFIX.
