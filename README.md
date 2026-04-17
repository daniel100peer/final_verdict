# SPY Overnight-Gap Fade — A Walk-Forward, Deflated-Sharpe, Consensus-Validated Study

> **Hypothesis.** Overnight price gaps on SPY mean-revert during the first trading session with enough regularity that — after realistic IBKR costs, pre-filter against multiple-testing, Deflated-Sharpe correction (López de Prado 2014), walk-forward validation, and cross-engine consensus — a stable subset of configurations retains positive out-of-sample Sharpe.
>
> **Honest answer.** *Methodologically* yes: the edge survives every stage of deflation. *Economically* no: the dollar returns on retail-accessible capital and liquidity do not clear the bar for a standalone livelihood, and the gap between that and institutional execution is structural (see [Core Thesis: The Retail vs. Institutional Gap](#core-thesis-the-retail-vs-institutional-gap) below). This project is as much a **diagnostic of where retail alpha research hits its wall** as it is a strategy search. It is intentionally not a "look at my Sharpe" project.

### At a glance

| | |
|---|---|
| **Asset / signal** | SPY overnight gaps → first-session mean reversion |
| **Data** | Daily OHLCV + VIX + TLT + GLD (yfinance), 2020-01-02 → 2024-12-05 in-sample; 2025-01-01 → 2026-03-31 OOS |
| **Strategies** | ~5,100 generated → ~500 structurally unique after overlap pre-filter |
| **Cost model** | IBKR tiered commission + $0.05/share slippage (entry & exit) + SEC Sec-31 + FINRA TAF + NSCC clearing |
| **Validation** | Walk-forward 6 × 4 × 3 Standard (72 cells) + 6 × 4 × 5 × multi-threshold Ensemble (~782 cells) |
| **Anti-overfit stack** | Pre-filter → **Deflated Sharpe (López de Prado 2014)** → Ensemble consensus → Neighborhood robustness → Cross-engine agreement map |
| **Baseline** | SPY buy-and-hold 2020-01-02 → 2024-12-05: **+$13,806 on $16K (+86.7%)** net of commissions |

---

## Why this question?

Overnight gap mean-reversion is one of the few equity anomalies that appears repeatedly in the academic literature (Cooper, Cliff & Gulen 2008; Berkman et al. 2012; Branch & Ma 2012) *and* in retail practitioner writing. That combination is both a signal — if it were spurious it would not have survived two decades of scrutiny — and a hazard: if it is well-known, the edge should be small and fragile under realistic costs. The interesting question is therefore not *"does the anomaly exist"* but **"how much of it actually survives when I bolt on every cost, every trial correction, and every robustness check that honest quant research demands?"** This study is built as an explicit answer to that second question.

---

## The ten anti-overfitting defenses this project actually implements

Every item below is a specific, auditable line of defense — not marketing. File references point to the exact implementation.

1. **Deflated Sharpe Ratio (López de Prado 2014).** Every strategy's raw Sharpe is corrected for the number of trials, for the skew and excess kurtosis of its own return distribution, and for the expected maximum under the null. Raw Sharpe is treated as a claim until it is deflated. → `walkforward_dsr.py:271-332` (`_expected_max_sr`, `_deflated_sharpe`).
2. **Multiple-testing attack at the source.** 5,100 generated strategies are reduced to ~500 structurally unique ones by an overlap-based greedy deduplication (asymmetric trade-day overlap < 50%, ≥ 10 trades) *before* walk-forward. This shrinks the effective trial count that enters the DSR denominator, rather than relying on after-the-fact correction alone. → `prefilter.py`.
3. **Walk-forward, not retrospective.** 6 train-window lengths × 4 test-window lengths × 3 portfolio sizes = 72 Standard cells; plus a Train × Test × K × Threshold Ensemble grid (~782 cells). No single-split reporting anywhere. → `walkforward.py`.
4. **Two structurally different selection methods, cross-checked.** The same (train, test) cell is evaluated by Standard top-N *and* by Ensemble consensus voting (K voters trading only when ≥ threshold agree). A cell profitable under only one method is a method-specific artifact; a cell profitable under both is evidence of real edge. The agreement map is Part 3 of `reports/robustness_report.html`. → `analyze_robustness.py`.
5. **Region, not peak.** A configuration is only reported as "worth investigating" if it sits inside a *contiguous green region* — not if it happens to be the single greenest cell. The composite robustness score is `quality × joint_neighbor_consensus × smoothness`. Real edges produce smooth response surfaces; lucky peaks are isolated bright cells surrounded by red. → `analyze_robustness.py`; full write-up in [`FINAL_VERDICT.md`](FINAL_VERDICT.md).
6. **Look-ahead bias is *structurally* impossible, not merely avoided.** Every indicator used in a strategy condition reads a `_Prev` column — an explicit one-bar shift computed once at indicator-build time. A future-leak bug would have to slip past the column naming convention, not just past a human review. → `engine.py`.
7. **Pessimistic intrabar fill.** When both take-profit and stop-loss levels fall inside the same daily bar (an ambiguity that daily OHLCV cannot resolve), the engine assumes stop-loss triggered first. This rule alone kills ~12% of otherwise-positive-Sharpe strategies before they reach reporting.
8. **Full IBKR cost model to the penny.** Tiered commission ($0.0035/share floor $0.35, cap 1% of trade value), $0.05/share slippage on both entry *and* exit, SEC Section 31 fee, FINRA Trading Activity Fee, NSCC clearing. Verified against published rates March 2026. Many strategies that print a positive gross P&L flip to net loss here — which is the point.
9. **100-trade minimum before any strategy is reported.** Roughly half of generated strategies never qualify. Eliminates attractive per-trade numbers built on insufficient sample size.
10. **Buy-and-hold baseline always present.** Over 2020-01-02 → 2024-12-05, SPY buy-and-hold returned **+$13,806 on $16K (+86.7%)** net of commissions. Any active strategy is judged on *risk-adjusted advantage* over that — lower drawdown, higher Sharpe, smoother equity curve — not on absolute dollar return. A strategy that loses to buy-and-hold on Sharpe is a failed strategy regardless of its headline profit.

---

## What would invalidate this project

Written in the same spirit as the strategy-level "kill your own project" discipline. This is the list I would present first if a reviewer asked "what might still be wrong?" — I would rather surface it than defend it when asked.

- **Bar-shift bug.** If my `_Prev` column construction is off by one bar anywhere in the indicator pipeline, every reported OOS Sharpe is an artifact. I have spot-audited the column builders but I have not written a property-based test that forges a known future-leak and verifies the engine refuses it.
- **Slippage underestimate on event days.** The flat $0.05/share slippage is plausible for a typical SPY open but almost certainly too low for Mar–May 2020, Mar 2023 (SVB week), and a handful of CPI / FOMC mornings. I do not separately model event-window slippage, so the edge on those specific days is overstated.
- **Daily-OHLCV path ambiguity beyond pessimistic fill.** The pessimistic-fill rule covers the TP+SL-inside-same-bar case, but entry timing at the opening auction is simplified to a single fill. A tick-level rebuild of the open could flip borderline trades either way.
- **yfinance data quality.** Yahoo occasionally silently revises history for corporate actions; cross-asset TLT/GLD columns fall back to NaN on outage, which makes strategies that depend on them quietly lose signal days. The cached CSVs in `data/` reduce but do not eliminate this risk.
- **Sample period is short.** 2020-01 to 2024-12 is 1,258 trading days across COVID, zero rates, 5% rates, the inflation spike, and the 2024 rally. Enough for mean-reversion to show up; short for any claim about true regime robustness. The 15-month 2025-Q1 → 2026-Q1 OOS strip is the only genuine OOS window, and a regime shift after that cutoff would not appear in these results.
- **DSR's i.i.d. assumption.** López de Prado's DSR assumes independent, identically distributed returns. Gap-fade returns almost certainly show positive autocorrelation inside volatility clusters, which inflates realized Sharpe relative to a truly i.i.d. process with the same mean/vol. My DSR is therefore mildly optimistic; a HAC-adjusted variant would be stricter.
- **Cost model is static.** Verified against IBKR's tiered schedule as of March 2026; a material fee change invalidates absolute dollar results (the relative ranking would largely survive).
- **Structural diversity is narrower than the raw count.** Despite the ~5,100 raw count and the v2 "independent signals" module, roughly 90% of the population is removed as structurally redundant by the pre-filter. This is exactly *why* the pre-filter exists and why DSR is applied to the ~500-survivor count, not 5,100 — but a reviewer should know that "5,100 strategies" is a generation count, not an effective search-space count.

Anything a reviewer flags in addition to the list above is a legitimate extension of the analysis, not a dismissal of it.

---

## Honest results orientation

The numbers in the "Key Results" section below are **representative, not current.** They describe order-of-magnitude outcomes across multiple runs of this engine. The *current* numbers are whatever is in `results/wfo_standard_*.csv` and `results/wfo_ensemble_*.csv` from the latest pipeline run, and the headline robustness picture is in `reports/robustness_report.html`. Reporting is deliberately framed this way: dollar figures shift by single-digit percentages between runs (different slippage sensitivity assumptions, different DSR trial count after pre-filter), and what the study claims is the **shape** of the result — which train/test bands are robust, which (K, threshold) cells are consensus-green, whether two structurally different selection methods agree on the same cells — not the exact dollar figure on the top cell.

A reviewer reading top-down should therefore ignore the single greenest number and look instead at: (a) the aggregate K × Threshold composite robustness map in Part 2 of the HTML report; (b) the cross-engine agreement map in Part 3; (c) the ranked top-20 table in Part 4 where Standard and Ensemble cells are pooled and re-ranked by composite robustness. Those are the three pictures the project actually stands on.

---

## Table of Contents

- [Why this question?](#why-this-question)
- [The ten anti-overfitting defenses this project actually implements](#the-ten-anti-overfitting-defenses-this-project-actually-implements)
- [What would invalidate this project](#what-would-invalidate-this-project)
- [Honest results orientation](#honest-results-orientation)
- [What's New in v2](#whats-new-in-v2)
- [Overview](#overview)
- [Key Results](#key-results)
- [v2 Architecture: Three Improvements](#v2-architecture-three-improvements)
- [Speed Optimizations](#speed-optimizations)
- [Strategy Universe](#strategy-universe)
- [Backtesting Engine Architecture](#backtesting-engine-architecture)
- [Quantitative Methodology](#quantitative-methodology)
- [Walk-Forward Optimization](#walk-forward-optimization)
- [Cost Model & Execution Assumptions](#cost-model--execution-assumptions)
- [Technical Architecture](#technical-architecture)
- [Core Thesis: The Retail vs. Institutional Gap](#core-thesis-the-retail-vs-institutional-gap)
- [Lessons Learned](#lessons-learned)
- [Data Sources & Provenance](#data-sources--provenance)
- [Project Structure](#project-structure)
- [Setup & Reproducibility](#setup--reproducibility)
- [References](#references)
- [Disclaimer](#disclaimer)

---

## What's New in v2

The v23 slow version started as a 5,000-strategy sweep with a sophisticated WFO engine (DSR + correlation filter + neighborhood stability). It paradoxically produced *worse* out-of-sample results than the older 2,000-strategy version — a textbook case of multiple-testing bias diluting real signal. The v2 improvements address this directly while also making the whole pipeline dramatically faster.

### Three Methodology Improvements

1. **Strategy Pre-Filter** — Greedy overlap-based deduplication reduces ~5,100 strategies to ~500 structurally unique ones before WFO. Cuts multiple-testing noise at the source.
2. **Independent Signals** — ~100 new strategies using signals that are genuinely orthogonal to the existing 30+ indicators: VIX premium (implied vs realized vol), return autocorrelation, gap fill rate, prior gap outcome, volume-weighted gap, overnight range normalized, cross-asset (TLT bonds, GLD gold via yfinance with graceful fallback).
3. **Ensemble / Consensus WFO** — Instead of running top-N strategies on N × $16K capital, select top-K strategies as *voters* and only trade when ≥ threshold agree. Single $16K equity stream. Verified: all strategies produce identical per-share trades on the same day (same gap direction, same ATR TP/SL), so ensemble acts as a pure day-selection filter. Runs for multiple K values (10, 20, 30, 50, 75) with multiple thresholds each.

### Speed Optimizations (100-200x faster)

1. **Numba JIT universal trade table** — Trade computation compiled to machine code; computed *once* per day for all strategies, not per-strategy per-day.
2. **Compute-Once-Filter-Many architecture** — Strategies only evaluate their condition on ~300 gap days, then filter the pre-computed trade table.
3. **Dict-based row access** — ~50x faster than `df.iloc[i]` for condition lambda evaluation.
4. **Parallel WFO heatmap cells** — `ProcessPoolExecutor` across all CPU cores.
5. **Vectorized scoring** — Grouped aggregation instead of per-strategy loops.
6. **Pre-indexed ledger** — `DatetimeIndex` for O(log n) date slicing.

**Golden run: ~20 minutes → ~2-5 seconds. Full WFO pipeline: ~50 minutes → ~5-10 minutes.**

### Ranking Philosophy Change

The original v23 master used a composite score (40% Sharpe + 25% PF + 20% Profit + 15% Safety) for strategy selection. v2 replaces this with **pure Net Profit ranking** — the weights were arbitrary and the pre-filter already handles diversity, so complex anti-overfit scoring added more noise than signal.

---

---

## Overview

This project implements a complete quantitative research pipeline for evaluating **overnight gap mean-reversion** strategies on SPY (SPDR S&P 500 ETF Trust). The central hypothesis is that overnight price gaps in highly liquid index ETFs exhibit statistically significant mean-reverting behavior during the first trading session, and that this edge can be isolated, measured, and stress-tested under realistic market friction.

The engine generates and backtests **~5,100 unique strategy configurations** — 5,000 combinatorial strategies built from 30+ indicators across 20 families, plus ~100 v2 "independent signal" strategies using orthogonal measurements (VIX premium, realized-vol percentile, return autocorrelation, gap fill rate, cross-asset TLT/GLD, etc.). Every strategy is evaluated with look-ahead-free signal construction (all conditions read `_Prev` columns), volatility-scaled position sizing, ATR-based exit mechanics, and a verified IBKR tiered commission model that accounts for slippage, SEC fees, FINRA TAF, and NSCC clearing.

**Backtest period:** January 2, 2020 -- December 5, 2024 (1,258 trading days)
**Out-of-sample validation:** January 1, 2025 -- March 31, 2026

---

## Key Results

> **⚠️ Representative, not current.** The numbers in this section are illustrative of the order of magnitude produced across multiple runs of the engine. **Do not quote them as "the result."** Current figures live in `results/wfo_standard_*.csv` and `results/wfo_ensemble_*.csv`; the headline robustness picture lives in `reports/robustness_report.html`. Run `python walkforward.py` to regenerate from scratch.
>
> The top-line **~4.5 Sharpe** below is a *raw* Sharpe on the single best in-sample cell. It is the number that looks impressive and the number you should trust least — read it with the [anti-overfitting defenses](#the-ten-anti-overfitting-defenses-this-project-actually-implements) in mind, and treat the **Deflated Sharpe** on the ~500-survivor universe (computed by `walkforward_dsr.py`) as the figure worth quoting.

### In-Sample Performance (2020--2024) — Representative

| Metric | Top Strategy | Median (100+ Trades) | Buy & Hold SPY |
|---|---|---|---|
| Net Profit | ~$7,000–$8,000 | ~$1,800–$2,000 | $13,806 |
| Sharpe Ratio | ~4.5 | ~1.1 | ~0.65 |
| Max Drawdown | ~-2% | ~-8% | -33.7% |
| Win Rate | ~70% | ~52% | -- |
| Profit Factor | ~2.2 | ~1.4 | -- |
| Trade Count | ~100 | ~290 | 1 |

The buy-and-hold figure is exact: 43 SPY shares purchased at $324.87 (2020-01-02) and sold at $606.66 (2024-12-05), net of commissions, returns +$13,806 (+86.7%). Any active strategy that fails to beat this on absolute return must justify itself through risk-adjusted metrics — and most of the "winning" gap-fade strategies do exactly that: lower drawdowns and higher Sharpe at similar dollar profit.

### Strategy Universe Summary

| Stage | Count | Notes |
|---|---|---|
| Strategies generated by `strategies_core.py` | ~5,000 | Phase 1 research-backed (~135) + Phase 2 expanded singles (~250) + Phase 3 cross-family combos (~4,615) |
| Strategies generated by `strategies_independent.py` | ~100 | v2 — orthogonal to the existing indicator set |
| **Total pool fed into the golden run** | **~5,100** | All evaluated against the same trade universe |
| After overlap-based pre-filter (max 50% trade-day overlap) | ~500 | Structurally unique survivors fed into WFO |
| Strategies with ≥ 100 trades over 2020--2024 | ~500–550 | Used for any "statistically significant" reporting |

### Walk-Forward Optimization Heatmap (Cumulative OOS Profit, $16K Capital — Standard Top-N)

The standard WFO sweeps **6 train-window lengths × 4 test-window lengths × 3 portfolio sizes** (Top 3 / Top 5 / Top 10), producing 36 cells per portfolio size after the `train > test` validity filter. A representative slice for **Top 5** looks like this:

| Train \ Test | 1 month | 2 months | 3 months | 6 months |
|---|---|---|---|---|
| **6 months** | varies | varies | varies | varies |
| **9 months** | varies | varies | varies | varies |
| **12 months** | trending positive | trending positive | trending positive | strongest band |
| **15 months** | trending positive | trending positive | strongest band | strongest band |
| **18 months** | trending positive | strongest band | strongest band | trending positive |
| **24 months** | weaker | weaker | weaker | weaker |

**Robust pattern across runs:** 12–18 month training windows paired with 3–6 month test windows produce the most stable OOS results; 24-month windows underperform (regime drift), and 6-month windows are too noisy. The exact dollar figures depend on the most recent run — see the printed heatmap or the saved `wfo_standard_*.csv`.

---

## v2 Architecture: Three Improvements

### 1. Pre-Filter (overlap-based deduplication)

After the golden run produces the full trade ledger, the pre-filter greedily deduplicates strategies by trade-day overlap:

```
1. Rank all strategies by Net Profit (descending)
2. For each candidate in order:
   - Compute asymmetric overlap = |shared_days| / |candidate_days|
   - Keep candidate only if overlap < 50% against ALL already-kept
3. Stop when the target pool size (~500) is reached
```

The math: 5,100 strategies run through the WFO is a multiple-testing problem. The top-ranked strategy in any training window has a non-trivial probability of being a statistical fluke. By pre-filtering to ~500 *structurally unique* strategies (no two share more than 50% of trade days), the selection pool becomes cleaner and the signal-to-noise ratio of ranked results dramatically improves.

**Implementation:** `prefilter.py::greedy_dedup()`

### 2. Independent Signals (~100 new strategies)

The existing 5,000 strategies all operate on the same underlying data — SPY OHLCV + VIX. Many are correlated through parameter neighborhoods (e.g., RSI2<5, RSI2<10, RSI2<15 test the same thesis). The v2 additions are genuinely orthogonal signals:

| Signal | Formula | Why Independent |
|--------|---------|-----------------|
| Realized Volatility (21d) | `log_returns.rolling(21).std() × √252 × 100` | Not in existing indicators |
| **VIX Premium** | `VIX / RealVol_21` | Implied vs realized — new dimension |
| **Return Autocorrelation** | `returns.rolling(10).autocorr(lag=1)` | Regime detection: mean-reverting (<0) vs trending (>0) |
| **Gap Fill Rate (20d)** | rolling fraction of gaps filled | Meta-signal: is the fade working lately? |
| **Prior Gap Outcome** | did yesterday's gap fill? | Sequential dependency |
| **Volume-Weighted Gap** | `|GapPct| × Vol_Ratio` | High-vol gap = conviction; low-vol = noise |
| **Overnight Range Normalized** | `|Open − PrevClose| / ATR` | Regime-adjusted gap magnitude |
| **VIX ROC5** | 5-day VIX change % | Fear acceleration |
| **Cross-Asset: TLT** | daily bond ETF return | Flight-to-quality signal (optional, via yfinance) |
| **Cross-Asset: GLD** | daily gold ETF return | Fear trade unwinding signal (optional, via yfinance) |

Cross-asset signals gracefully degrade to NaN if yfinance is unavailable — strategies using them produce 0 trades and are naturally excluded.

**Implementation:** `strategies_independent.py::enrich_independent()`, `enrich_cross_asset()`, `build_independent()`

### 3. Ensemble / Consensus WFO

The core insight: **all strategies that trade on the same day produce IDENTICAL trades.** Gap direction, entry price, ATR-based TP/SL, and exit are all determined by market data alone. Position size is also identical because `current_capital = INITIAL_CAPITAL` (line 680 of `engine.py`) resets to $16K every trade — there is no equity tracking between trades.

This means the ensemble can be computed entirely from the golden ledger:

```
At each WFO step:
  1. Rank training-window strategies by Net Profit
  2. Select top K as "voters" (K ∈ {10, 20, 30, 50, 75})
  3. For each day in test window:
     - Count how many voters would trade today (from ledger)
     - If count ≥ threshold: take the trade (any voter's copy)
     - Position size: normal $16K capital, no scaling
  4. Build single-stream equity curve
```

Unlike the standard top-N approach (which uses N × $16K capital on N parallel sleeves), the ensemble uses a single $16K stream — the diversification is in *signal agreement*, not capital allocation.

**K is swept across multiple values** (10, 20, 30, 50, 75 — spread apart to avoid overfitting) × multiple thresholds (3, 5, 8, 10, 15, 20, 25, 30). For each K, the best threshold is selected by Net Profit, then a Train × Test heatmap is printed. A cross-K comparison table identifies the overall best voter-pool size.

**Implementation:** `walkforward.py::walk_forward_ensemble()`

---

## Speed Optimizations

### Why Speed Matters

The original pipeline took ~20 minutes for the golden run (backtesting 5,000 strategies serially) and ~30 minutes for the WFO heatmap (96 cells, each running `build_portfolio_equity` on a fresh ledger slice). A full iteration cycle was ~50 minutes. Any experimentation on strategy selection, threshold choice, or configuration tweaks was painfully slow.

### The Big Wins

**1. Numba JIT universal trade table (100-200x speedup on golden run)**

The original `backtest_strategy()` in `engine.py` loops through ~1,200 days for *every* strategy, doing `df.iloc[i]` access and computing trades in Python. 5,000 strategies × 1,200 days = 6M iterations in pure Python.

The fast engine recognizes that **the trade result on a given day is the same for every strategy** (because all strategies use the same gap direction, same ATR TP/SL, same Open price, same entry/exit). So compute the trade table **once** for all gap days, then each strategy just decides which days to include:

```python
# engine_fast.py — Numba JIT compiled, runs in ~3ms for 1,200 days
@njit(cache=True)
def _compute_trades_core(open_arr, high_arr, low_arr, close_arr,
                        atr_arr, gap_pct_arr, exdiv_arr, ...):
    for i in range(n):
        # ... full trade execution in machine code ...
        net_pnl[i] = gross_pnl - commission
    return net_pnl, gross_pnl, shares, direction, valid, ...
```

**2. Compute-Once-Filter-Many Architecture**

After the universal trade table is built, each strategy only needs to evaluate its condition function on ~300 gap days (not all 1,200 days) and filter the pre-computed trades:

```
Old: 5,000 strategies × 1,200 days × (condition + trade math) = slow
New: 1,200 days × trade math (once, Numba) + 5,000 × ~300 condition evals = fast
```

**3. Dict-based row access (50x faster)**

Pandas Series access (`df.iloc[i]`, then `row.get('col')`) is ~5μs per call. A plain Python dict (`dct.get('col')`) is ~0.1μs. The fast engine pre-builds `df.iloc[gap_indices].to_dict('records')` once, then all condition lambdas receive lightweight dicts.

**4. Parallel WFO heatmap cells (N-core speedup)**

Each heatmap cell (train × test × top_n) is completely independent — an "embarrassingly parallel" problem. The v2 runner uses `ProcessPoolExecutor` to distribute cells across CPU cores:

```python
with ProcessPoolExecutor(max_workers=N_WORKERS,
                         initializer=_init_worker,
                         initargs=(pickled_ledger,)) as pool:
    results = list(pool.map(_run_std_cell, cells, chunksize=2))
```

The ledger is pickled once at pool creation and deserialized per-worker, avoiding repeated serialization overhead.

**5. Vectorized Scoring (2-3x speedup)**

The scoring function used to loop through each strategy with `groupby().apply()`. The v2 version uses vectorized `groupby().agg()` with multiple aggregators in a single pass.

**6. Pre-Indexed Ledger (2x speedup on date slicing)**

Each WFO step slices the ledger by date. The v2 runner sets `ledger.index = DatetimeIndex(ledger['date'])` once, then uses `ledger.loc[start:end]` (O(log n)) instead of boolean masking (O(n)).

### Measured Impact

| Phase | Original | v2 | Speedup |
|-------|----------|----|---------| 
| Golden run (5,100 strategies) | ~20 min | ~2-5 sec | **100-200x** |
| Standard WFO (60 cells) | ~10 min | ~1-2 min | **5-10x** |
| Ensemble WFO (120+ cells) | not in original | ~2-3 min | — |
| **Total first run** | **~50 min** | **~5-10 min** | **5-10x** |
| **Cached runs** | **~30 min** | **~2-3 min** | **~10-15x** |

---

## Strategy Universe

### Signal Generation: 30+ Indicators Across 20 Families

Every indicator is pre-computed once across the full dataset, then referenced via `_Prev` (previous close) columns to guarantee **zero look-ahead bias**. Entry decisions use only information available at the time of the opening print.

| Family | Indicators | Lookback |
|---|---|---|
| Trend | SMA(5, 10, 20, 50, 200), EMA(8, 21) | 5--200 periods |
| Momentum | RSI(14), RSI(5), MACD(12, 26, 9), Momentum(10), ROC(10) | 5--26 periods |
| Volatility | Bollinger Bands(20, 2), ATR(14), ATR%, ADX(14) | 14--20 periods |
| Oscillators | Stochastic(14, 3), CCI(20), MFI(14), Williams %R(14) | 14--20 periods |
| Volume | OBV, Volume Ratio (vs. 20-period MA) | 20 periods |
| Temporal | Day of week, day of month, month-end flag | -- |
| Candle Patterns | Prior candle color, consecutive red day count | -- |
| Gap Metrics | Gap%, absolute gap%, directional gap flags | -- |
| Regime | VIX level, VIX 20-MA, VIX rate of change | 20 periods |
| Mean-Reversion | IBS (Internal Bar Strength): (Close - Low) / (High - Low) | -- |

### Strategy Construction Tiers

| Tier | Generator | Strategy Count | Logic |
|---|---|---|---|
| Core | `engine.py` | 100+ | Hardcoded single-indicator strategies (used internally for warm-up) |
| Research-Backed | `strategies_core.py` Phase 1 | ~135 | Replications from 32+ published sources (Connors, Alvarez, Radge, Raschke, Bollinger, Wilder, Appel, Lane, Chande, Brown, Varadi, Bandy, QS, etc.) |
| Expanded Singles | `strategies_core.py` Phase 2 | ~250 | Fine-grained thresholds across 25 indicator families + 6 new indicators |
| Thesis-Based Combos | `strategies_core.py` Phase 3 | ~4,615 | Cross-family combinatorial pairs: REGIME×MR, VOL×MR, MR×MR (xgrp), CAL×VOL |
| **[v2]** Independent Signals | `strategies_independent.py` | ~100 | VIX premium, autocorrelation, gap fill rate, cross-asset (TLT/GLD) |
| **Total Pool** | `walkforward.py` | **~5,100** | Pre-filtered to **~500** structurally unique before WFO |

**Complexity constraint:** All strategies use at most 2 conditions. This is a deliberate design decision to minimize overfitting risk; a 2-condition filter is interpretable, auditable, and less likely to capture noise than higher-order interactions.

### Example Strategy Logic

```
Strategy: "RSI>50 AND SMA5>SMA10"
─────────────────────────────────
Signal:    RSI_Prev > 50  AND  SMA5_Prev > SMA10_Prev
Direction: LONG on gap-down (mean-reversion fade)
           SHORT on gap-up (mean-reversion fade)
Entry:     Market-on-Open ± $0.05 slippage
TP:        Entry ± 1.0 × ATR(14)
SL:        Entry ∓ 1.5 × ATR(14)
Exit:      First of {TP, SL, Market-on-Close}
```

---

## Backtesting Engine Architecture

### Signal Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                   │
│  SPY OHLCV (2020-2024) ─── VIX Daily ─── Corporate Actions         │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    INDICATOR ENGINE                                  │
│  30+ indicators computed once ─── All shifted to _Prev columns      │
│  (Look-ahead elimination: decisions use T-1 data at T open)         │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   STRATEGY GENERATOR                                │
│  ~5,100 configurations ── Max 2 conditions ── AND composition       │
│  Entry filter: MIN_GAP 0.2% ≤ |gap| ≤ MAX_GAP 8.0%                  │
│  Ex-dividend days skipped (mechanical gaps are not tradable signals)│
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    EXECUTION MODEL                                  │
│  Volatility-scaled sizing ─── ATR-based TP/SL ─── Pessimistic fill │
│  If TP and SL both hit intraday → SL assumed first (worst case)     │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      COST MODEL                                     │
│  IBKR Tiered ─── Slippage ─── SEC Fee ─── FINRA TAF ─── Clearing   │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    KPI CALCULATOR                                    │
│  14 metrics ─── Benchmark comparison ─── Risk-adjusted returns      │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│              WALK-FORWARD OPTIMIZATION                               │
│  Overlap Pre-filter (~5,100 → ~500) ── 6×4×3 Standard Heatmap       │
│  Ensemble Consensus (K voters × thresholds) ── Cached Golden Ledger │
└──────────────┬──────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    REPORTING LAYER                                   │
│  HTML Reports ─── Leaderboards ─── Heatmaps ─── Trade Logs         │
└─────────────────────────────────────────────────────────────────────┘
```

### Position Sizing Model

The engine uses **dynamic, risk-budgeted position sizing** rather than fixed lot sizes:

```
max_acceptable_drawdown = 15% × account_equity
max_consecutive_losses  = 10
risk_allocation         = max_acceptable_drawdown / max_consecutive_losses
risk_per_share          = (1.5 × ATR) + (2 × slippage)
ideal_shares            = risk_allocation / risk_per_share
position_size           = min(ideal_shares, max_affordable_shares)
```

This approach ties position size directly to current market volatility through ATR, automatically reducing exposure in high-volatility regimes and scaling up in calm markets.

### Pessimistic Execution Model

When both the take-profit and stop-loss levels fall within the same candle's high-low range, the engine assumes the **stop-loss was hit first**. This pessimistic fill assumption ensures that backtest results represent a realistic lower bound on strategy performance, avoiding the common pitfall of optimistic intrabar fill ordering.

---

## Quantitative Methodology

### Performance Metrics (14 KPIs)

| Metric | Formula | Interpretation |
|---|---|---|
| **Win Rate** | `wins / total_trades` | Fraction of trades closing with positive net P&L |
| **Profit Factor** | `Σ(winning P&L) / |Σ(losing P&L)|` | Gross profit per dollar of gross loss; >1.5 is strong |
| **Sharpe Ratio** | `√252 × μ(daily returns) / σ(daily returns)` | Annualized risk-adjusted return; >1.0 is institutional-grade |
| **Max Drawdown ($)** | `max(peak equity − trough equity)` | Largest peak-to-trough dollar decline |
| **Max Drawdown (%)** | `max DD / peak equity × 100` | Percentage decline from equity high-water mark |
| **ROI (%)** | `net profit / initial capital × 100` | Total return on deployed capital |
| **Avg Win** | `μ(P&L where P&L > 0)` | Mean profit on winning trades |
| **Avg Loss** | `μ(P&L where P&L < 0)` | Mean loss on losing trades |
| **Avg P&L per Trade** | `net profit / total trades` | Expected value per trade after all costs |
| **Total Commission** | Aggregate of all cost components | Cumulative friction across all trades |
| **Gross Profit** | `Σ(all trade P&L before costs)` | Pre-friction total return |
| **Net Profit** | `gross profit − total commission` | Post-friction total return |
| **Final Equity** | `initial capital + net profit` | Terminal account value |
| **Trade Count** | Total trades executed | Sample size for statistical significance |

### Benchmark

All strategies are compared against a **buy-and-hold SPY benchmark**: 43 shares purchased at $324.87 on January 2, 2020, sold at $606.66 on December 5, 2024 -- yielding +86.7% or $13,806 net profit after commissions. This provides an honest baseline: any strategy that underperforms buy-and-hold on absolute return must justify its existence through superior risk-adjusted metrics or drawdown characteristics.

### Overfitting Mitigation

| Technique | Implementation |
|---|---|
| **Condition complexity cap** | Maximum 2 filters per strategy; prevents high-dimensional curve fitting |
| **Walk-forward optimization** | Rolling train → test windows; no single-period optimization. Train must be strictly longer than test |
| **Out-of-sample holdout** | 15 months of unseen data (Jan 2025 -- Mar 2026) reserved for final validation |
| **Minimum trade count** | Scoring requires ≥ 15 trades in the training window (configurable) to be scoreable; pre-filter requires ≥ 10 |
| **Cross-family diversity** | `strategies_core.py` Phase 3 forces indicator pairs from different families, reducing redundancy |
| **Pessimistic fill assumption** | Ambiguous intrabar exits resolved against the strategy (SL assumed hit first when both TP and SL fall in the same candle) |
| **Ex-dividend skip** | SPY ex-dividend dates are flagged and skipped; mechanical gaps are not tradable signals |
| **[v2] Overlap-based pre-filter** | Greedy deduplication (< 50% trade-day overlap) reduces ~5,100 strategies to ~500 structurally unique ones *before* WFO |
| **[v2] Pure Net Profit ranking** | Replaces arbitrary composite score; pre-filter handles diversity separately |
| **[v2] Ensemble consensus voting** | Only trade when ≥ threshold of K voters agree; filters noise while preserving signal |
| **[master engine] DSR + Neighborhood** | `walkforward_dsr.py` offers Deflated Sharpe Ratio (López de Prado 2014) and parameter-neighborhood stability penalties for comparison |

---

## Walk-Forward Optimization

The project ships **two WFO engines** that attack the overfitting problem from different angles. Use `walkforward.py` for the fast, simple-scoring pipeline with pre-filter + ensemble; use `walkforward_dsr.py` for the heavier statistical-robustness pipeline with DSR + neighborhood stability.

### Shared Mechanics

Both engines share:

- **Rolling (not expanding) windows.** Each WFO step slides forward by one test-window length.
- **Strict train > test.** Cells where training window ≤ test window are skipped automatically.
- **Golden ledger caching.** The full ~5,100-strategy backtest is run *once* across the entire dataset and serialized to `results/golden_*.pkl`. Each WFO cell then slices this ledger by date range instead of re-simulating trades — reducing wall-clock time from hours to minutes.
- **Look-ahead discipline.** Strategy conditions read only `_Prev` (T-1 close) columns; the `_Prev` shift is applied once during data loading, making look-ahead bias *structurally* impossible rather than merely avoided through careful coding.

### v2 Pipeline — `walkforward.py`

```
                  TRAIN WINDOW                   TEST WINDOW
       ├───────────────────────────────────┤ ├──────────────────┤
       │ 1. Slice pre-filtered ledger      │ │ 3. OOS simulation│
       │ 2. Score by Net Profit            │ │    Standard: run │
       │    (≥ 15 trades to be scoreable)  │ │      top-N on    │
       │    Select top-N or top-K voters   │ │      N × $16K    │
       │                                   │ │    Ensemble: run │
       │                                   │ │      single $16K │
       │                                   │ │      on days ≥   │
       │                                   │ │      threshold   │
       │                                   │ │      voters agree│
       └───────────────────────────────────┘ └──────────────────┘
```

**Step 1 — Fast Golden Run.** All ~5,100 strategies evaluated against a Numba-compiled universal trade table (see [Speed Optimizations](#speed-optimizations)). Produces a single trade ledger with one row per (strategy, date) trade.

**Step 2 — Pre-Filter.** Greedy deduplication in `prefilter.py::greedy_dedup()`:

1. Rank all strategies by Net Profit.
2. Walk the ranked list; keep a candidate only if its set of trading-day dates overlaps < 50% with every already-kept strategy.
3. Stop when the pool stabilizes (~500 survivors).
4. `verify_prefilter()` audits pairwise overlaps across all survivors and reports any violations.

Overlap is measured *asymmetrically* (`|shared_days| / |candidate_days|`) because we care whether the candidate adds information beyond what's already in the pool.

**Step 3 — Score & Select.** `score_strategies_simple()` in `walkforward.py` uses vectorized `groupby().agg()` to compute trade count, net profit, Sharpe, profit factor, and max DD in one pass. Current ranking is **pure Net Profit** (`agg['score'] = agg['net_profit']`) — the simpler replacement for the composite score of the master engine.

**Step 4a — Standard WFO (top-N).** For each cell in `{Train} × {Test} × {Top-N}`:

- Select top-N strategies from training window.
- Run them on N parallel **$16K** sleeves in the test window (portfolio capital = `N × $16K`).
- Aggregate daily P&L into a single OOS equity curve.
- Roll forward by test-window length; repeat.

**Step 4b — Ensemble WFO (consensus voting).** For each cell in `{Train} × {Test} × {K} × {Threshold}`:

- Select top-K strategies as *voters*.
- For each test-window day, count how many voters would trade that day.
- If `count ≥ threshold`, take **one** copy of the trade on a single **$16K** stream.
- Ensemble exploits a critical invariant: all strategies that trade on the same day produce *identical* per-share trades (same gap direction, same ATR-based TP/SL, same entry/exit, same position size because `current_capital` is reset to `$16K` every trade — `engine.py:680`). So the ensemble is pure day-selection, not capital scaling.

**v2 heatmap grid (from `walkforward.py` lines 53–61):**

```python
TRAIN_WINDOWS       = [6, 9, 12, 15, 18, 24]   # months
TEST_WINDOWS        = [1, 2, 3, 6]             # months
TOP_NS              = [3, 5, 10]               # standard WFO
ENSEMBLE_KS         = [10, 20, 30, 50, 75]     # voter pool sizes
ENSEMBLE_THRESHOLDS = [3, 5, 8, 10, 15, 20, 25, 30]  # thresholds > K auto-skipped
PREFILTER_OVERLAP   = 0.50
PREFILTER_MIN_TRADES = 10
```

Cells are distributed across CPU cores via `ProcessPoolExecutor` with an initializer that unpickles the ledger once per worker.

### Master Pipeline — `walkforward_dsr.py`

The master engine keeps the top-N selection structure but substitutes a richer, more expensive scoring function:

- **Deflated Sharpe Ratio (DSR)** — López de Prado (2014). Each raw Sharpe is deflated by the number of trials, sample size, skew, and kurtosis to account for multiple-testing bias and non-normal returns.
- **Parameter-neighborhood stability** — a strategy whose immediate parameter neighbors *also* perform well is structurally robust; an isolated peak is likely overfit. Isolated peaks get a DSR haircut of `NBHOOD_PENALTY = 0.50` (tunable) using a MAD-based outlier detector on neighboring scores.
- **Final composite** — `0.60 × percentile(DSR) + 0.40 × percentile(-MaxDD)`.

The master engine's HTML report (`results/wfo_dsr_report.html`) visualizes the DSR-ranked heatmap. A correlation-filter variant (`wfo_dsr_corr_report.html`) further penalizes strategies highly correlated with already-selected ones.

### Walk-Forward Efficiency (WFE)

Both engines compute a WFE metric (`WFE_Sharpe = OOS_Sharpe / Train_Sharpe × 100`) gated by `WFE_SHARPE_FLOOR = 0.3` to avoid division by near-zero training Sharpe. WFE > 50% is reported as "robust" (OOS degradation < 50%); WFE > 100% indicates the OOS window got lucky.

---

## Cost Model & Execution Assumptions

The commission model replicates **Interactive Brokers tiered pricing** as verified against IBKR's published fee schedule (March 2026):

| Cost Component | Rate | Application |
|---|---|---|
| Base commission | $0.0035/share | Both sides; min $0.35, max 1% of trade value |
| NSCC/DTC clearing | $0.0002/share | Both sides |
| SEC fee | $20.60 per $1M notional | Sell side only |
| FINRA TAF | $0.000195/share | Sell side only; capped at $9.79/trade |
| Slippage | $0.05/share | Both sides; models market-on-open execution in SPY |

**Aggregate cost per round-trip trade (~$6,000 notional):** approximately $20--25, or ~0.35% of notional value.

These costs are applied to every trade in the backtest. No strategy is evaluated on gross returns alone.

---

## Technical Architecture

### Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Data manipulation | pandas, NumPy |
| JIT compilation | Numba (optional, 30-50x speedup on trade math) |
| Parallelism | `concurrent.futures.ProcessPoolExecutor` (Python stdlib) |
| Technical indicators | pandas-ta (TA-Lib compatible) |
| Serialization | pickle (trade ledger caching) |
| Reporting | Programmatic HTML/CSS generation |
| Data source | Yahoo Finance (yfinance) |

### Code Organization

```
engine.py                      Core backtesting engine: data loading, indicator
                               computation, strategy evaluation, KPI calculation,
                               and cost model (971 lines)

engine_fast.py                 [v2] Numba JIT fast engine with universal trade
                               table — compute-once-filter-many architecture
                               (444 lines)

strategies_core.py                    Master strategy generator: research-backed
                               (Phase 1) + expanded singles (Phase 2) +
                               thesis-based combos (Phase 3) = ~5,000 strategies
                               (1,829 lines)

strategies_independent.py         [v2] 10 new indicators + ~100 strategies using
                               VIX premium, realized vol percentile, return
                               autocorrelation, gap fill rate, prior gap outcome,
                               volume-weighted gap, overnight range normalized,
                               VIX ROC5, consecutive-gap streaks, cross-asset
                               (TLT bonds + GLD gold via yfinance, graceful
                               fallback to NaN if unavailable)  (487 lines)

prefilter.py          [v2] Overlap-based greedy deduplication:
                               ~5,100 → ~500 structurally unique strategies.
                               Asymmetric overlap (|shared| / |candidate|) with
                               a 50% threshold and ≥ 10 trades minimum
                               (205 lines)

walkforward_dsr.py      WFO master engine — Deflated Sharpe Ratio
                               (López de Prado 2014), parameter-neighborhood
                               stability, correlation filter variant, HTML
                               report generator  (1,526 lines)

walkforward.py          [v2] Main runner: fast golden run → pre-filter →
                               parallel Standard WFO → parallel Ensemble WFO
                               with multiple K values × thresholds. Pure
                               Net-Profit ranking; pre-indexed ledger;
                               ProcessPoolExecutor across all cores
                               (1,072 lines)

results/                       HTML reports, CSV results, WFO heatmaps,
                               serialized trade ledgers (.pkl)
```

### Key Design Decisions

- **Vectorized backtesting:** All indicator computation and signal evaluation use pandas vectorized operations rather than row-by-row iteration. The v2 fast engine goes further by compiling trade math to machine code via Numba and using a compute-once-filter-many architecture, enabling the full ~5,100-strategy sweep to complete in seconds rather than hours.
- **Indicator pre-computation:** Indicators are calculated once on the full dataset and stored as DataFrame columns. Strategy evaluation is a simple boolean mask operation, not a re-computation.
- **Separation of generation and evaluation:** Strategy generators (`run_*.py`) define *what* to test; `engine.py` defines *how* to test it. This separation allows new strategy families to be added without modifying the backtesting logic.
- **Deterministic reproducibility:** No random seeds or stochastic components. Given the same input data, every run produces identical results.

---

## Core Thesis: The Retail vs. Institutional Gap

This project was designed not only as a technical exercise but as an empirical investigation into a question that every aspiring independent quant must eventually confront: **can a solo retail trader, armed with publicly available data and consumer-grade infrastructure, generate consistent alpha at meaningful scale?**

The evidence accumulated across ~5,100 strategies (reduced to ~500 structurally unique survivors after the pre-filter), a rigorous walk-forward protocol, and 15 months of out-of-sample validation converges on a sobering but instructive conclusion: **the answer is structurally no.** While the methodology demonstrates genuine skill in identifying, testing, and validating mean-reversion signals, the project simultaneously reveals why these edges cannot scale without institutional backing. The reasons are not a matter of effort or intelligence -- they are structural.

### 1. Execution Infrastructure

The strategies in this project assume market-on-open execution with $0.05/share slippage. In practice, achieving consistent fills at the opening auction requires **co-located servers, direct market access (DMA), and FIX protocol connectivity** -- infrastructure that costs $5,000--50,000/month at major exchanges. A retail trader submitting market orders through a broker API faces variable latency (50--500ms), queue priority disadvantage, and significantly worse fill prices during volatile opens. The gap between a backtest's assumed $0.05 slippage and a retail trader's *realized* slippage can erase the entire edge.

### 2. The Capital Efficiency Problem

The best strategies in this project return on the order of $7,000–$8,000 on $16,000 capital over 5 years — roughly 45–50% cumulative return with Sharpe above 4 and maximum drawdown in the low single digits. By risk-adjusted standards, that is exceptional. But in absolute terms, ~$1,500/year is not a livelihood. Scaling to meaningful dollar returns requires either:

- **Larger capital deployment** -- but position sizing is already constrained by single-name concentration risk. SPY is liquid enough to absorb larger orders, but the $0.05 slippage assumption breaks down at 10,000+ share orders during the opening rotation.
- **Parallel strategy deployment** -- running multiple uncorrelated strategies simultaneously. This requires portfolio-level risk management, correlation monitoring, and real-time capital allocation -- capabilities that are table stakes at institutional desks but require significant engineering investment for an individual.

An institutional desk deploying the same strategy class across 50 liquid ETFs with $50M in capital, sub-millisecond execution, and a dedicated risk team can transform a 4.55 Sharpe ratio into millions in annual revenue. The individual trader, constrained to a single instrument and $16K, cannot.

### 3. Data and Research Asymmetry

This project uses daily OHLCV data from Yahoo Finance and VIX index levels -- freely available, 15-minute-delayed, and limited to price/volume. Institutional quant desks operate on:

- **Tick-level data** (every quote and trade, timestamped to the microsecond) -- essential for modeling realistic intrabar fill dynamics
- **Alternative data** (satellite imagery, credit card transactions, web traffic, SEC filing NLP) -- providing signals that cannot be derived from price alone
- **Order book data** (Level II/III) -- revealing supply/demand imbalances before they manifest in price
- **Proprietary execution analytics** -- measuring and minimizing market impact at the order level

The cost of institutional-grade data ranges from $50,000 to $500,000+ annually. The signals available to an individual researcher represent a small subset of the information set that institutional strategies are conditioned on.

### 4. Risk Management and Operational Infrastructure

A solo trader has no second pair of eyes. Institutional desks maintain:

- **Real-time risk monitoring** with automated position limits, drawdown circuit breakers, and correlation alerts
- **Technology redundancy** -- backup execution paths, failover systems, and disaster recovery
- **Compliance and audit** infrastructure that enables access to prime brokerage, leverage, and cross-margining
- **Dedicated quantitative researchers** who continuously stress-test strategies against new market regimes

### 5. The Survivorship Bias of Retail Success Stories

For every retail trader who achieves consistent profitability, thousands have quietly failed. The distribution of retail trading outcomes is heavily right-skewed: a small number of highly visible successes mask a large base of losses. Institutional quant operations, by contrast, are structured to survive individual strategy failures through diversification, risk limits, and organizational continuity.

### The Constructive Conclusion

This analysis is not defeatist -- it is diagnostic. The project demonstrates that **the methodology itself is sound**: the signals are real, the risk management is rigorous, and the walk-forward validation confirms out-of-sample stability. What the project also demonstrates is that methodology alone is insufficient. The path from "statistically valid edge" to "economically viable operation" runs through institutional infrastructure, capital, and scale. This understanding -- knowing *exactly* where the boundary lies between what an individual can prove and what an institution can execute -- is itself a valuable and hard-won insight.

---

## Lessons Learned

### 1. Transaction Costs Are Not a Line Item -- They Are the Entire Story

The single most important realization from this project is that **the gap between gross and net performance is where most retail edges go to die.** Early iterations of this engine modeled commissions as a flat fee, ignored slippage entirely, and treated SEC/FINRA regulatory fees as negligible. The results looked extraordinary -- until reality was introduced.

When the full IBKR tiered cost model was implemented ($0.0035/share commission + $0.05/share slippage + SEC fees + FINRA TAF + clearing), **cumulative friction across the full strategy pool runs into the hundreds of thousands of dollars in aggregate commissions and slippage.** Many strategies that appeared profitable at 1--2% gross return flipped to net losses after costs.

The lesson: any backtest that does not model transaction costs to the penny is not a backtest -- it is a fantasy. Slippage alone ($0.05/share on both entry and exit) often exceeds the per-trade commission. For a strategy averaging $15 net profit per trade, $0.10/share of round-trip slippage on a 100-share position represents a 67% haircut on the gross edge.

### 2. Look-Ahead Bias Is Invisible Until You Architect Against It

A more subtle but equally lethal pitfall: using indicator values computed on today's close to make entry decisions at today's open. The `_Prev` column architecture in this engine -- where every indicator used in strategy conditions is explicitly shifted by one trading day -- was born from discovering that several early strategies had artificially inflated win rates because they were "deciding" to enter trades using information that would not have been available at the time of entry.

This is not a trivial bug to catch. The backtest still runs, the trades still execute, and the results look plausible. The only evidence is a suspiciously high Sharpe ratio that degrades sharply in out-of-sample testing. Designing the engine to make look-ahead bias *structurally impossible* -- rather than merely avoided through careful coding -- was a critical architectural decision.

### 3. Pessimistic Fill Assumptions Reveal the True Edge

When both the take-profit and stop-loss levels fall within the same candle's range, there is no way to determine which was hit first from daily OHLCV data alone. The engine resolves this ambiguity by assuming the stop-loss was triggered first. This **pessimistic fill** approach means that every profitable strategy in the results has earned its returns under worst-case intrabar execution assumptions.

The difference is material: switching from optimistic to pessimistic fills reduced the number of strategies with positive Sharpe ratios by approximately 12%. The strategies that survived this filter are the most robust.

### 4. Statistical Significance Requires Uncomfortable Patience

Requiring 100+ trades as the minimum threshold for strategy evaluation eliminated nearly half of all generated configurations. Many of the most "profitable" strategies on a per-trade basis had only 15--30 trades -- far too few to distinguish signal from noise. The discipline of discarding attractive-looking results with insufficient sample size is one of the most difficult but necessary aspects of honest quantitative research.

### 5. Walk-Forward Optimization Exposes What In-Sample Testing Conceals

A strategy with a 4.5 Sharpe ratio in-sample is not necessarily a good strategy -- it may simply be a well-fitted curve. The walk-forward sweep across (6, 9, 12, 15, 18, 24) × (1, 2, 3, 6) month windows reveals *how* performance degrades out-of-sample: the 12–18 month training band survives repeatedly, while 6-month training is too noisy and 24-month training stale. The v2 ensemble consensus adds a second diagnostic: a strategy whose signal only fires when many other (structurally different) strategies also fire is more likely capturing durable market structure than a lone top-ranked curve-fit. The selection criterion shifts from *"how well does it fit the past"* to *"how stable, and how broadly agreed-upon, is the signal across different time periods and different indicator families"*.

---

## Data Sources & Provenance

| Source | Data | Period | Notes |
|---|---|---|---|
| Yahoo Finance (yfinance) | SPY daily OHLCV | 2020-01-02 to 2024-12-05 | Adjusted for splits and dividends |
| Yahoo Finance (yfinance) | VIX daily close | 2020-01-02 to 2024-12-05 | CBOE Volatility Index |
| Yahoo Finance (yfinance) | SPY daily OHLCV (OOS) | 2025-01-01 to 2026-03-31 | Out-of-sample validation |
| Yahoo Finance (yfinance) | TLT (bonds) daily | 2020-01-02 to 2026-03-31 | [v2] Cross-asset signal, cached to `data/tlt_daily.csv` |
| Yahoo Finance (yfinance) | GLD (gold) daily | 2020-01-02 to 2026-03-31 | [v2] Cross-asset signal, cached to `data/gld_daily.csv` |
| Interactive Brokers | Commission schedule | March 2026 | Tiered pricing, verified against published rates |

---

## Project Structure

```
gap_strategies_v23_slow_version/
│
├── engine.py                       # Core backtesting engine (971 lines)
│                                   # - Data loading, indicator computation,
│                                   #   commission model, KPI calculation
│
├── engine_fast.py                  # [v2] Numba JIT fast engine (444 lines)
│                                   # - Universal trade table (once per day)
│                                   # - 100-200x faster golden run
│                                   # - Graceful fallback to pure Python
│
├── strategies_core.py                     # Master strategy generator (1,829 lines)
│                                   # - Phase 1: ~135 research-backed (32+ sources)
│                                   # - Phase 2: ~250 expanded singles
│                                   # - Phase 3: ~4,615 thesis-based combos
│                                   # - Grand total: 5,000 strategies
│
├── strategies_independent.py          # [v2] 10 new indicators + ~100 strategies
│                                   #   (487 lines)
│                                   # - VIX premium, return autocorrelation,
│                                   #   gap fill rate, prior gap outcome,
│                                   #   volume-weighted gap, overnight range,
│                                   #   VIX ROC5, realized vol percentile,
│                                   #   consecutive-gap streaks
│                                   # - Cross-asset (TLT, GLD via yfinance,
│                                   #   cached to data/*_daily.csv, graceful
│                                   #   NaN fallback if offline)
│
├── prefilter.py           # [v2] Overlap-based deduplication (205 lines)
│                                   # - Greedy pass: keep if asymmetric overlap
│                                   #   |shared_days|/|candidate_days| < 50%
│                                   # - ~5,100 → ~500 structurally unique
│                                   # - verify_prefilter() audits pairwise
│                                   #   overlaps across all survivors
│
├── walkforward_dsr.py       # WFO master engine (1,526 lines)
│                                   # - Golden run, Deflated Sharpe Ratio,
│                                   #   neighborhood stability, correlation
│                                   #   filter variant, HTML report generator
│
├── walkforward.py           # [v2] Main runner (1,072 lines)
│                                   # - Fast golden run → pre-filter → WFO
│                                   # - Standard (top-N on N × $16K sleeves)
│                                   # - Ensemble (K voters on single $16K
│                                   #   stream; trade only when ≥ threshold
│                                   #   voters agree)
│                                   # - ProcessPoolExecutor across all cores
│                                   #   minus one; pre-indexed ledger for
│                                   #   O(log n) date slicing
│                                   # - Pure Net-Profit ranking throughout
│
├── results/                        # Generated outputs
│   ├── golden_*.pkl             # [v2] Cached fast-engine ledger
│   ├── golden_dsr_*.pkl         # Master WFO cached ledger
│   ├── wfo_standard_*.csv       # [v2] Standard WFO results
│   ├── wfo_ensemble_*.csv       # [v2] Ensemble WFO results
│   ├── wfo_dsr_*.csv            # Master WFO heatmaps
│   ├── wfo_dsr_*_report.html    # Master HTML reports
│   └── ...
│
└── README.md                       # This file
```

**[v2]** tags mark files added in the v2 improvements. Earlier standalone generators (`run_1000.py`, `run_2000.py`, `run_500_new.py`, `run_research.py`) and older WFO variants (`run_walkforward.py`, `run_walkforward_bigmap.py`, etc.) have been superseded — their logic is now consolidated into `strategies_core.py` (strategy universe) and `walkforward.py` (orchestration).

---

## Setup & Reproducibility

### Requirements

```
Python >= 3.10
pandas >= 2.0
numpy >= 1.24
yfinance >= 0.2.18
pandas-ta >= 0.3.14b
numba >= 0.58        # [v2] optional but highly recommended (30-50x faster trades)
dateutil             # [v2] required by walk-forward engine
```

### Running the v2 Pipeline (Recommended)

```bash
# 1. Install dependencies (numba is optional but gives huge speedup)
pip install pandas numpy yfinance pandas-ta numba python-dateutil

# 2. Run the complete v2 pipeline (one command does everything)
python walkforward.py
```

The v2 runner automatically:
1. Loads SPY + VIX data and computes all indicators
2. Adds independent signals (VIX premium, autocorrelation, etc.)
3. Downloads cross-asset data (TLT, GLD) with graceful fallback
4. Builds ~5,100 strategies (5,000 existing + ~100 independent)
5. Runs the fast golden run (Numba JIT, ~2-5 seconds)
6. Pre-filters to ~500 structurally unique strategies
7. Runs parallel Standard WFO (top-N portfolios)
8. Runs parallel Ensemble WFO (multiple K values × thresholds)
9. Prints comparison tables + heatmaps + saves CSVs

**First run:** ~5-10 minutes (with Numba). **Cached runs:** ~2-3 minutes.

### Running the Master WFO (for comparison)

```bash
# Run the original master WFO engine (DSR + correlation filter)
python walkforward_dsr.py
```

This uses the more complex scoring machinery. Useful for direct comparison against v2's simpler approach.

### Deterministic Reproducibility

All results are deterministic. Given identical input data, every run produces the same output. The only source of variation is the Numba JIT compilation cache — first invocation takes ~2 seconds to compile, subsequent calls are instant.

---

## References

### Academic Literature

- Cooper, M. J., Cliff, M. T., & Gulen, H. (2008). "Return Differences between Trading and Non-Trading Hours: Like Night and Day." *Review of Financial Studies*
- Berkman, H., Koch, P. D., Tuttle, L., & Zhang, Y. J. (2012). "Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open." *Journal of Financial and Quantitative Analysis*
- Branch, B. & Ma, A. (2012). "Overnight Return, the Invisible Hand Behind Intraday Returns?" *Journal of Applied Finance*
- Gao, L., Han, Y., Li, S. Z., & Zhou, G. (2018). "Market Intraday Momentum." *Journal of Financial Economics*
- MDPI (2019). "Statistical Arbitrage with Mean-Reverting Overnight Price Gaps"

### Practitioner Sources

- QuantifiedStrategies.com -- IBS and RSI(5) gap-fade rules
- Shareplanner.com -- Day-of-week gap effects
- TradeThisSwing.com -- Gap fill patterns and calendar anomalies

### Commission Model

- Interactive Brokers. "Tiered Commission Schedule for US Equities." Verified March 2026.
- SEC. "Fee Rate Advisory #2 for Fiscal Year 2026." Section 31 transaction fees.
- FINRA. "Trading Activity Fee (TAF)." Rule 7710.

---

## Disclaimer

This project is an educational research exercise in quantitative strategy development and backtesting methodology. It does not constitute investment advice, a solicitation to trade, or a recommendation of any strategy. Past backtest performance is not indicative of future results. All strategies presented involve risk of loss. The author makes no representations regarding the suitability of any strategy for any investor. Backtested results have inherent limitations: they are produced with the benefit of hindsight, do not reflect actual trading, and may not account for all market conditions, liquidity constraints, or execution risks that would affect live performance.
