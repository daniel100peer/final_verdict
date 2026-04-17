# Final Verdict — Robustness Analysis

A focused robustness layer built on top of the v23 SPY gap-fade engine. The whole purpose of this folder is to answer **one question**:

> *Is the edge real, or did one cell happen to print a big number?*

The base engine (`engine.py`, `engine_fast.py`, `walkforward.py`, etc.) is a verbatim copy of the `gap_strategies_v23 _slow_version` codebase — see [README.md](README.md) for full documentation of how strategies are generated, how trades are simulated, and how WFO works. This file documents the **new analysis layer** added in `analyze_robustness.py`.

---

## The Problem It Solves

The v2 pipeline produces two large heatmaps:

- **Standard WFO** — Train × Test × Top-N (72 cells). Each cell is one walk-forward configuration's cumulative OOS profit, Sharpe, profit factor, etc.
- **Ensemble WFO** — Train × Test × K × Threshold (782 cells). Each cell is a consensus-voting configuration's OOS performance.

Hundreds of cells. Some are profitable. Some are profitable *and surrounded by other profitable cells*. The first kind might be luck. The second kind is much harder to fake.

The naive way to read these heatmaps is "find the greenest cell and trade it." That's the path to overfitting — picking the one configuration that happened to align with the historical noise. The robust way is to look for **regions** of green that change smoothly as parameters shift, because real edges produce smooth response surfaces and lucky peaks produce isolated bright cells with red neighbors.

---

## What `analyze_robustness.py` Computes

For every cell in every heatmap, six metrics:

| # | Metric | What it measures |
|---|--------|------------------|
| 1 | **Cell quality** | Own profit, Sharpe, profit factor, max drawdown — the raw performance |
| 2 | **4-neighbor consensus** | % of immediate (up/down/left/right) neighbors with profit > 0 |
| 3 | **8-neighbor consensus** | Same, but with diagonal (king-move) neighbors — stricter |
| 4 | **Joint consensus** | % of neighbors with **both** profit > 0 AND Sharpe > 0 — strictest |
| 5 | **Local stability** | Std of profit across self+neighbors. Low = smooth plateau. High = jagged. |
| 6 | **Smoothness gradient** | \|cell − mean(neighbors)\|. Small = consistent. Large = isolated peak. |

These combine into one **composite robustness score** (0–1):

```
quality        = 0.5 × normalize(profit)  +  0.5 × normalize(Sharpe)
                 (set to 0 if either profit ≤ 0 or Sharpe ≤ 0)

stability_term = 0.5 + 0.5 × (1 − normalize(local_stability))
                 (rewards low local volatility)

robustness     = quality × joint_consensus × stability_term
```

A cell scoring 0.7+ on this composite is profitable in its own right *and* surrounded by other profitable cells *and* lives on a smooth gradient. Those are the cells worth investigating further.

---

## What's in the HTML Report

`reports/robustness_report.html` is a single self-contained file (no JS, no external assets). Open it in any browser. Sections:

### Part 1 — Standard WFO (Train × Test × Top-N)

For each portfolio size in {Top 3, Top 5, Top 10}, ten heatmaps:

1. **Profit (USD)** — diverging palette around $0
2. **OOS Sharpe** — diverging around 0
3. **Profit Factor** — diverging around 1.0 (breakeven)
4. **Max Drawdown %** — reverse-red (less negative is greener)
5. **WFE Sharpe %** — diverging around 50% (>50% = robust OOS)
6. **Sign Map** — visual pass/fail at a glance
7. **4-Neighbor Profit Consensus** — % of neighbors that are also profitable
8. **Joint Consensus (Profit & Sharpe)** — strictest neighbor agreement
9. **Local Stability** — std of profit across the local neighborhood
10. **Composite Robustness Score** — the headline map

The composite score map and the joint-consensus map are the two to look at first. A region where both are uniformly green is a region you can trust.

### Part 2 — Ensemble WFO (K × Threshold)

Three views of the K × Threshold space:

**(A) Aggregate K × T** — averaged across all 18 valid (Train, Test) combinations. This is the headline view: if a (K, T) cell is broadly profitable across many different time-window choices, the consensus mechanism — not the specific lookback — is doing the work. Eleven heatmaps including the headline composite robustness score.

**(B) Per-train-window K × T** — six K×T grids, one per training-window length. Confirms the K/T pattern doesn't hinge on a specific training horizon.

**(C) Per-test-window K × T** — four K×T grids, one per test-window length. Symmetric drill-down.

The aggregate K×T composite robustness map is the single most important picture in the whole report.

### Part 3 — Cross-Engine Confirmation

For each (Train, Test) cell:
- Standard WFO mean profit (averaged over Top-Ns)
- Ensemble WFO mean profit (averaged over all valid K × T)
- **Agreement Map**: +2 if both engines positive, −2 if both negative, 0 if they disagree

Cells where two structurally different selection methods *both* say "profitable" are the strongest evidence of real edge — not a method-specific artifact.

### Part 4 — Top 20 Cells by Composite Robustness

A flat ranked table, mixing Standard and Ensemble cells, sorted by the composite score. Each row shows config, location, raw metrics, neighbor consensus, and final robustness. This is the explicit "investigate further" list.

### Part 5 — Auto-Verdict

Auto-generated plain-language summary:
- Most reliable training windows (averaged across test windows and Top-Ns)
- Most reliable test windows (symmetric)
- Top 5 (K, T) combos by profitability rate across all (Train, Test) slices
- Top 5 cells overall by composite robustness
- Bottom-line: real signal / modest signal / weak signal — based on how many cells clear the robustness > 0.20 bar

---

## How to Read It Without Fooling Yourself

1. **Don't pick the single greenest cell.** Look at the composite robustness score map. Find the largest contiguous green region. The robust *region*, not its peak, is the result.
2. **Cross-check the agreement map.** A cell that is profitable in Standard top-N but not in Ensemble (or vice versa) is suspect — it might be a method-specific artifact.
3. **Check WFE Sharpe.** A cell with strong OOS profit but WFE < 50% means the in-sample Sharpe was much higher than OOS — characteristic of overfit selection, even if the cell still profits.
4. **Check consensus rate (Ensemble).** A K=30/T=25 cell that produces profit because the ensemble traded only 5 days in 5 years isn't the same as a K=30/T=8 cell that traded 100 days. Sample size matters.
5. **Read the joint consensus map.** A cell with high profit consensus but low joint consensus means neighbors are profitable but at low risk-adjusted quality — softer signal.
6. **Be suspicious of cells at heatmap edges.** Boundary cells have fewer neighbors, so their consensus statistics are based on less data.
7. **Replicate the recommendations.** When the auto-verdict points to (K=30, T=8), confirm by running the same configuration with a slightly different cost assumption (e.g., +$0.02 slippage). If the result evaporates, the edge was thin.

---

## Files in this Folder

```
final_verdict/
├── analyze_robustness.py        # NEW — the analysis engine (single script,
│                                #       no extra dependencies beyond pandas/numpy)
├── FINAL_VERDICT.md             # NEW — this file
├── README.md                    # The full v23 engine documentation
│
├── engine.py                    # ── identical to v23 ─────────────────
├── engine_fast.py               # 
├── strategies_independent.py       # 
├── prefilter.py        # 
├── strategies_core.py                  # 
├── walkforward_dsr.py    # 
├── walkforward.py        # ─────────────────────────────────────
│
├── results/                     # Latest WFO outputs (copied from v23 run)
│   ├── golden_20260415_111522.pkl
│   ├── wfo_standard_20260415_111711.csv
│   └── wfo_ensemble_20260415_111711.csv
│
└── reports/                     # Generated by analyze_robustness.py
    ├── robustness_report.html   # The headline report
    └── robustness_summary.csv   # Flat per-cell ranking
```

---

## Running It

If you want to regenerate the WFO data first:

```bash
python walkforward.py
```

Then run the analysis:

```bash
python analyze_robustness.py
```

That picks up the **most recent** `wfo_standard_*.csv` and `wfo_ensemble_*.csv` from `results/`, so you don't have to specify file paths. It writes:

- `reports/robustness_report.html` — open in any browser
- `reports/robustness_summary.csv` — top cells ranked by composite robustness

It also prints the top-10 ranking to the console, so you get the answer immediately even without opening the HTML.

No new dependencies — just `pandas` and `numpy`, both already required by the base engine.

---

## Methodology Caveats

- The robustness score is heuristic, not a formal statistical test. It penalizes lucky peaks and rewards smooth regions, but it does not provide a p-value.
- Boundary cells in any heatmap have fewer neighbors and therefore noisier consensus statistics. Treat scores at the edges of the K-axis or the corners of the Train×Test grid with extra caution.
- The aggregate Ensemble K×T view averages over 18 different (Train, Test) configurations. A (K, T) cell with a high mean profit but only 4 of 18 train/test combos profitable is *less* trustworthy than one with mean profit half as high but 18/18 profitable. The "profitability rate" heatmap shows this directly — always cross-reference.
- This analysis assumes the underlying golden ledger is correct. If you change the cost model, gap thresholds, or strategy pool, regenerate the WFO data first.

---

The whole point of this layer is to make the question *"how do I know this isn't overfitting?"* answerable from a picture instead of a feeling.
