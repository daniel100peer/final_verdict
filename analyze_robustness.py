"""
═══════════════════════════════════════════════════════════════════════════
  analyze_robustness.py — Final-Verdict Robustness Analysis
═══════════════════════════════════════════════════════════════════════════

  Purpose
  -------
  Distinguish lucky single cells from broad, structurally-robust regions
  in the WFO heatmaps. The headline question is:

      "Where is the edge real, vs. where did one cell happen to print
       a big number?"

  Core principle
  --------------
  Any cell can win once. A region of cells that all win — with smooth
  gradients across the parameter axes — is much harder to fake.

  For each cell in every heatmap we compute:
    1. Cell quality          — own profit, Sharpe, profit factor, max DD
    2. 4-neighbor consensus  — % of immediate neighbors with profit > 0
                               AND Sharpe > 0
    3. 8-neighbor consensus  — stricter (king-move neighborhood)
    4. Local stability       — std of profit across self+neighbors
                               (low = smooth gradient, high = noise)
    5. Smoothness gradient   — |cell - mean(neighbors)|
                               (small = consistent, large = isolated peak)
    6. Composite robustness  — quality × consensus × stability_factor
                               (single 0–1 score)

  Heatmap deliverables (all rendered as HTML with CSS color gradients,
  no matplotlib dependency):

    Standard WFO (Train × Test × Top-N):
      - Per Top-N: profit, Sharpe, profit factor, max DD,
        sign map, neighbor consensus, robustness score

    Ensemble WFO (K × Threshold):
      - Aggregate K×T heatmap (averaged across all valid Train×Test)
      - Profitability rate K×T (% of Train×Test slices > 0)
      - Mean Sharpe K×T
      - Robustness score K×T
      - Per train-window K×T sweep (drill-down)

    Cross-engine confirmation:
      For each (Train, Test) cell, do Standard top-N and Ensemble both
      flag it as profitable? Agreement = highest confidence.

    Ranked "investigate further" list:
      Top cells by robustness score with rationale.

  Run:  python analyze_robustness.py
  Reads: results/wfo_standard_*.csv, results/wfo_ensemble_*.csv
  Writes: reports/robustness_report.html, reports/robustness_summary.csv
═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import glob
import re
import html
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

SCRIPT_DIR = Path(os.path.abspath(__file__)).parent
RESULTS_DIR = SCRIPT_DIR / "results"
REPORTS_DIR = SCRIPT_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# Configuration — must match walkforward.py
# ─────────────────────────────────────────────────────────────────────

TRAIN_WINDOWS       = [6, 9, 12, 15, 18, 24]
TEST_WINDOWS        = [1, 2, 3, 6]
TOP_NS              = [3, 5, 10]
ENSEMBLE_KS         = [10, 20, 30, 50, 75]
ENSEMBLE_THRESHOLDS = [3, 5, 8, 10, 15, 20, 25, 30]


# ═════════════════════════════════════════════════════════════════════
# 1. Data loading
# ═════════════════════════════════════════════════════════════════════

def latest_csv(pattern):
    files = sorted(glob.glob(str(RESULTS_DIR / pattern)))
    return Path(files[-1]) if files else None


def load_results():
    # Prefer common-overlap CSVs (Option 2 fair mode) when present;
    # fall back to legacy (per-cell OOS-start) CSVs otherwise.
    std_path = (latest_csv("wfo_standard_common_*.csv")
                or latest_csv("wfo_standard_*.csv"))
    ens_path = (latest_csv("wfo_ensemble_common_*.csv")
                or latest_csv("wfo_ensemble_*.csv"))
    if std_path is None or ens_path is None:
        print("ERROR: WFO result CSVs not found in results/. "
              "Run walkforward.py first to generate them.")
        sys.exit(1)
    print(f"Standard CSV: {std_path.name}")
    print(f"Ensemble CSV: {ens_path.name}")
    std = pd.read_csv(std_path)
    ens = pd.read_csv(ens_path)

    # Decode ensemble top_n encoding "K{K}_T{thr}" → K and threshold cols
    pat = re.compile(r"K(\d+)_T(\d+)")
    def parse(s):
        m = pat.match(str(s))
        if not m:
            return (np.nan, np.nan)
        return int(m.group(1)), int(m.group(2))
    ens[['K', 'threshold']] = ens['top_n'].apply(lambda s: pd.Series(parse(s)))

    return std, ens, std_path.name, ens_path.name


# ═════════════════════════════════════════════════════════════════════
# 2. Pivot construction
# ═════════════════════════════════════════════════════════════════════

def build_grid(df, index_vals, col_vals, index_col, col_col, value_col,
               agg='mean', mask_invalid=None):
    """
    Build a 2D numpy array with rows = index_vals, cols = col_vals.
    Missing combos filled with NaN. mask_invalid is a callable
    (i_val, c_val) -> bool returning True for cells that should stay NaN
    (e.g., threshold > K).
    """
    g = df.groupby([index_col, col_col])[value_col].agg(agg)
    out = np.full((len(index_vals), len(col_vals)), np.nan, dtype=float)
    for i, iv in enumerate(index_vals):
        for j, cv in enumerate(col_vals):
            if mask_invalid is not None and mask_invalid(iv, cv):
                continue
            try:
                v = g.loc[(iv, cv)]
                if isinstance(v, pd.Series):
                    v = v.iloc[0]
                out[i, j] = float(v)
            except (KeyError, ValueError):
                pass
    return out


# ═════════════════════════════════════════════════════════════════════
# 3. Neighborhood metrics
# ═════════════════════════════════════════════════════════════════════

def _neighbors(matrix, i, j, mode='4'):
    """Return list of valid (non-NaN) neighbor values around (i, j)."""
    rows, cols = matrix.shape
    if mode == '4':
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:  # '8' = king moves
        offsets = [(-1, -1), (-1, 0), (-1, 1),
                   (0, -1),           (0, 1),
                   (1, -1),  (1, 0),  (1, 1)]
    out = []
    for di, dj in offsets:
        ni, nj = i + di, j + dj
        if 0 <= ni < rows and 0 <= nj < cols:
            v = matrix[ni, nj]
            if not np.isnan(v):
                out.append(v)
    return out


def neighbor_consensus(matrix, threshold=0.0, mode='4'):
    """% of valid neighbors with value > threshold."""
    rows, cols = matrix.shape
    out = np.full_like(matrix, np.nan, dtype=float)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(matrix[i, j]):
                continue
            neigh = _neighbors(matrix, i, j, mode=mode)
            if not neigh:
                out[i, j] = np.nan
            else:
                out[i, j] = sum(1 for v in neigh if v > threshold) / len(neigh)
    return out


def joint_consensus(profit_mat, sharpe_mat, mode='4'):
    """
    % of valid neighbors that satisfy BOTH profit > 0 AND sharpe > 0.
    The strictest "both metrics agree" measure.
    """
    rows, cols = profit_mat.shape
    out = np.full_like(profit_mat, np.nan, dtype=float)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(profit_mat[i, j]) or np.isnan(sharpe_mat[i, j]):
                continue
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)] if mode == '4' else \
                      [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                       (1, -1), (1, 0), (1, 1)]
            valid = 0
            agree = 0
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    p = profit_mat[ni, nj]
                    s = sharpe_mat[ni, nj]
                    if not np.isnan(p) and not np.isnan(s):
                        valid += 1
                        if p > 0 and s > 0:
                            agree += 1
            out[i, j] = (agree / valid) if valid > 0 else np.nan
    return out


def local_stability(matrix, mode='4'):
    """Std over self + valid neighbors. Low = stable plateau, high = noise."""
    rows, cols = matrix.shape
    out = np.full_like(matrix, np.nan, dtype=float)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(matrix[i, j]):
                continue
            block = _neighbors(matrix, i, j, mode=mode) + [matrix[i, j]]
            if len(block) >= 2:
                out[i, j] = float(np.std(block, ddof=0))
            else:
                out[i, j] = 0.0
    return out


def smoothness_gradient(matrix, mode='4'):
    """|cell - mean(neighbors)|. Small = consistent with neighborhood."""
    rows, cols = matrix.shape
    out = np.full_like(matrix, np.nan, dtype=float)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(matrix[i, j]):
                continue
            neigh = _neighbors(matrix, i, j, mode=mode)
            if not neigh:
                out[i, j] = np.nan
            else:
                out[i, j] = abs(matrix[i, j] - float(np.mean(neigh)))
    return out


def robustness_score(profit_mat, sharpe_mat, neigh_consensus_mat,
                     stability_mat, profit_scale=5000.0, sharpe_scale=1.5):
    """
    Composite 0–1 score:
      - Cell must be profitable AND have positive Sharpe to score
      - Reward profit and Sharpe quality
      - Multiply by neighborhood consensus
      - Bonus for low local volatility (smooth plateau)

    profit_scale and sharpe_scale are the values at which "quality" saturates.
    """
    def norm_pos(mat, scale):
        return np.clip(mat / scale, 0.0, 1.0)
    def norm_inv(mat, scale):
        return 1.0 - np.clip(mat / scale, 0.0, 1.0)

    prof_q = norm_pos(profit_mat, profit_scale)
    sharpe_q = norm_pos(sharpe_mat, sharpe_scale)

    own_quality = np.where(
        (profit_mat > 0) & (sharpe_mat > 0),
        0.5 * prof_q + 0.5 * sharpe_q,
        0.0,
    )

    stab_norm = norm_inv(stability_mat, profit_scale)
    score = own_quality * neigh_consensus_mat * (0.5 + 0.5 * stab_norm)

    # Replace NaN consensus (boundary cells with no valid neighbors) with 0
    score = np.where(np.isnan(score), 0.0, score)
    # Restore NaN where the original cell was NaN
    score = np.where(np.isnan(profit_mat), np.nan, score)
    return score


# ═════════════════════════════════════════════════════════════════════
# 4. HTML rendering — color-coded heatmap tables
# ═════════════════════════════════════════════════════════════════════

def _value_to_color(val, vmin, vmax, palette='diverging', center=0.0):
    """Map value to RGB. palette ∈ {diverging, sequential_green, sequential_red_inv}."""
    if pd.isna(val):
        return '#dddddd'
    if palette == 'diverging':
        # Symmetric around `center`; vmax = max(|vmin|, |vmax|)
        scale = max(abs(vmin - center), abs(vmax - center))
        if scale == 0:
            return 'rgb(255,255,255)'
        norm = (val - center) / scale
        norm = max(-1.0, min(1.0, norm))
        if norm < 0:
            t = -norm  # 0..1, redder
            r = 255
            g = int(255 - 180 * t)
            b = int(255 - 180 * t)
        else:
            t = norm  # 0..1, greener
            r = int(255 - 180 * t)
            g = 255
            b = int(255 - 180 * t)
        return f'rgb({r},{g},{b})'
    elif palette == 'sequential_green':
        if vmax == vmin:
            return 'rgb(255,255,255)'
        norm = (val - vmin) / (vmax - vmin)
        norm = max(0.0, min(1.0, norm))
        r = int(255 - 200 * norm)
        g = 255
        b = int(255 - 200 * norm)
        return f'rgb({r},{g},{b})'
    elif palette == 'sequential_red_inv':
        # Smaller value = better (e.g., MaxDD where -2% > -10%)
        if vmax == vmin:
            return 'rgb(255,255,255)'
        norm = (val - vmin) / (vmax - vmin)
        norm = max(0.0, min(1.0, norm))
        # norm=0 (worst, most negative) → red; norm=1 (best, closest to 0) → green
        if norm < 0.5:
            t = norm * 2
            r = 255
            g = int(80 + 175 * t)
            b = int(80 + 175 * t)
        else:
            t = (norm - 0.5) * 2
            r = int(255 - 175 * t)
            g = 255
            b = int(255 - 175 * t)
        return f'rgb({r},{g},{b})'
    return '#ffffff'


def _format_value(val, fmt):
    if pd.isna(val):
        return '—'
    return fmt.format(val)


def render_heatmap_html(matrix, row_labels, col_labels, row_axis, col_axis,
                        title, fmt="${:,.0f}", palette='diverging', center=0.0,
                        caption=""):
    """Render a single 2D matrix as an HTML table with CSS-styled cells."""
    finite = matrix[~np.isnan(matrix)]
    if len(finite) == 0:
        return f"<h4>{html.escape(title)}</h4><p>(no data)</p>"
    vmin, vmax = float(finite.min()), float(finite.max())

    # Build header
    head = f"<th class='axislabel'>{html.escape(row_axis)} \\ {html.escape(col_axis)}</th>"
    for cv in col_labels:
        head += f"<th>{html.escape(str(cv))}</th>"

    # Build rows
    body = ""
    for i, rv in enumerate(row_labels):
        body += f"<tr><th class='axislabel'>{html.escape(str(rv))}</th>"
        for j, cv in enumerate(col_labels):
            v = matrix[i, j]
            color = _value_to_color(v, vmin, vmax, palette=palette, center=center)
            txt = _format_value(v, fmt)
            body += (f"<td style='background:{color};'>"
                     f"{html.escape(txt)}</td>")
        body += "</tr>"

    legend = (f"<div class='legend'>min: <b>{_format_value(vmin, fmt)}</b> "
              f"&nbsp;|&nbsp; max: <b>{_format_value(vmax, fmt)}</b> "
              f"&nbsp;|&nbsp; palette: {palette}</div>")
    cap = f"<div class='caption'>{html.escape(caption)}</div>" if caption else ""

    return (f"<div class='heatmap-block'>"
            f"<h4>{html.escape(title)}</h4>"
            f"{cap}"
            f"<table class='heatmap'><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table>"
            f"{legend}"
            f"</div>")


# ═════════════════════════════════════════════════════════════════════
# 5. Standard WFO analysis
# ═════════════════════════════════════════════════════════════════════

def analyze_standard(std):
    """Per Top-N: build profit / Sharpe / PF / MaxDD / consensus / robustness grids."""
    sections = []
    summary_rows = []

    for tn in TOP_NS:
        sub = std[std['top_n'] == tn].copy()

        profit = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                            'train_months', 'test_months', 'profit')
        sharpe = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                            'train_months', 'test_months', 'oos_sharpe')
        pf = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                        'train_months', 'test_months', 'profit_factor')
        dd = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                        'train_months', 'test_months', 'oos_max_dd_pct')
        wfe = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                         'train_months', 'test_months', 'wfe_sharpe')
        trades = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                            'train_months', 'test_months', 'n_trades')

        cons4 = neighbor_consensus(profit, threshold=0.0, mode='4')
        cons8 = neighbor_consensus(profit, threshold=0.0, mode='8')
        joint = joint_consensus(profit, sharpe, mode='4')
        stab = local_stability(profit, mode='4')
        smooth = smoothness_gradient(profit, mode='4')
        robust = robustness_score(profit, sharpe, joint, stab)

        # Build sign map (+1 / 0 / -1) for visual sign agreement
        sign = np.where(np.isnan(profit), np.nan,
                        np.where(profit > 0, 1.0,
                                 np.where(profit < 0, -1.0, 0.0)))

        # Per-cell summary entries for ranking
        for i, tw in enumerate(TRAIN_WINDOWS):
            for j, te in enumerate(TEST_WINDOWS):
                if np.isnan(profit[i, j]):
                    continue
                # Look up OOS dates + span from the raw row
                raw = sub[(sub['train_months'] == tw) &
                          (sub['test_months'] == te)]
                if not raw.empty:
                    rr = raw.iloc[0]
                    oos_start = str(rr.get('oos_start', ''))
                    oos_end = str(rr.get('oos_end', ''))
                    oos_yrs = (float(rr['total_oos_years'])
                               if pd.notna(rr.get('total_oos_years'))
                               else np.nan)
                else:
                    oos_start = oos_end = ''
                    oos_yrs = np.nan
                ppy = (profit[i, j] / oos_yrs
                       if pd.notna(oos_yrs) and oos_yrs > 0 else np.nan)
                summary_rows.append({
                    'engine': 'standard',
                    'config': f'Top {tn}',
                    'train_months': tw,
                    'test_months': te,
                    'K_or_topN': tn,
                    'threshold': '',
                    'oos_start': oos_start,
                    'oos_end': oos_end,
                    'oos_years': oos_yrs,
                    'profit': profit[i, j],
                    'profit_per_year': ppy,
                    'sharpe': sharpe[i, j],
                    'profit_factor': pf[i, j],
                    'max_dd_pct': dd[i, j],
                    'wfe_sharpe': wfe[i, j],
                    'n_trades': trades[i, j],
                    'neighbor_consensus_4': cons4[i, j],
                    'neighbor_consensus_8': cons8[i, j],
                    'joint_consensus_4': joint[i, j],
                    'local_stability': stab[i, j],
                    'smoothness_gradient': smooth[i, j],
                    'robustness_score': robust[i, j],
                })

        # HTML chunk
        h = []
        h.append(f"<h3>Top {tn} Portfolio "
                 f"(${tn*16000:,} capital, {tn} parallel sleeves)</h3>")
        h.append("<div class='heatmap-grid'>")
        h.append(render_heatmap_html(
            profit, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Profit (USD) — Top {tn}",
            fmt="${:,.0f}", palette='diverging', center=0.0,
            caption="Cumulative OOS dollar profit. Diverging palette around $0."))
        h.append(render_heatmap_html(
            sharpe, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"OOS Sharpe — Top {tn}",
            fmt="{:.2f}", palette='diverging', center=0.0,
            caption="Annualized Sharpe of the OOS equity curve."))
        h.append(render_heatmap_html(
            pf, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Profit Factor — Top {tn}",
            fmt="{:.2f}", palette='diverging', center=1.0,
            caption="Σwins / |Σlosses|. 1.0 = breakeven (palette center)."))
        h.append(render_heatmap_html(
            dd, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Max Drawdown % — Top {tn}",
            fmt="{:.1f}%", palette='sequential_red_inv',
            caption="Less negative = better. Reverse-red palette."))
        h.append(render_heatmap_html(
            wfe, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"WFE Sharpe % — Top {tn}",
            fmt="{:.0f}%", palette='diverging', center=50.0,
            caption="Walk-forward efficiency: OOS Sharpe / Train Sharpe × 100. "
                    ">50% = robust, <50% = degraded out-of-sample."))
        h.append(render_heatmap_html(
            trades, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Number of OOS Trades — Top {tn}",
            fmt="{:.0f}", palette='sequential_green',
            caption="Total trades executed across all walk-forward steps for "
                    "this cell. Larger = higher statistical confidence in the "
                    "metrics. Fewer than ~50 trades → treat results as thin."))
        h.append(render_heatmap_html(
            sign, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Sign Map — Top {tn}",
            fmt="{:+.0f}", palette='diverging', center=0.0,
            caption="+1 = profit positive, -1 = negative, 0 = breakeven. "
                    "Visual scan for contiguous green regions."))
        h.append(render_heatmap_html(
            cons4, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"4-Neighbor Profit Consensus — Top {tn}",
            fmt="{:.0%}", palette='sequential_green',
            caption="Fraction of immediate (up/down/left/right) neighbors "
                    "with profit > 0. 100% = surrounded by green."))
        h.append(render_heatmap_html(
            joint, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Joint (Profit & Sharpe) Consensus — Top {tn}",
            fmt="{:.0%}", palette='sequential_green',
            caption="Stricter: % of neighbors with both profit > 0 AND Sharpe > 0."))
        h.append(render_heatmap_html(
            stab, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"Local Stability (std of profit, self+neighbors) — Top {tn}",
            fmt="${:,.0f}", palette='sequential_red_inv',
            caption="Lower = smoother plateau (good). Higher = jagged neighborhood."))
        h.append(render_heatmap_html(
            robust, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"COMPOSITE ROBUSTNESS SCORE — Top {tn}",
            fmt="{:.2f}", palette='sequential_green',
            caption="0–1 composite: own quality × neighbor consensus × stability. "
                    "This is the headline 'investigate this region' map."))
        h.append("</div>")
        sections.append(''.join(h))

    return sections, summary_rows


# ═════════════════════════════════════════════════════════════════════
# 6. Ensemble WFO analysis
# ═════════════════════════════════════════════════════════════════════

def _ensemble_invalid(K, T):
    """Mask cells where threshold > K (invalid by construction)."""
    return T > K


def analyze_ensemble(ens):
    """
    Two views of the ensemble heatmap:
      A. Aggregate K×T across all (Train, Test) — headline robustness view
      B. Per train-window K×T sweep — drill-down to confirm broad pattern
    """
    sections = []
    summary_rows = []

    # ── A. Aggregate K × T ────────────────────────────────────────
    # For each (K, T), aggregate across all valid (train, test) cells:
    #   - mean profit
    #   - profitability rate (% of train×test where profit > 0)
    #   - mean Sharpe, mean PF, mean MaxDD
    sections.append("<h3>A. Aggregate K × Threshold (averaged across all valid Train × Test)</h3>")
    sections.append("<p>Each cell aggregates ~18 valid (Train, Test) combos. "
                    "If a (K, T) cell shows broad profitability across many "
                    "different time-window choices, that's structural.</p>")

    mean_profit = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                             'K', 'threshold', 'profit',
                             agg='mean', mask_invalid=_ensemble_invalid)

    # Profitability rate — fraction of (train, test) cells with profit > 0
    pos_count = ens[ens['profit'] > 0].groupby(['K', 'threshold']).size()
    tot_count = ens.groupby(['K', 'threshold']).size()
    rate_series = (pos_count / tot_count).fillna(0.0)
    prof_rate = np.full((len(ENSEMBLE_KS), len(ENSEMBLE_THRESHOLDS)), np.nan)
    for i, K in enumerate(ENSEMBLE_KS):
        for j, T in enumerate(ENSEMBLE_THRESHOLDS):
            if _ensemble_invalid(K, T):
                continue
            try:
                prof_rate[i, j] = float(rate_series.loc[(K, T)])
            except KeyError:
                prof_rate[i, j] = np.nan

    mean_sharpe = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                             'K', 'threshold', 'oos_sharpe',
                             agg='mean', mask_invalid=_ensemble_invalid)
    mean_pf = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                         'K', 'threshold', 'profit_factor',
                         agg='mean', mask_invalid=_ensemble_invalid)
    mean_dd = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                         'K', 'threshold', 'oos_max_dd_pct',
                         agg='mean', mask_invalid=_ensemble_invalid)
    cons_rate = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                           'K', 'threshold', 'consensus_rate',
                           agg='mean', mask_invalid=_ensemble_invalid)
    mean_wfe = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                          'K', 'threshold', 'wfe_sharpe',
                          agg='mean', mask_invalid=_ensemble_invalid)
    mean_trades = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                             'K', 'threshold', 'n_trades',
                             agg='mean', mask_invalid=_ensemble_invalid)
    total_trades = build_grid(ens, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                              'K', 'threshold', 'n_trades',
                              agg='sum', mask_invalid=_ensemble_invalid)

    # Robustness on aggregate K×T grid
    cons4 = neighbor_consensus(mean_profit, threshold=0.0, mode='4')
    cons8 = neighbor_consensus(mean_profit, threshold=0.0, mode='8')
    joint = joint_consensus(mean_profit, mean_sharpe, mode='4')
    stab = local_stability(mean_profit, mode='4')
    robust = robustness_score(mean_profit, mean_sharpe, joint, stab,
                              profit_scale=2000.0, sharpe_scale=1.0)

    sections.append("<div class='heatmap-grid'>")
    sections.append(render_heatmap_html(
        mean_profit, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Profit (USD) — averaged across all Train × Test",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Single $16K stream, consensus voting. NaN where threshold > K."))
    sections.append(render_heatmap_html(
        prof_rate, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Profitability Rate (% of Train × Test combos > $0)",
        fmt="{:.0%}", palette='sequential_green',
        caption="The 'broad robustness' check: how often does this (K, T) "
                "produce profit across different time-window choices?"))
    sections.append(render_heatmap_html(
        mean_sharpe, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Sharpe — averaged across all Train × Test",
        fmt="{:.2f}", palette='diverging', center=0.0,
        caption=""))
    sections.append(render_heatmap_html(
        mean_pf, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Profit Factor",
        fmt="{:.2f}", palette='diverging', center=1.0,
        caption="Centered at 1.0 (breakeven)."))
    sections.append(render_heatmap_html(
        mean_dd, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Max Drawdown %",
        fmt="{:.1f}%", palette='sequential_red_inv',
        caption="Less negative = better."))
    sections.append(render_heatmap_html(
        mean_wfe, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean WFE Sharpe %",
        fmt="{:.0f}%", palette='diverging', center=50.0,
        caption=">50% = OOS Sharpe degraded by less than half."))
    sections.append(render_heatmap_html(
        cons_rate, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Consensus Rate",
        fmt="{:.0%}", palette='sequential_green',
        caption="Fraction of test-window days where ≥ threshold voters agreed. "
                "Tells you how often the ensemble actually trades."))
    sections.append(render_heatmap_html(
        mean_trades, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Mean Number of OOS Trades per (Train, Test) slice",
        fmt="{:.0f}", palette='sequential_green',
        caption="Averaged across the 18 valid (Train, Test) cells. Low trade "
                "counts (<50) mean the ensemble rarely fired — treat strong "
                "Sharpe/PF numbers in those cells with caution (small sample)."))
    sections.append(render_heatmap_html(
        total_trades, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Total OOS Trades (summed across all Train × Test)",
        fmt="{:.0f}", palette='sequential_green',
        caption="Aggregate sample size behind the mean metrics shown above. "
                "Hundreds = comfortable sample; dozens = stress-test."))
    sections.append(render_heatmap_html(
        cons4, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "4-Neighbor Profit Consensus (on aggregate K×T)",
        fmt="{:.0%}", palette='sequential_green',
        caption="Of the 4 immediate K/T neighbors, what % are also profitable on average?"))
    sections.append(render_heatmap_html(
        joint, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Joint (Profit & Sharpe) Consensus on aggregate K×T",
        fmt="{:.0%}", palette='sequential_green',
        caption="Stricter: neighbors with both mean profit > 0 AND mean Sharpe > 0."))
    sections.append(render_heatmap_html(
        stab, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "Local Stability (std of mean profit across K/T neighbors)",
        fmt="${:,.0f}", palette='sequential_red_inv',
        caption="Lower = smooth plateau. Higher = noisy K/T region."))
    sections.append(render_heatmap_html(
        robust, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
        'K (voters)', 'Threshold',
        "COMPOSITE ROBUSTNESS SCORE (aggregate K × T)",
        fmt="{:.2f}", palette='sequential_green',
        caption="Headline ensemble robustness: own quality × neighbor consensus × "
                "stability, scored on the aggregate K×T grid."))
    sections.append("</div>")

    # Build summary rows from aggregate cells
    for i, K in enumerate(ENSEMBLE_KS):
        for j, T in enumerate(ENSEMBLE_THRESHOLDS):
            if np.isnan(mean_profit[i, j]):
                continue
            # Find the PEAK-profit (Train, Test) slice for this (K, T).
            # All the per-row displayed metrics come from THIS slice so
            # that Part 5's row numbers match Part 6's drill-down
            # heatmap cell exactly. The ranking is still driven by the
            # aggregate-neighborhood robustness_score column below.
            sub_kt = ens[(ens['K'] == K) & (ens['threshold'] == T)]
            if not sub_kt.empty:
                best_idx = sub_kt['profit'].idxmax()
                br = sub_kt.loc[best_idx]
                peak_tw = int(br['train_months'])
                peak_te = int(br['test_months'])
                peak_profit = float(br['profit'])
                peak_sharpe = float(br['oos_sharpe'])
                peak_pf = float(br['profit_factor'])
                peak_dd = float(br['oos_max_dd_pct'])
                peak_trades = float(br['n_trades'])
                peak_wfe = (float(br['wfe_sharpe'])
                            if 'wfe_sharpe' in br and pd.notna(br['wfe_sharpe'])
                            else np.nan)
                peak_oos_start = str(br.get('oos_start', ''))
                peak_oos_end = str(br.get('oos_end', ''))
                peak_oos_years = (float(br['total_oos_years'])
                                  if pd.notna(br.get('total_oos_years'))
                                  else np.nan)
                peak_ppy = (peak_profit / peak_oos_years
                            if pd.notna(peak_oos_years) and peak_oos_years > 0
                            else np.nan)
            else:
                peak_tw = peak_te = ''
                peak_profit = peak_sharpe = peak_pf = peak_dd = np.nan
                peak_trades = peak_wfe = np.nan
                peak_oos_start = peak_oos_end = ''
                peak_oos_years = peak_ppy = np.nan
            summary_rows.append({
                'engine': 'ensemble_aggregate',
                'config': f'K={K} T={T}',
                'train_months': peak_tw,
                'test_months': peak_te,
                'K_or_topN': K,
                'threshold': T,
                # Peak-slice metrics — match Part 6's drill-down cell.
                'oos_start': peak_oos_start,
                'oos_end': peak_oos_end,
                'oos_years': peak_oos_years,
                'profit': peak_profit,
                'profit_per_year': peak_ppy,
                'sharpe': peak_sharpe,
                'profit_factor': peak_pf,
                'max_dd_pct': peak_dd,
                'wfe_sharpe': peak_wfe,
                'n_trades': peak_trades,
                # Aggregate-level measures earn the ranking.
                'mean_profit_across_slices': mean_profit[i, j],
                'total_trades_across_slices': total_trades[i, j],
                'neighbor_consensus_4': cons4[i, j],
                'neighbor_consensus_8': cons8[i, j],
                'joint_consensus_4': joint[i, j],
                'local_stability': stab[i, j],
                'smoothness_gradient': '',
                'robustness_score': robust[i, j],
                'profitability_rate': prof_rate[i, j],
            })

    # ── B. Per train-window K × T sweep ─────────────────────────────
    sections.append("<h3>B. Per-Train-Window K × Threshold Sweep "
                    "(averaged across Test windows)</h3>")
    sections.append("<p>If a (K, T) cell is profitable across multiple training "
                    "windows, that's evidence the consensus mechanism — not the "
                    "specific lookback — drives the result.</p>")

    sections.append("<div class='heatmap-grid'>")
    for tw in TRAIN_WINDOWS:
        sub = ens[ens['train_months'] == tw]
        if sub.empty:
            continue
        m = build_grid(sub, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                       'K', 'threshold', 'profit',
                       agg='mean', mask_invalid=_ensemble_invalid)
        sections.append(render_heatmap_html(
            m, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
            'K', 'Threshold',
            f"Mean Profit — Train = {tw} months (avg over Test ∈ {TEST_WINDOWS})",
            fmt="${:,.0f}", palette='diverging', center=0.0,
            caption=""))
    sections.append("</div>")

    # ── C. Per test-window K × T sweep ───────────────────────────────
    sections.append("<h3>C. Per-Test-Window K × Threshold Sweep "
                    "(averaged across Train windows)</h3>")
    sections.append("<p>Symmetric drill-down by test-window length. Confirms "
                    "the K/T pattern doesn't depend on a specific test horizon.</p>")
    sections.append("<div class='heatmap-grid'>")
    for te in TEST_WINDOWS:
        sub = ens[ens['test_months'] == te]
        if sub.empty:
            continue
        m = build_grid(sub, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
                       'K', 'threshold', 'profit',
                       agg='mean', mask_invalid=_ensemble_invalid)
        sections.append(render_heatmap_html(
            m, ENSEMBLE_KS, ENSEMBLE_THRESHOLDS,
            'K', 'Threshold',
            f"Mean Profit — Test = {te} months (avg over Train ∈ {TRAIN_WINDOWS})",
            fmt="${:,.0f}", palette='diverging', center=0.0,
            caption=""))
    sections.append("</div>")

    return sections, summary_rows


# ═════════════════════════════════════════════════════════════════════
# 7. Cross-engine confirmation
# ═════════════════════════════════════════════════════════════════════

def cross_engine_agreement(std, ens):
    """
    For each (Train, Test) cell:
      - Standard: average profit across Top-Ns
      - Ensemble: average profit across all (K, T) at this train/test
      - Agreement: both > 0 (high confidence) / both < 0 (consistent dud) /
        disagree (suspect)
    """
    std_avg = build_grid(std, TRAIN_WINDOWS, TEST_WINDOWS,
                         'train_months', 'test_months', 'profit', agg='mean')
    ens_avg = build_grid(ens, TRAIN_WINDOWS, TEST_WINDOWS,
                         'train_months', 'test_months', 'profit', agg='mean')

    # Agreement code: +2 both positive, -2 both negative, 0 disagree
    agree = np.full_like(std_avg, np.nan)
    rows, cols = std_avg.shape
    for i in range(rows):
        for j in range(cols):
            s, e = std_avg[i, j], ens_avg[i, j]
            if np.isnan(s) or np.isnan(e):
                continue
            if s > 0 and e > 0:
                agree[i, j] = 2.0
            elif s < 0 and e < 0:
                agree[i, j] = -2.0
            else:
                agree[i, j] = 0.0

    sections = []
    sections.append("<h3>Cross-Engine Confirmation</h3>")
    sections.append("<p>If a (Train, Test) cell is profitable on the Standard top-N "
                    "engine AND on the Ensemble engine, that's two structurally "
                    "different selection methods agreeing — strong evidence of "
                    "real edge, not a method-specific artifact.</p>")
    sections.append("<div class='heatmap-grid'>")
    sections.append(render_heatmap_html(
        std_avg, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "Standard WFO: Mean Profit across Top-Ns",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Average over Top 3 / Top 5 / Top 10 sleeves."))
    sections.append(render_heatmap_html(
        ens_avg, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "Ensemble WFO: Mean Profit across all (K, T) combos",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Average over all valid voter-pool / threshold combinations."))
    sections.append(render_heatmap_html(
        agree, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "AGREEMENT MAP",
        fmt="{:+.0f}", palette='diverging', center=0.0,
        caption="+2 = both engines positive (highest confidence); "
                "-2 = both negative (consistent dud); "
                "0 = engines disagree (suspect single-method artifact)."))
    sections.append("</div>")

    # Compact agreement summary
    n_total = int(np.sum(~np.isnan(agree)))
    n_both_pos = int(np.sum(agree == 2.0))
    n_both_neg = int(np.sum(agree == -2.0))
    n_disagree = int(np.sum(agree == 0.0))
    sections.append(
        f"<p><b>Agreement summary:</b> "
        f"{n_both_pos}/{n_total} cells where both engines are profitable, "
        f"{n_both_neg}/{n_total} where both are unprofitable, "
        f"{n_disagree}/{n_total} disagreements.</p>")

    return sections


# ═════════════════════════════════════════════════════════════════════
# 7b. Ensemble Cross-Confirmation (different ensemble configs agreeing)
# ═════════════════════════════════════════════════════════════════════

def ensemble_cross_confirmation(ens):
    """
    Unlike Part 3 which crosses two different engines (Standard vs Ensemble),
    this section asks whether different ENSEMBLE CONFIGURATIONS agree with
    each other at each (Train, Test) slice.

    A real edge should survive:
      - small voter pools AND large voter pools
      - loose consensus thresholds AND strict consensus thresholds
      - most (not just a few) of the K×Threshold combinations tested

    Four heatmaps:
      A. Full-spectrum profitability rate per (Train, Test)
      B. Small-K vs Large-K agreement
      C. Loose vs Strict consensus agreement
      D. Joint confirmation score (0–3 checks passed)
    """
    sections = []
    sections.append("<h3>Ensemble Cross-Confirmation</h3>")
    sections.append(
        "<p>The ensemble is already a voting mechanism — many strategies "
        "agreeing. But the ensemble also has its own hyperparameters (K, "
        "Threshold) that we sweep. This section asks whether different "
        "ensemble configurations agree with each other about which "
        "(Train, Test) cells are profitable. If a time slice is profitable "
        "under both small and large voter pools, and under both loose and "
        "strict consensus requirements, that's cross-confirmation from "
        "within the ensemble family — a sanity check that doesn't depend "
        "on which (K, T) you picked.</p>")

    # ── Shared setup ────────────────────────────────────────────────
    ens_copy = ens.copy()
    # Safeguard against zero K (shouldn't happen but be safe)
    ens_copy['t_over_k'] = ens_copy['threshold'] / ens_copy['K'].replace(0, np.nan)

    # ── A. Full-spectrum profitability rate per (Train, Test) ───────
    rows, cols = len(TRAIN_WINDOWS), len(TEST_WINDOWS)
    prof_rate = np.full((rows, cols), np.nan)
    n_combos = np.full((rows, cols), np.nan)
    for i, tw in enumerate(TRAIN_WINDOWS):
        for j, te in enumerate(TEST_WINDOWS):
            if te >= tw:
                continue
            sub = ens[(ens['train_months'] == tw) &
                      (ens['test_months'] == te)]
            if len(sub) == 0:
                continue
            prof_rate[i, j] = float((sub['profit'] > 0).mean())
            n_combos[i, j] = float(len(sub))

    # ── B. Small-K (K ∈ {10, 20}) vs Large-K (K ∈ {50, 75}) ─────────
    small_k = ens[ens['K'].isin([10, 20])]
    large_k = ens[ens['K'].isin([50, 75])]
    small_profit = build_grid(small_k, TRAIN_WINDOWS, TEST_WINDOWS,
                              'train_months', 'test_months', 'profit',
                              agg='mean')
    large_profit = build_grid(large_k, TRAIN_WINDOWS, TEST_WINDOWS,
                              'train_months', 'test_months', 'profit',
                              agg='mean')
    k_agree = np.full((rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            s, l = small_profit[i, j], large_profit[i, j]
            if np.isnan(s) or np.isnan(l):
                continue
            if s > 0 and l > 0:
                k_agree[i, j] = 2.0
            elif s < 0 and l < 0:
                k_agree[i, j] = -2.0
            else:
                k_agree[i, j] = 0.0

    # ── C. Loose (T/K < 33%) vs Strict (T/K ≥ 40%) consensus ────────
    loose = ens_copy[ens_copy['t_over_k'] < 0.33]
    strict = ens_copy[ens_copy['t_over_k'] >= 0.40]
    loose_profit = build_grid(loose, TRAIN_WINDOWS, TEST_WINDOWS,
                              'train_months', 'test_months', 'profit',
                              agg='mean')
    strict_profit = build_grid(strict, TRAIN_WINDOWS, TEST_WINDOWS,
                               'train_months', 'test_months', 'profit',
                               agg='mean')
    t_agree = np.full((rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            lo, st = loose_profit[i, j], strict_profit[i, j]
            if np.isnan(lo) or np.isnan(st):
                continue
            if lo > 0 and st > 0:
                t_agree[i, j] = 2.0
            elif lo < 0 and st < 0:
                t_agree[i, j] = -2.0
            else:
                t_agree[i, j] = 0.0

    # ── D. Joint confirmation score (0–3) ──────────────────────────
    joint = np.full((rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            if np.isnan(prof_rate[i, j]):
                continue
            score = 0
            # Check 1: majority of (K, T) combos profitable (rate ≥ 50%)
            if prof_rate[i, j] >= 0.50:
                score += 1
            # Check 2: both small-K and large-K positive
            if (not np.isnan(small_profit[i, j]) and
                not np.isnan(large_profit[i, j]) and
                small_profit[i, j] > 0 and large_profit[i, j] > 0):
                score += 1
            # Check 3: both loose and strict consensus positive
            if (not np.isnan(loose_profit[i, j]) and
                not np.isnan(strict_profit[i, j]) and
                loose_profit[i, j] > 0 and strict_profit[i, j] > 0):
                score += 1
            joint[i, j] = float(score)

    # ── Render ──────────────────────────────────────────────────────
    sections.append("<div class='heatmap-grid'>")

    sections.append(render_heatmap_html(
        prof_rate, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "A. Full-Spectrum Profitability Rate per (Train, Test)",
        fmt="{:.0%}", palette='sequential_green',
        caption="Fraction of valid (K, Threshold) ensemble configurations "
                "that produced profit > $0 at this time slice. High rate = "
                "many ensemble variations agree this slice is good. "
                "Even the best time slices don't exceed ~50% here — most "
                "ensemble cells hover around 35–50%, meaning a meaningful "
                "fraction of (K, T) tunings break even or lose. The "
                "≥50%-majority threshold is used for check 1 of the "
                "joint map below."))

    sections.append(render_heatmap_html(
        small_profit, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "B-1. Small Voter Pool (K ∈ {10, 20}) — mean profit",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Averaged over thresholds valid for K=10 and K=20."))

    sections.append(render_heatmap_html(
        large_profit, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "B-2. Large Voter Pool (K ∈ {50, 75}) — mean profit",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Averaged over thresholds valid for K=50 and K=75."))

    sections.append(render_heatmap_html(
        k_agree, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "B-3. K-AGREEMENT MAP (small pool vs large pool)",
        fmt="{:+.0f}", palette='diverging', center=0.0,
        caption="+2 = both small and large voter pools are profitable "
                "(pool-size-independent edge); -2 = both unprofitable; "
                "0 = they disagree."))

    sections.append(render_heatmap_html(
        loose_profit, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "C-1. Loose Consensus (T/K < 33%) — mean profit",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Cells where the consensus threshold is less than a third "
                "of the voter pool. Ensemble fires often."))

    sections.append(render_heatmap_html(
        strict_profit, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "C-2. Strict Consensus (T/K ≥ 40%) — mean profit",
        fmt="${:,.0f}", palette='diverging', center=0.0,
        caption="Cells where the consensus threshold is at least 40% of "
                "the voter pool. Ensemble fires selectively."))

    sections.append(render_heatmap_html(
        t_agree, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "C-3. THRESHOLD-AGREEMENT MAP (loose vs strict)",
        fmt="{:+.0f}", palette='diverging', center=0.0,
        caption="+2 = both loose and strict consensus rules are profitable "
                "(consensus-level-independent edge); -2 = both unprofitable; "
                "0 = they disagree."))

    sections.append(render_heatmap_html(
        joint, TRAIN_WINDOWS, TEST_WINDOWS,
        'Train (mo)', 'Test (mo)',
        "D. JOINT CONFIRMATION SCORE (0–3)",
        fmt="{:.0f}", palette='sequential_green',
        caption="Counts how many of the three checks pass: "
                "(1) ≥ 50% of (K, T) combos profit at this slice, "
                "(2) both small-K and large-K positive, "
                "(3) both loose and strict consensus positive. "
                "A cell scoring 3 is cross-confirmed on every axis. "
                "A cell scoring 2 means the ensemble edge is robust to "
                "K and T tuning (checks 2 and 3), but under half of the "
                "specific (K, T) combos actually profit individually — "
                "i.e., the edge lives in the aggregate, not in every cell."))

    sections.append("</div>")

    # Summary
    n_total = int(np.sum(~np.isnan(joint)))
    n_3 = int(np.sum(joint == 3.0))
    n_2 = int(np.sum(joint == 2.0))
    n_1 = int(np.sum(joint == 1.0))
    n_0 = int(np.sum(joint == 0.0))
    avg_rate = float(np.nanmean(prof_rate)) if n_total > 0 else 0.0
    sections.append(
        f"<p><b>Cross-confirmation summary:</b> "
        f"{n_3}/{n_total} cells pass all 3 checks, "
        f"{n_2}/{n_total} pass 2, "
        f"{n_1}/{n_total} pass 1, "
        f"{n_0}/{n_total} pass none. "
        f"Average full-spectrum profitability rate across valid "
        f"(Train, Test) slices: <b>{avg_rate:.0%}</b>.</p>")

    return sections


# ═════════════════════════════════════════════════════════════════════
# 7c. Per-Config Time Cross-Validation
#     For each top-ranked ensemble (K, T), render its full Train × Test
#     grid so the user can see exactly which time slices drive the
#     aggregate and whether the edge is broadly spread or concentrated.
# ═════════════════════════════════════════════════════════════════════

def render_multimetric_cell_table(prof_mat, shp_mat, trades_mat,
                                  row_labels, col_labels,
                                  row_axis, col_axis, title, caption=""):
    """
    Single Train × Test grid where each cell shows three values:
      - Profit (large, colored background on diverging palette)
      - Sharpe (small)
      - Trade count (small)
    """
    finite = prof_mat[~np.isnan(prof_mat)]
    if len(finite) == 0:
        return (f"<div class='heatmap-block'><h4>{html.escape(title)}</h4>"
                f"<p>(no data)</p></div>")
    vmin, vmax = float(finite.min()), float(finite.max())

    head = (f"<th class='axislabel'>"
            f"{html.escape(row_axis)} \\ {html.escape(col_axis)}</th>")
    for cv in col_labels:
        head += f"<th>{html.escape(str(cv))}</th>"

    body = ""
    for i, rv in enumerate(row_labels):
        body += f"<tr><th class='axislabel'>{html.escape(str(rv))}</th>"
        for j, cv in enumerate(col_labels):
            p = prof_mat[i, j]
            s = shp_mat[i, j]
            t = trades_mat[i, j]
            if pd.isna(p):
                body += "<td style='background:#dddddd;'>—</td>"
                continue
            color = _value_to_color(p, vmin, vmax,
                                    palette='diverging', center=0.0)
            p_txt = f"${p:,.0f}"
            s_txt = f"S {s:.2f}" if not pd.isna(s) else "S —"
            t_txt = f"{int(t)}t" if not pd.isna(t) else "—t"
            body += (
                f"<td style='background:{color}; padding:5px 7px;'>"
                f"<div style='font-size:12.5px; font-weight:600; "
                f"line-height:1.25;'>{p_txt}</div>"
                f"<div style='font-size:10.5px; color:#333; "
                f"line-height:1.25;'>{s_txt} &middot; {t_txt}</div>"
                f"</td>"
            )
        body += "</tr>"

    legend = (f"<div class='legend'>Each cell: "
              f"<b>profit</b> (top) &middot; "
              f"<b>Sharpe · trades</b> (bottom). "
              f"Background = profit (red ↔ green, centered at $0). "
              f"Range: ${vmin:,.0f} to ${vmax:,.0f}.</div>")
    cap = (f"<div class='caption'>{html.escape(caption)}</div>"
           if caption else "")

    return (f"<div class='heatmap-block'>"
            f"<h4>{html.escape(title)}</h4>"
            f"{cap}"
            f"<table class='heatmap multimetric'>"
            f"<thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table>"
            f"{legend}"
            f"</div>")


def per_ensemble_time_validation(ens, ranked, n_top=20):
    """
    For every ensemble_aggregate (K, T) that appears in the top n_top rows
    of the ranking, render a compact Train × Test heatmap showing that
    config's per-slice profit / Sharpe / trades.
    """
    sections = []
    sections.append("<h3>Per-Config Time Cross-Validation</h3>")
    sections.append(
        "<p>Each aggregate row in the Top-20 ranking (Part 5) hides 18 "
        "specific (Train, Test) slices. This section expands each of the "
        "top-ranked ensemble configurations into its full time grid so you "
        "can see exactly which time slices drive the aggregate — and "
        "whether the edge is broadly spread or concentrated in a few cells.</p>")
    sections.append(
        "<p>Each cell in the drill-down heatmaps shows three numbers: the "
        "<b>profit</b> at that (Train, Test) slice, below it the "
        "<b>Sharpe</b> ratio and the <b>trade count</b> for that slice. "
        "Background color is profit on a diverging red ↔ green palette "
        "centered at $0, so green cells = profitable slice, red cells = "
        "losing slice.</p>")

    top = ranked.head(n_top)
    ens_agg = top[top['engine'] == 'ensemble_aggregate']

    if ens_agg.empty:
        sections.append(
            "<p>No ensemble_aggregate rows appear in the top "
            f"{n_top} of the ranking.</p>")
        return sections

    sections.append(
        f"<p><i>Drilling down into {len(ens_agg)} ensemble configurations "
        f"from the Top-{n_top} ranking, in order of composite robustness.</i></p>")

    for rank_idx, (_, row) in enumerate(ens_agg.iterrows(), start=1):
        try:
            K = int(row['K_or_topN'])
            T = int(row['threshold'])
        except (ValueError, TypeError):
            continue
        config_label = f'K={K}  T={T}'

        sub = ens[(ens['K'] == K) & (ens['threshold'] == T)]

        prof = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                          'train_months', 'test_months', 'profit')
        shp = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                         'train_months', 'test_months', 'oos_sharpe')
        tr = build_grid(sub, TRAIN_WINDOWS, TEST_WINDOWS,
                        'train_months', 'test_months', 'n_trades')

        n_valid = int(np.sum(~np.isnan(prof)))
        if n_valid == 0:
            continue
        n_pos = int(np.nansum(prof > 0))
        mean_p = float(np.nanmean(prof))
        std_p = float(np.nanstd(prof))
        max_p = float(np.nanmax(prof))
        min_p = float(np.nanmin(prof))
        flat = np.where(np.isnan(prof), -np.inf, prof)
        bi, bj = np.unravel_index(int(np.argmax(flat)), flat.shape)
        best_slice_str = (f"Train {TRAIN_WINDOWS[bi]}m / "
                          f"Test {TEST_WINDOWS[bj]}m")

        anchor = f"cfg-K{K}-T{T}"
        sections.append(
            f"<h4 id='{anchor}'>#{rank_idx} &nbsp; {config_label}</h4>")
        sections.append(
            f"<p><b>Aggregate across {n_valid} valid (Train, Test) slices:</b> "
            f"mean profit <b>${mean_p:,.0f}</b>, "
            f"std <b>${std_p:,.0f}</b>, "
            f"range <b>${min_p:,.0f}</b> to <b>${max_p:,.0f}</b> "
            f"(peak at <b>{best_slice_str}</b>). "
            f"Profitable in <b>{n_pos}/{n_valid}</b> slices "
            f"({n_pos/max(n_valid,1):.0%}). "
            f"Composite robustness: <b>{row['robustness_score']:.3f}</b>.</p>"
        )
        sections.append("<div class='heatmap-grid'>")
        sections.append(render_multimetric_cell_table(
            prof, shp, tr, TRAIN_WINDOWS, TEST_WINDOWS,
            'Train (mo)', 'Test (mo)',
            f"{config_label}  —  per (Train, Test) slice",
        ))
        sections.append("</div>")

    return sections


# ═════════════════════════════════════════════════════════════════════
# 8. Investigate-further ranking
# ═════════════════════════════════════════════════════════════════════

def rank_investigate(summary_rows):
    df = pd.DataFrame(summary_rows)
    if df.empty:
        return df
    df = df.sort_values('robustness_score', ascending=False, na_position='last')
    df = df.reset_index(drop=True)
    return df


def render_ranked_html(df, n=20, min_trades=80):
    """
    Display top-n ranking table.

    Fairness filters:
      - Cells with n_trades < `min_trades` are hidden from the ranking
        table (they remain in the saved CSV). Small-sample peaks can
        inflate Sharpe/PF by chance, so a trade floor is applied.

    Added columns for cross-cell fairness:
      - oos_start / oos_end / oos_years — the out-of-sample window
        actually traded by this cell. Makes it visible that different
        (Train, Test) cells face different dates and different span.
      - profit_per_year — profit / oos_years. Normalizes cumulative
        dollar profit across cells with different OOS span.
    """
    if df.empty:
        return "<p>No cells available to rank.</p>"

    # Sample-size floor for display (filtered cells still in the CSV).
    if 'n_trades' in df.columns:
        filtered = df[df['n_trades'].fillna(0) >= min_trades].copy()
        n_hidden = len(df) - len(filtered)
    else:
        filtered = df.copy()
        n_hidden = 0

    if filtered.empty:
        return (f"<p>No cells with n_trades ≥ {min_trades} to rank "
                f"(hidden {n_hidden} cells).</p>")

    top = filtered.head(n).copy()

    cols = ['engine', 'config', 'train_months', 'test_months',
            'oos_start', 'oos_end', 'oos_years',
            'profit', 'profit_per_year',
            'sharpe', 'profit_factor', 'max_dd_pct',
            'n_trades', 'neighbor_consensus_4', 'joint_consensus_4',
            'robustness_score']
    if 'profitability_rate' in top.columns:
        cols.append('profitability_rate')

    # Friendly column header labels
    labels = {
        'oos_start': 'OOS start',
        'oos_end': 'OOS end',
        'oos_years': 'OOS yrs',
        'profit': 'profit (cum.)',
        'profit_per_year': '$/yr',
        'max_dd_pct': 'max DD',
        'neighbor_consensus_4': '4-nbr cons.',
        'joint_consensus_4': 'joint cons.',
        'robustness_score': 'robust',
        'profitability_rate': 'T×T prof. rate',
    }

    html_rows = [
        f"<p style='font-size:12.5px;color:#555;'>Showing top "
        f"<b>{len(top)}</b> of <b>{len(filtered)}</b> cells with "
        f"n_trades ≥ <b>{min_trades}</b>. "
        f"<b>{n_hidden}</b> cells with fewer trades are excluded from "
        f"this ranking (they remain in <code>robustness_summary.csv</code>).</p>",
        "<table class='ranked'><thead><tr>"
    ]
    for c in cols:
        html_rows.append(f"<th>{html.escape(labels.get(c, c))}</th>")
    html_rows.append("</tr></thead><tbody>")
    for _, r in top.iterrows():
        html_rows.append("<tr>")
        for c in cols:
            v = r.get(c, '')
            if isinstance(v, float):
                if np.isnan(v):
                    txt = '—'
                elif c == 'profit':
                    txt = f"${v:,.0f}"
                elif c == 'profit_per_year':
                    txt = f"${v:,.0f}/yr"
                elif c == 'oos_years':
                    txt = f"{v:.2f}"
                elif c in ('neighbor_consensus_4', 'joint_consensus_4',
                           'profitability_rate'):
                    txt = f"{v:.0%}"
                elif c == 'max_dd_pct':
                    txt = f"{v:.1f}%"
                elif c == 'robustness_score':
                    txt = f"{v:.3f}"
                elif c == 'n_trades':
                    txt = f"{v:.0f}"
                elif c in ('train_months', 'test_months'):
                    txt = f"{int(v)}"
                else:
                    txt = f"{v:.2f}"
            elif isinstance(v, (int, np.integer)):
                txt = str(int(v))
            else:
                txt = str(v) if v != '' else '—'
            html_rows.append(f"<td>{html.escape(txt)}</td>")
        html_rows.append("</tr>")
    html_rows.append("</tbody></table>")
    return ''.join(html_rows)


# ═════════════════════════════════════════════════════════════════════
# 9. Verdict generator
# ═════════════════════════════════════════════════════════════════════

def generate_verdict(std, ens, ranked):
    """Auto-generate a plain-language verdict from the data."""
    lines = []

    # Standard agg: where do we see most green?
    std_pivot = std.groupby(['train_months', 'test_months'])['profit'].mean().unstack()
    train_winners = std_pivot.mean(axis=1).sort_values(ascending=False)
    test_winners = std_pivot.mean(axis=0).sort_values(ascending=False)

    # Ensemble agg: which K, T reliably profitable?
    ens['profitable'] = (ens['profit'] > 0).astype(int)
    kt_profitability = ens.groupby(['K', 'threshold'])['profitable'].mean()
    best_kt = kt_profitability.sort_values(ascending=False).head(5)

    lines.append("<h3>Auto-Verdict</h3>")

    lines.append("<h4>1. Most reliable training windows (Standard WFO)</h4>")
    lines.append("<p>Average profit across all test windows and Top-N sizes:</p>")
    lines.append("<ul>")
    for tw, p in train_winners.items():
        lines.append(f"<li>Train = <b>{tw} months</b> → mean profit ${p:,.0f}</li>")
    lines.append("</ul>")

    lines.append("<h4>2. Most reliable test windows (Standard WFO)</h4>")
    lines.append("<ul>")
    for te, p in test_winners.items():
        lines.append(f"<li>Test = <b>{te} months</b> → mean profit ${p:,.0f}</li>")
    lines.append("</ul>")

    lines.append("<h4>3. Top 5 (K, Threshold) combos by profitability rate "
                 "across all (Train, Test) slices</h4>")
    lines.append("<ul>")
    for (K, T), rate in best_kt.items():
        sub = ens[(ens['K'] == K) & (ens['threshold'] == T)]
        mean_profit = sub['profit'].mean()
        mean_sharpe = sub['oos_sharpe'].mean()
        mean_trades = sub['n_trades'].mean()
        total_trades = sub['n_trades'].sum()
        lines.append(f"<li>K={K}, T={T} (i.e., {T}/{K} = {T/K:.0%} consensus required) "
                     f"→ profitable in <b>{rate:.0%}</b> of (Train, Test) slices "
                     f"| mean profit <b>${mean_profit:,.0f}</b> "
                     f"| mean Sharpe <b>{mean_sharpe:.2f}</b> "
                     f"| avg <b>{mean_trades:.0f}</b> trades/slice "
                     f"(total <b>{total_trades:,.0f}</b> trades across all slices)</li>")
    lines.append("</ul>")

    lines.append("<h4>4. Top 5 cells overall by composite robustness</h4>")
    if not ranked.empty:
        lines.append("<ol>")
        for i, r in ranked.head(5).iterrows():
            tw = r.get('train_months', '')
            te = r.get('test_months', '')
            tw_te = (f"Train {tw}m / Test {te}m" if tw != '' and te != ''
                     else "(aggregate K×T cell)")
            n_tr = r.get('n_trades', None)
            tr_str = (f"{n_tr:.0f} trades" if isinstance(n_tr, (int, float))
                      and not (isinstance(n_tr, float) and np.isnan(n_tr))
                      else "trade count n/a")
            lines.append(
                f"<li><b>{r['config']}</b> @ {tw_te} — "
                f"profit ${r['profit']:,.0f}, "
                f"Sharpe {r['sharpe']:.2f}, "
                f"PF {r['profit_factor']:.2f}, "
                f"{tr_str}, "
                f"4-neighbor consensus {r['neighbor_consensus_4']*100:.0f}%, "
                f"robustness {r['robustness_score']:.3f}</li>"
            )
        lines.append("</ol>")

    lines.append("<h4>5. Bottom line</h4>")
    n_robust = int((ranked['robustness_score'] > 0.20).sum())
    n_total = len(ranked)
    if n_robust >= 10:
        verdict = (f"<b>Real signal likely.</b> {n_robust} of {n_total} cells "
                   f"clear the robustness > 0.20 bar, which means there are "
                   f"<i>regions</i> of the parameter space (not isolated peaks) "
                   f"that produce profit with neighborhood consensus. "
                   f"Investigate the train/test windows and (K, T) combos "
                   f"highlighted above first.")
    elif n_robust >= 3:
        verdict = (f"<b>Modest, narrow signal.</b> Only {n_robust} of {n_total} "
                   f"cells meet the robustness bar. The edge exists but is "
                   f"localized — be cautious and stress-test on additional "
                   f"out-of-sample data before deploying.")
    else:
        verdict = (f"<b>Weak / suspect signal.</b> Only {n_robust} of {n_total} "
                   f"cells meet the robustness bar. Most positive results are "
                   f"isolated cells without neighborhood consensus — high risk "
                   f"of overfitting. Reconsider the strategy pool, the gap "
                   f"thresholds, or the cost assumptions before continuing.")
    lines.append(f"<p>{verdict}</p>")

    return ''.join(lines)


# ═════════════════════════════════════════════════════════════════════
# 10. Top-level HTML assembly
# ═════════════════════════════════════════════════════════════════════

CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       max-width: 1100px; margin: 24px auto; padding: 0 20px;
       background: #fafafa; color: #222; line-height: 1.5; }
h1 { border-bottom: 3px solid #333; padding-bottom: 8px; }
h2 { border-bottom: 1px solid #aaa; padding-bottom: 4px; margin-top: 36px; }
h3 { margin-top: 28px; color: #444; }
h4 { margin-top: 20px; margin-bottom: 6px; color: #555; }
.heatmap-grid { display: flex; flex-direction: column; gap: 22px; margin: 16px 0; }
.heatmap-block { background: white; padding: 12px 14px; border: 1px solid #e0e0e0;
                 border-radius: 4px; }
table.heatmap { border-collapse: collapse; font-size: 13px; margin: 8px 0;
                background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
table.heatmap th, table.heatmap td {
    border: 1px solid #ccc; padding: 6px 10px; text-align: center;
    min-width: 60px; font-variant-numeric: tabular-nums; }
table.heatmap.multimetric td { min-width: 88px; padding: 5px 7px;
                                line-height: 1.25; }
table.heatmap.multimetric th { padding: 6px 8px; }
table.heatmap th { background: #2c3e50; color: white; font-weight: 600; }
table.heatmap th.axislabel { background: #34495e; }
.legend { font-size: 11px; color: #666; margin-bottom: 4px; }
.caption { font-size: 12px; color: #555; margin-bottom: 4px; font-style: italic; }
table.ranked { border-collapse: collapse; font-size: 13px; width: 100%;
               background: white; }
table.ranked th, table.ranked td { border: 1px solid #ccc; padding: 6px 10px;
                                    text-align: center; }
table.ranked th { background: #2c3e50; color: white; }
table.ranked tbody tr:nth-child(even) { background: #f5f5f5; }
.toc { background: white; padding: 12px 20px; border: 1px solid #ddd;
       margin: 16px 0; }
.toc a { text-decoration: none; color: #2980b9; }
.toc a:hover { text-decoration: underline; }
.preamble { background: #fff3cd; border: 1px solid #ffeaa7; padding: 12px 16px;
            margin: 16px 0; border-radius: 4px; }
.methodology { background: #eaf4fb; border: 1px solid #b6d8ee; padding: 14px 18px;
               margin: 16px 0; border-radius: 4px; }
.methodology code { background: #ffffff; padding: 1px 4px; border: 1px solid #cfd8dc;
                    border-radius: 3px; font-size: 12.5px; }
.methodology .formula { background: #ffffff; padding: 10px 14px; border-left: 3px solid #2980b9;
                        font-family: 'Consolas', 'Menlo', monospace; font-size: 13px;
                        margin: 8px 0; white-space: pre; overflow-x: auto; }
"""


def assemble_report(std_sections, ens_sections, cross_sections,
                    ens_cross_sections, ranked_html, ens_time_sections,
                    verdict_html, std_csv_name, ens_csv_name):
    parts = []
    parts.append(f"<!doctype html><html><head><meta charset='utf-8'>"
                 f"<title>Final Verdict — Robustness Report</title>"
                 f"<style>{CSS}</style></head><body>")
    parts.append("<h1>Final Verdict — Robustness Analysis</h1>")
    parts.append(f"<p style='color:#666;'>Generated "
                 f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} from "
                 f"<code>{html.escape(std_csv_name)}</code> and "
                 f"<code>{html.escape(ens_csv_name)}</code>.</p>")
    # Detect and announce common-overlap mode
    if 'common' in std_csv_name.lower() or 'common' in ens_csv_name.lower():
        parts.append(
            "<div style='background:#d4edda; border:1px solid #a3d7ac; "
            "padding:10px 14px; border-radius:4px; color:#155724;'>"
            "<b>Common-overlap mode is active.</b> Every cell in every "
            "heatmap walks through the <i>same</i> out-of-sample window "
            "(starting at <code>first_date + max(TRAIN_WINDOWS) months</code>), "
            "so cumulative profit, Sharpe, and trade counts are directly "
            "comparable across cells regardless of train-window length. "
            "This is the gold-standard fair-comparison mode — short-train "
            "cells lose their early-OOS period to match long-train cells. "
            "The <code>OOS start</code> and <code>OOS end</code> columns in "
            "Part 5's ranking will be identical across all rows.</div>")

    parts.append("""
    <div class='preamble'>
      <b>How to read this report.</b> Every heatmap shows one metric. Heatmaps
      are laid out one per row (single column), in the order:
      <i>raw performance → trade count → sign / consensus → stability →
      composite robustness</i>. Read top-to-bottom.<br><br>
      The <i>diverging</i> palettes (red ↔ green) center on a meaningful pivot
      (zero for profit/Sharpe, 1.0 for profit factor, 50% for WFE).
      The <i>sequential green</i> palettes go white → green for "more is
      better" metrics like neighbor consensus and the composite robustness
      score. The <i>reversed red</i> palette is used for max drawdown
      (less negative = greener).
      <br><br>
      <b>The headline maps</b> are the "Composite Robustness Score" heatmaps
      and the cross-engine "Agreement Map". Use those first to spot
      regions worth investigating, then drill down into the per-metric
      heatmaps to confirm <i>why</i> the region is robust.
    </div>
    """)

    parts.append("""
    <div class='methodology'>
      <h3 style='margin-top:0;'>What the Composite Robustness Score Means</h3>
      <p>Every cell in every heatmap gets a 0–1 score that combines four
      things: own profitability, own risk-adjusted quality, what the
      neighbors do, and how smooth the local surface is. The goal is to
      penalize single lucky peaks and reward broad green regions.</p>

      <div class='formula'>quality        = 0.5 × clip(profit / profit_scale, 0, 1)
                 + 0.5 × clip(Sharpe / sharpe_scale, 0, 1)
                 (forced to 0 if profit ≤ 0 OR Sharpe ≤ 0)

joint_consensus = fraction of 4 immediate neighbors (up/down/left/right)
                 with BOTH profit > 0 AND Sharpe > 0           (0.00 – 1.00)

stability       = 1 − clip(local_std / profit_scale, 0, 1)
                 where local_std = std(profit over self + neighbors)

robustness      = quality × joint_consensus × (0.5 + 0.5 × stability)
</div>

      <p><b>Scales used in this run:</b> Standard WFO uses
      <code>profit_scale=$5,000</code>, <code>sharpe_scale=1.5</code>.
      Ensemble aggregate uses <code>profit_scale=$2,000</code>,
      <code>sharpe_scale=1.0</code> (ensemble is a single $16K stream so
      absolute dollars scale smaller than the Top-N portfolios).</p>

      <p><b>Interpretation:</b></p>
      <ul>
        <li><b>≥ 0.60</b> — strong, broad signal. Region worth a deep-dive.</li>
        <li><b>0.30 – 0.60</b> — decent signal. Stress-test with perturbed
            cost/slippage assumptions before trusting.</li>
        <li><b>0.10 – 0.30</b> — weak. Likely needs favorable conditions to
            hold up live.</li>
        <li><b>&lt; 0.10</b> — probably noise.</li>
      </ul>

      <p><b>Important caveat about trade counts.</b> A high robustness
      score with very few trades is still suspect: small sample sizes
      can inflate Sharpe and profit factor by accident. Always check the
      "Number of OOS Trades" heatmaps alongside the robustness map.
      Fewer than ~50 trades in a cell → treat the metrics as thin.</p>
    </div>
    """)

    parts.append("<div class='toc'><b>Contents</b><ul>"
                 "<li><a href='#standard'>Part 1 — Standard WFO (Train × Test × Top-N)</a></li>"
                 "<li><a href='#ensemble'>Part 2 — Ensemble WFO (K × Threshold)</a></li>"
                 "<li><a href='#cross'>Part 3 — Cross-Engine Confirmation (Standard vs Ensemble)</a></li>"
                 "<li><a href='#ensemble-cross'>Part 4 — Ensemble Cross-Confirmation (K and Threshold variations agreeing)</a></li>"
                 "<li><a href='#ranked'>Part 5 — Investigate-Further Ranking</a></li>"
                 "<li><a href='#time-crossval'>Part 6 — Per-Config Time Cross-Validation</a></li>"
                 "<li><a href='#verdict'>Part 7 — Auto-Verdict</a></li>"
                 "</ul></div>")

    parts.append("<h2 id='standard'>Part 1 — Standard WFO</h2>")
    parts.extend(std_sections)

    parts.append("<h2 id='ensemble'>Part 2 — Ensemble WFO</h2>")
    parts.extend(ens_sections)

    parts.append("<h2 id='cross'>Part 3 — Cross-Engine Confirmation</h2>")
    parts.extend(cross_sections)

    parts.append("<h2 id='ensemble-cross'>Part 4 — Ensemble Cross-Confirmation</h2>")
    parts.extend(ens_cross_sections)

    parts.append("<h2 id='ranked'>Part 5 — Top 20 Cells by Composite Robustness</h2>")
    parts.append("<p>Ranking combines own profitability + own Sharpe quality + "
                 "fraction of neighbors that are also profitable + low local "
                 "volatility. Cells from both engines are ranked together.</p>")
    parts.append(
        "<p><b>Reading the columns.</b> Every row is fully self-consistent — "
        "all the displayed metrics (profit, Sharpe, PF, Max DD, trades) "
        "refer to the specific (Train, Test, config) cell shown in that "
        "row; what varies by engine is <i>how</i> that row is chosen:</p>"
        "<ul>"
        "<li><code>standard</code> — one row per (Train × Test × Top-N) "
        "configuration. Metrics are the OOS values for that single cell.</li>"
        "<li><code>ensemble_aggregate</code> — one row per (K × Threshold) "
        "configuration. The <code>train_months</code> and "
        "<code>test_months</code> columns point to the <b>peak-profit "
        "(Train, Test) slice</b> for that (K, T); the other metrics are "
        "the values <i>at that peak slice</i>, so they match exactly "
        "what Part 6's drill-down shows in the brightest green cell. "
        "The ranking itself is driven by the aggregate-neighborhood "
        "<code>robustness_score</code> column (computed on the full K × T "
        "aggregate grid), not by the peak-slice profit. "
        "<code>profitability_rate</code> is also aggregate — it reports "
        "the fraction of the 18 valid (Train, Test) slices where this "
        "(K, T) was profitable.</li>"
        "</ul>"
        "<p><b>Fairness columns (new).</b> Different (Train, Test) cells "
        "face <i>different</i> out-of-sample periods — a Train=6 / Test=1 "
        "cell gets ~4.2 OOS years starting mid-2020; a Train=24 / Test=6 "
        "cell gets ~3 OOS years starting early 2022. That means cumulative "
        "dollar profit is <i>not</i> directly comparable across rows. "
        "Three columns now surface the comparison terms:</p>"
        "<ul>"
        "<li><code>OOS start</code> / <code>OOS end</code> — the actual "
        "out-of-sample date range walked by this cell.</li>"
        "<li><code>OOS yrs</code> — OOS span in years.</li>"
        "<li><code>$/yr</code> — <code>profit / oos_years</code>. "
        "Duration-normalized dollar magnitude. Use this to compare "
        "cells with different OOS spans apples-to-apples.</li>"
        "</ul>"
        "<p><b>Sample-size floor.</b> Cells with <code>n_trades &lt; 80</code> "
        "are <i>hidden from this table</i> to avoid small-sample peaks that "
        "can inflate Sharpe and profit factor by chance. All hidden cells "
        "remain in <code>reports/robustness_summary.csv</code> for full "
        "transparency.</p>"
        "<p>So if Part 5 says <code>K=30 T=8 · Train=6 · Test=1 · "
        "$4,892 · Sharpe 1.69 · 243 trades</code>, you will find the same "
        "numbers at the Train=6 / Test=1 cell of the K=30 T=8 drill-down "
        "heatmap in Part 6, and the <code>$/yr</code> column will show "
        "the equivalent annualized figure for fair comparison against "
        "other rows with different OOS span.</p>")
    parts.append(ranked_html)

    parts.append("<h2 id='time-crossval'>Part 6 — Per-Config Time Cross-Validation</h2>")
    parts.extend(ens_time_sections)

    parts.append("<h2 id='verdict'>Part 7 — Auto-Verdict</h2>")
    parts.append(verdict_html)

    parts.append("</body></html>")
    return ''.join(parts)


# ═════════════════════════════════════════════════════════════════════
# 11. Main
# ═════════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  Final-Verdict Robustness Analysis")
    print("=" * 80)

    std, ens, std_name, ens_name = load_results()
    print(f"  Standard rows: {len(std)}")
    print(f"  Ensemble rows: {len(ens)}")

    print("\nAnalyzing Standard WFO...")
    std_sections, std_summary = analyze_standard(std)

    print("Analyzing Ensemble WFO...")
    ens_sections, ens_summary = analyze_ensemble(ens)

    print("Cross-engine confirmation (Standard vs Ensemble)...")
    cross_sections = cross_engine_agreement(std, ens)

    print("Ensemble cross-confirmation (K × Threshold variations agreeing)...")
    ens_cross_sections = ensemble_cross_confirmation(ens)

    print("Ranking cells by robustness...")
    all_summary = std_summary + ens_summary
    ranked = rank_investigate(all_summary)

    # Save summary CSV
    out_csv = REPORTS_DIR / "robustness_summary.csv"
    ranked.to_csv(out_csv, index=False)
    print(f"  Summary CSV: {out_csv}")

    print("Generating verdict...")
    verdict_html = generate_verdict(std, ens, ranked)

    print("Per-config time cross-validation...")
    ens_time_sections = per_ensemble_time_validation(ens, ranked, n_top=20)

    print("Assembling HTML report...")
    ranked_html = render_ranked_html(ranked, n=20)
    full_html = assemble_report(std_sections, ens_sections, cross_sections,
                                ens_cross_sections, ranked_html,
                                ens_time_sections, verdict_html,
                                std_name, ens_name)

    out_html = REPORTS_DIR / "robustness_report.html"
    out_html.write_text(full_html, encoding='utf-8')
    print(f"  HTML report: {out_html}")

    # Console summary
    print("\n" + "=" * 80)
    print("  TOP 10 BY ROBUSTNESS  (n_trades ≥ 80; lower-count cells hidden)")
    print("=" * 80)
    # Apply the same sample-size floor as the HTML ranking.
    filtered = (ranked[ranked['n_trades'].fillna(0) >= 80]
                if 'n_trades' in ranked.columns else ranked)
    n_hidden = len(ranked) - len(filtered)
    for i, (_, r) in enumerate(filtered.head(10).iterrows(), start=1):
        loc = (f"Train={int(r['train_months'])}m Test={int(r['test_months'])}m"
               if r['train_months'] != '' and pd.notna(r['train_months'])
               else "(aggregate)")
        n_tr = r.get('n_trades', float('nan'))
        tr_txt = (f"{n_tr:>5.0f}t"
                  if not (isinstance(n_tr, float) and np.isnan(n_tr))
                  else "   ??t")
        ppy = r.get('profit_per_year', float('nan'))
        ppy_txt = (f"${ppy:>6,.0f}/yr"
                   if not (isinstance(ppy, float) and np.isnan(ppy))
                   else "      ?/yr")
        oos_s = str(r.get('oos_start', ''))[:7] or '???-??'
        oos_e = str(r.get('oos_end', ''))[:7] or '???-??'
        print(f"  {i:2d}. {r['config']:10s} {loc:26s} "
              f"OOS {oos_s}→{oos_e}  "
              f"profit ${r['profit']:>7,.0f} ({ppy_txt})  "
              f"S {r['sharpe']:>4.2f}  PF {r['profit_factor']:>4.2f}  "
              f"{tr_txt}  robust {r['robustness_score']:.3f}")
    if n_hidden:
        print(f"\n  ({n_hidden} cells with n_trades < 80 hidden; "
              f"see robustness_summary.csv for the full list.)")

    print(f"\nDone. Open in browser:")
    print(f"  file://{out_html.absolute()}")


if __name__ == "__main__":
    main()
