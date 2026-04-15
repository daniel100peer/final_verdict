"""
═══════════════════════════════════════════════════════════════════════════
  walkforward.py — Main WFO runner (pre-filter + independent signals +
                   ensemble consensus, Numba-accelerated)
═══════════════════════════════════════════════════════════════════════════

  Three methodological improvements over the DSR variant (walkforward_dsr.py):
    1. Pre-filter ~5,100 strategies → ~500 structurally unique
       (greedy_dedup / filter_ledger — defined in this file)
    2. Add ~100 genuinely independent signal strategies
       (build_independent from strategies.py)
    3. Ensemble/consensus WFO on a single $16K equity curve

  Speed optimizations:
    • Numba JIT universal trade table (100-200x faster golden run)
    • Parallel WFO heatmap cells (ProcessPoolExecutor, Nx cores)
    • Pre-indexed ledger slicing (2x faster date filtering)
    • Vectorized scoring aggregation (2-3x faster)
    • Dict-based row access for condition evaluation (50x faster)

  Scoring: pure Net Profit (the pre-filter already handles diversity,
  so a simpler ranking reduces selection noise).

  Run:  python walkforward.py
═══════════════════════════════════════════════════════════════════════════
"""

import sys, os, glob, pickle, multiprocessing
from pathlib import Path
from datetime import datetime
from dateutil.relativedelta import relativedelta
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(os.path.abspath(__file__)).parent))

from engine import (load_and_prepare_data, backtest_strategy,
                    INITIAL_CAPITAL, attach_ex_dividend_flag, calc_commission)
from strategies import (
    build as build_core, enrich_dataframe,
    build_independent, enrich_independent, enrich_cross_asset,
)
from walkforward_dsr import (
    build_portfolio_equity, compute_buy_hold, WFE_SHARPE_FLOOR,
)
from engine import fast_golden_run, verify_against_original


# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

TRAIN_WINDOWS       = [6, 9, 12, 15, 18, 24]
TEST_WINDOWS        = [1, 2, 3, 6]
TOP_NS              = [3, 5, 10]
PREFILTER_OVERLAP   = 0.50
PREFILTER_MIN_TRADES = 10

# Ensemble config — multiple K values (spread apart to avoid overfitting)
ENSEMBLE_KS         = [10, 20, 30, 50, 75]  # voter pool sizes
ENSEMBLE_THRESHOLDS = [3, 5, 8, 10, 15, 20, 25, 30]  # consensus thresholds
# Not every threshold applies to every K — thresholds > K are skipped automatically

CACHE_PREFIX = "golden"

# Common-overlap mode: when True, every WFO cell begins its first OOS step
# at the same date (`first_date + max(TRAIN_WINDOWS)` months), so all cells
# walk through exactly the same out-of-sample window. Makes cumulative
# profit and trade-count directly comparable across cells with different
# train lengths.  Set False to restore legacy per-cell OOS-start behavior.
COMMON_OOS_OVERLAP = True

# Parallelism config
N_WORKERS = max(1, os.cpu_count() - 1)  # leave one core free

# Module-level globals read by worker processes.
_SHARED_LEDGER = None
_COMMON_OOS_START = None  # pd.Timestamp or None


# ═══════════════════════════════════════════════════════════════════════
# PRE-FILTER — Overlap-Based Strategy Deduplication
# ═══════════════════════════════════════════════════════════════════════
#
# Reduces a pool of 5,000+ strategies to ~500 structurally unique ones
# by measuring trade-day overlap and greedily removing redundant
# strategies. Directly addresses the multiple-testing problem: fewer
# strategies in the WFO pool means the top-ranked ones are more likely
# to represent genuine edges rather than statistical flukes.
#
# Public API used by main(): greedy_dedup, filter_ledger, verify_prefilter.
# ═══════════════════════════════════════════════════════════════════════


def compute_trade_day_sets(ledger):
    """Return {strategy_name: set(normalized_trade_dates)}."""
    return (
        ledger
        .groupby('strategy')['date']
        .apply(lambda g: set(g.dt.normalize()))
        .to_dict()
    )


def compute_quality_scores(ledger, min_trades=10):
    """
    Score all strategies by Net Profit (no DSR, no composite weighting —
    the pre-filter handles diversity separately).
    Returns DataFrame sorted by score descending.
    """
    results = []
    for name, g in ledger.groupby('strategy'):
        pnls = g['net_pnl']
        n = len(pnls)
        if n < min_trades:
            continue
        net_profit = float(pnls.sum())
        rets = pnls / INITIAL_CAPITAL
        sharpe = (float(np.sqrt(252) * rets.mean() / (rets.std() + 1e-10))
                  if n > 1 else 0.0)
        gross_w = float(pnls[pnls > 0].sum())
        gross_l = float(abs(pnls[pnls < 0].sum()))
        pf = min((gross_w / gross_l) if gross_l > 0 else 10.0, 10.0)
        equity = INITIAL_CAPITAL + pnls.cumsum()
        running_max = equity.expanding().max()
        dd_pct = (float(((equity - running_max) / running_max).min() * 100)
                  if len(equity) > 0 else 0.0)
        results.append({
            'strategy': name, 'trades': n,
            'net_profit': net_profit, 'sharpe': sharpe,
            'profit_factor': pf, 'max_dd_pct': dd_pct,
        })

    if not results:
        return pd.DataFrame()
    rdf = pd.DataFrame(results)
    rdf['score'] = rdf['net_profit'].astype(float)
    return rdf.sort_values('score', ascending=False).reset_index(drop=True)


def greedy_dedup(ledger, max_overlap=0.50, min_trades=10, verbose=True):
    """
    Overlap-based deduplication of strategies.

    Algorithm:
      1. Score all strategies by Net Profit.
      2. Compute trade-day fingerprints.
      3. Greedy pass in quality order: keep a strategy only if its
         maximum overlap with ANY already-kept strategy is < max_overlap.

    Overlap is asymmetric:
        |shared_days| / |candidate_days|

    Returns: list of strategy names to keep.
    """
    if verbose:
        n_total = ledger['strategy'].nunique()
        print(f"\n  PRE-FILTER: {n_total} strategies, "
              f"max_overlap={max_overlap}, min_trades={min_trades}")

    scores = compute_quality_scores(ledger, min_trades=min_trades)
    if scores.empty:
        print("  WARNING: No strategies passed min_trades filter")
        return []

    fingerprints = compute_trade_day_sets(ledger)

    kept_names = []
    kept_fps = []
    n_checked = 0
    n_rejected_overlap = 0

    for _, row in scores.iterrows():
        name = row['strategy']
        fp = fingerprints.get(name, set())
        if len(fp) < min_trades:
            continue
        n_checked += 1
        too_similar = False
        for sel_fp in kept_fps:
            shared = len(fp & sel_fp)
            overlap = shared / len(fp)
            if overlap > max_overlap:
                too_similar = True
                n_rejected_overlap += 1
                break
        if not too_similar:
            kept_names.append(name)
            kept_fps.append(fp)

    if verbose:
        print(f"  Checked: {n_checked} eligible strategies")
        print(f"  Kept:    {len(kept_names)} structurally unique")
        print(f"  Rejected (overlap): {n_rejected_overlap}")
        print(f"  Reduction: {n_total} → {len(kept_names)} "
              f"({100 * len(kept_names) / max(n_total, 1):.0f}%)")
        kept_set = set(kept_names)
        kept_scores = scores[scores['strategy'].isin(kept_set)]
        if not kept_scores.empty:
            print(f"  Kept pool — Avg Sharpe: {kept_scores['sharpe'].mean():.3f}, "
                  f"Avg Net: ${kept_scores['net_profit'].mean():,.0f}, "
                  f"Avg Trades: {kept_scores['trades'].mean():.0f}")

    return kept_names


def filter_ledger(ledger, kept_names):
    """Return ledger filtered to only the kept strategies."""
    kept_set = set(kept_names)
    return ledger[ledger['strategy'].isin(kept_set)].copy()


def verify_prefilter(ledger, kept_names, max_overlap):
    """
    Verification: check that all pairwise overlaps among kept strategies
    are within the threshold. Prints results.
    """
    fingerprints = compute_trade_day_sets(ledger)
    kept_fps = [(name, fingerprints.get(name, set())) for name in kept_names]

    max_observed = 0.0
    n_pairs = 0
    n_violations = 0

    for i in range(len(kept_fps)):
        name_a, fp_a = kept_fps[i]
        if not fp_a:
            continue
        for j in range(i + 1, len(kept_fps)):
            name_b, fp_b = kept_fps[j]
            if not fp_b:
                continue
            n_pairs += 1
            shared = len(fp_a & fp_b)
            overlap_ab = shared / len(fp_a)
            overlap_ba = shared / len(fp_b)
            worst = max(overlap_ab, overlap_ba)
            if worst > max_observed:
                max_observed = worst
            if overlap_ab > max_overlap or overlap_ba > max_overlap:
                n_violations += 1

    print(f"\n  VERIFICATION: {n_pairs:,} pairwise comparisons")
    print(f"  Max observed overlap: {max_observed:.1%}")
    if n_violations == 0:
        print(f"  All pairs within threshold — OK")
    else:
        print(f"  WARNING: {n_violations} pairs exceed {max_overlap:.0%} threshold")
        print(f"  (This can happen due to asymmetric overlap measurement)")


# ═══════════════════════════════════════════════════════════════════════
# PRE-INDEXED LEDGER — Faster date-range slicing (2x on repeated queries)
# ═══════════════════════════════════════════════════════════════════════

def prepare_ledger_index(ledger):
    """Sort by date and set a DatetimeIndex for fast .loc[] slicing."""
    ledger = ledger.sort_values('date').copy()
    ledger.index = pd.DatetimeIndex(ledger['date'])
    ledger.index.name = 'date_idx'
    return ledger


def slice_ledger(ledger_indexed, start, end):
    """Slice pre-indexed ledger by date range. Much faster than boolean mask."""
    return ledger_indexed.loc[start:end]


# ═══════════════════════════════════════════════════════════════════════
# VECTORIZED SCORING — 2-3x faster than per-strategy loop
# ═══════════════════════════════════════════════════════════════════════

def score_strategies_simple(ledger, start, end, min_trades=15):
    """
    Score strategies using vectorized aggregation.
    No DSR, no neighborhood stability. Returns ranked DataFrame.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    # Fast slice — uses DatetimeIndex if available, boolean mask otherwise
    if isinstance(ledger.index, pd.DatetimeIndex):
        window = ledger.loc[start_ts:end_ts - pd.Timedelta(microseconds=1)]
    else:
        mask = (ledger['date'] >= start_ts) & (ledger['date'] < end_ts)
        window = ledger.loc[mask]

    if window.empty:
        return pd.DataFrame()

    # ── Vectorized aggregation ───────────────────────────────────────
    pnl = window['net_pnl']
    strat = window['strategy']

    # Core aggregates in one pass
    agg = window.groupby('strategy').agg(
        trades=('net_pnl', 'count'),
        net_profit=('net_pnl', 'sum'),
        description=('description', 'first'),
    )

    # Sharpe — need mean and std of returns
    rets = pnl / INITIAL_CAPITAL
    ret_stats = pd.DataFrame({'strategy': strat, 'ret': rets.values}).groupby('strategy')['ret'].agg(['mean', 'std'])
    agg['sharpe'] = np.sqrt(252) * ret_stats['mean'] / (ret_stats['std'] + 1e-10)

    # Profit factor — gross win / gross loss
    wins = window[pnl > 0].groupby('strategy')['net_pnl'].sum()
    losses = window[pnl < 0].groupby('strategy')['net_pnl'].sum().abs()
    agg['gross_win'] = wins.reindex(agg.index, fill_value=0.0)
    agg['gross_loss'] = losses.reindex(agg.index, fill_value=0.0)
    agg['profit_factor'] = (agg['gross_win'] / (agg['gross_loss'] + 1e-10)).clip(0, 10)

    # Max drawdown — per-strategy cumulative equity
    results_dd = []
    for name, g in window.groupby('strategy'):
        eq = INITIAL_CAPITAL + g['net_pnl'].cumsum()
        rm = eq.expanding().max()
        dd = float(((eq - rm) / rm).min() * 100) if len(eq) > 0 else 0.0
        results_dd.append({'strategy': name, 'max_dd_pct': dd})
    dd_df = pd.DataFrame(results_dd).set_index('strategy')
    agg = agg.join(dd_df)

    agg = agg.reset_index()

    # ── Ranking by NET PROFIT only ───────────────────────────────────
    # (was: composite 40% Sharpe + 25% PF + 20% Profit + 15% Safety)
    # User preference: pure profit ranking, no arbitrary weighting.
    agg['score'] = agg['net_profit'].astype(float)
    agg.loc[agg['trades'] < min_trades, 'score'] = -np.inf

    agg = agg.sort_values('score', ascending=False).reset_index(drop=True)
    agg['rank'] = range(1, len(agg) + 1)
    return agg


# ═══════════════════════════════════════════════════════════════════════
# STANDARD WFO — Simple scoring + plain top-N (no correlation filter)
# ═══════════════════════════════════════════════════════════════════════

def walk_forward_standard(ledger, train_months, test_months, top_n,
                          common_oos_start=None):
    """
    One heatmap cell: roll through time with simple scoring + top-N.
    Uses build_portfolio_equity from master for equity construction.

    When `common_oos_start` is provided, the first OOS step begins at
    exactly that date regardless of train_months — so every cell walks
    through identical OOS dates.
    """
    portfolio_capital = INITIAL_CAPITAL * top_n

    if ledger.empty:
        return _empty_result(portfolio_capital, top_n, train_months, test_months)

    dates = sorted(ledger['date'].unique())
    first_date, last_date = dates[0], dates[-1]
    if common_oos_start is not None:
        current = pd.Timestamp(common_oos_start)
    else:
        current = pd.Timestamp(first_date) + relativedelta(months=train_months)
    last_ts = pd.Timestamp(last_date)

    oos_daily_pnls = []
    train_sharpes = []
    n_trades_total = 0
    n_steps = 0
    n_skipped = 0
    selected_sizes = []
    total_oos_years = 0.0
    steps = []
    oos_start_ts = None
    oos_end_ts = None

    while current < last_ts:
        train_start = current - relativedelta(months=train_months)
        train_end = current
        test_start = current
        test_end = min(current + relativedelta(months=test_months), last_ts)
        if test_end <= test_start:
            break

        min_trades = max(15, 2 * train_months)
        ranked = score_strategies_simple(ledger, train_start, train_end, min_trades)
        if ranked.empty or not np.isfinite(ranked['score']).any():
            n_skipped += 1
            current = test_end
            continue

        # Plain top-N — no correlation filter needed (pool is pre-filtered)
        eligible = ranked[np.isfinite(ranked['score'])]
        selected = eligible.head(top_n)['strategy'].tolist()
        if not selected:
            n_skipped += 1
            current = test_end
            continue
        selected_sizes.append(len(selected))

        # Training Sharpe (for WFE)
        train_port = build_portfolio_equity(
            selected, ledger, train_start, train_end, portfolio_capital)
        train_sharpes.append(train_port['sharpe'])

        # OOS equity
        oos_port = build_portfolio_equity(
            selected, ledger, test_start, test_end, portfolio_capital)
        if len(oos_port['daily_pnl']) > 0:
            oos_daily_pnls.append(oos_port['daily_pnl'])
        n_trades_total += oos_port['n_trades']

        desc_map = dict(zip(ranked['strategy'], ranked['description']))
        oos_trade_mask = (
            (ledger['date'] >= pd.Timestamp(test_start)) &
            (ledger['date'] < pd.Timestamp(test_end)) &
            (ledger['strategy'].isin(selected))
        )
        active_days = int(ledger.loc[oos_trade_mask, 'date'].dt.normalize().nunique())
        step_bdays = len(pd.bdate_range(test_start, test_end - pd.Timedelta(days=1)))
        steps.append({
            'step': n_steps + 1,
            'train_start': train_start, 'train_end': train_end,
            'test_start': test_start, 'test_end': test_end,
            'selected': [(s, desc_map.get(s, '')) for s in selected],
            'n_selected': len(selected),
            'n_trades': oos_port['n_trades'],
            'profit': float(oos_port['net_profit']),
            'active_days': active_days,
            'total_bdays': step_bdays,
        })

        if oos_start_ts is None:
            oos_start_ts = test_start
        oos_end_ts = test_end
        total_oos_years += (test_end - test_start).days / 365.25
        n_steps += 1
        current = test_end

    return _aggregate_results(
        oos_daily_pnls, train_sharpes, portfolio_capital, top_n,
        train_months, test_months, n_trades_total, n_steps, n_skipped,
        selected_sizes, total_oos_years, steps, oos_start_ts, oos_end_ts
    )


# ═══════════════════════════════════════════════════════════════════════
# ENSEMBLE WFO — Consensus voting on single $16K stream
# ═══════════════════════════════════════════════════════════════════════

def walk_forward_ensemble(ledger, train_months, test_months, K=40, threshold=10,
                          common_oos_start=None):
    """
    Ensemble walk-forward: select top-K strategies, only trade on days
    where >= threshold strategies agree. Single $16K equity curve.

    All strategies on the same day produce IDENTICAL trades (verified:
    engine.py line 680 resets current_capital = initial_capital every time),
    so the ensemble is purely a day-selection filter.

    When `common_oos_start` is provided, the first OOS step begins at
    exactly that date regardless of train_months.
    """
    portfolio_capital = INITIAL_CAPITAL  # Single stream, NOT K × $16K

    if ledger.empty:
        return _empty_ensemble_result(portfolio_capital, train_months, test_months, K, threshold)

    dates = sorted(ledger['date'].unique())
    first_date, last_date = dates[0], dates[-1]
    if common_oos_start is not None:
        current = pd.Timestamp(common_oos_start)
    else:
        current = pd.Timestamp(first_date) + relativedelta(months=train_months)
    last_ts = pd.Timestamp(last_date)

    all_consensus_trades = []
    train_sharpes = []
    n_steps = 0
    n_skipped = 0
    total_oos_years = 0.0
    n_consensus_days_total = 0
    n_potential_days_total = 0
    steps = []
    oos_start_ts = None
    oos_end_ts = None

    while current < last_ts:
        train_start = current - relativedelta(months=train_months)
        train_end = current
        test_start = current
        test_end = min(current + relativedelta(months=test_months), last_ts)
        if test_end <= test_start:
            break

        min_trades = max(10, 2 * train_months)
        ranked = score_strategies_simple(ledger, train_start, train_end, min_trades)
        if ranked.empty or not np.isfinite(ranked['score']).any():
            n_skipped += 1
            current = test_end
            continue

        # Select top K voters
        eligible = ranked[np.isfinite(ranked['score'])]
        top_k_names = eligible.head(K)['strategy'].tolist()
        if not top_k_names:
            n_skipped += 1
            current = test_end
            continue

        # Training Sharpe for WFE
        train_port = build_portfolio_equity(
            top_k_names[:5], ledger, train_start, train_end, INITIAL_CAPITAL * 5)
        train_sharpes.append(train_port['sharpe'])

        # Find consensus days in test window
        test_mask = (
            (ledger['date'] >= pd.Timestamp(test_start)) &
            (ledger['date'] < pd.Timestamp(test_end)) &
            (ledger['strategy'].isin(top_k_names))
        )
        test_trades = ledger.loc[test_mask].copy()

        if test_trades.empty:
            n_skipped += 1
            current = test_end
            continue

        # Count strategies trading each day
        test_trades['date_norm'] = test_trades['date'].dt.normalize()
        day_counts = test_trades.groupby('date_norm')['strategy'].nunique()

        # Consensus days: >= threshold strategies agreed to trade
        consensus_days = day_counts[day_counts >= threshold].index
        n_potential = len(day_counts)
        n_consensus = len(consensus_days)
        n_consensus_days_total += n_consensus
        n_potential_days_total += n_potential

        # Take one trade per consensus day (all trades are identical per-share)
        if n_consensus > 0:
            consensus_trades = test_trades[test_trades['date_norm'].isin(consensus_days)]
            one_per_day = consensus_trades.drop_duplicates(subset='date', keep='first')
            all_consensus_trades.append(one_per_day)

        steps.append({
            'step': n_steps + 1,
            'train_start': train_start, 'train_end': train_end,
            'test_start': test_start, 'test_end': test_end,
            'K_actual': len(top_k_names),
            'threshold': threshold,
            'potential_days': n_potential,
            'consensus_days': n_consensus,
            'consensus_rate': n_consensus / max(n_potential, 1),
            'n_trades': n_consensus,
        })

        if oos_start_ts is None:
            oos_start_ts = test_start
        oos_end_ts = test_end
        total_oos_years += (test_end - test_start).days / 365.25
        n_steps += 1
        current = test_end

    # ── Aggregate ensemble equity ────────────────────────────────────
    if all_consensus_trades:
        combined = pd.concat(all_consensus_trades, ignore_index=True)
        combined['date'] = pd.to_datetime(combined['date'])
        grouped = combined.groupby(combined['date'].dt.normalize())['net_pnl'].sum()

        # Build equity on $16K
        if oos_start_ts and oos_end_ts:
            bdays = pd.bdate_range(oos_start_ts, oos_end_ts - pd.Timedelta(days=1))
            daily_pnl = grouped.reindex(bdays, fill_value=0.0)
        else:
            daily_pnl = grouped

        total_profit = float(daily_pnl.sum())
        equity = float(portfolio_capital) + daily_pnl.cumsum()

        returns = daily_pnl / float(portfolio_capital)
        if len(returns) > 1 and returns.std() > 0:
            sharpe = float(np.sqrt(252) * returns.mean() / returns.std())
        else:
            sharpe = 0.0

        running_max = equity.expanding().max()
        drawdown = equity - running_max
        max_dd_dollar = float(drawdown.min())
        with np.errstate(divide='ignore', invalid='ignore'):
            dd_pct_s = drawdown / running_max
        max_dd_pct = float(dd_pct_s.min() * 100) if np.isfinite(dd_pct_s.min()) else 0.0

        # Profit factor at portfolio level (sum up-days / abs(sum down-days))
        gross_w = float(daily_pnl[daily_pnl > 0].sum())
        gross_l = float(abs(daily_pnl[daily_pnl < 0].sum()))
        profit_factor = min((gross_w / gross_l) if gross_l > 0 else 10.0, 10.0)

        n_trades = len(combined)
    else:
        total_profit = 0.0
        sharpe = 0.0
        max_dd_dollar = 0.0
        max_dd_pct = 0.0
        profit_factor = 0.0
        n_trades = 0

    final_equity = portfolio_capital + total_profit
    if total_oos_years > 0 and final_equity > 0:
        cagr = ((final_equity / portfolio_capital) ** (1.0 / total_oos_years) - 1.0) * 100
    else:
        cagr = 0.0

    avg_train_sharpe = float(np.mean(train_sharpes)) if train_sharpes else 0.0
    wfe = (sharpe / avg_train_sharpe * 100) if avg_train_sharpe > WFE_SHARPE_FLOOR else float('nan')

    consensus_rate = n_consensus_days_total / max(n_potential_days_total, 1)

    return {
        'top_n': f'K{K}_T{threshold}',
        'train_months': train_months,
        'test_months': test_months,
        'portfolio_capital': portfolio_capital,
        'profit': total_profit,
        'cagr_pct': cagr,
        'oos_sharpe': sharpe,
        'profit_factor': profit_factor,
        'wfe_sharpe': wfe,
        'train_sharpe_avg': avg_train_sharpe,
        'oos_max_dd_pct': max_dd_pct,
        'total_oos_years': total_oos_years,
        'n_steps': n_steps,
        'n_skipped': n_skipped,
        'n_trades': n_trades,
        'consensus_rate': consensus_rate,
        'consensus_days': n_consensus_days_total,
        'potential_days': n_potential_days_total,
        'roi_pct': (total_profit / portfolio_capital) * 100 if portfolio_capital > 0 else 0.0,
        'steps': steps,
        'oos_start': str(oos_start_ts.date()) if oos_start_ts else '',
        'oos_end': str(oos_end_ts.date()) if oos_end_ts else '',
    }


# ═══════════════════════════════════════════════════════════════════════
# RESULT AGGREGATION HELPERS
# ═══════════════════════════════════════════════════════════════════════

def _empty_result(capital, top_n, tw, te):
    return {
        'top_n': top_n, 'train_months': tw, 'test_months': te,
        'portfolio_capital': capital, 'profit': 0.0, 'cagr_pct': 0.0,
        'oos_sharpe': 0.0, 'profit_factor': 0.0, 'wfe_sharpe': float('nan'),
        'train_sharpe_avg': 0.0, 'oos_max_dd_pct': 0.0,
        'total_oos_years': 0.0, 'n_steps': 0, 'n_skipped': 0,
        'n_trades': 0, 'avg_selected_size': 0.0, 'roi_pct': 0.0,
        'steps': [], 'oos_start': '', 'oos_end': '',
    }


def _empty_ensemble_result(capital, tw, te, K, threshold):
    return {
        'top_n': f'K{K}_T{threshold}', 'train_months': tw, 'test_months': te,
        'portfolio_capital': capital, 'profit': 0.0, 'cagr_pct': 0.0,
        'oos_sharpe': 0.0, 'profit_factor': 0.0, 'wfe_sharpe': float('nan'),
        'train_sharpe_avg': 0.0, 'oos_max_dd_pct': 0.0,
        'total_oos_years': 0.0, 'n_steps': 0, 'n_skipped': 0,
        'n_trades': 0, 'consensus_rate': 0.0, 'consensus_days': 0,
        'potential_days': 0, 'roi_pct': 0.0,
        'steps': [], 'oos_start': '', 'oos_end': '',
    }


def _aggregate_results(oos_daily_pnls, train_sharpes, portfolio_capital,
                       top_n, train_months, test_months, n_trades_total,
                       n_steps, n_skipped, selected_sizes, total_oos_years,
                       steps, oos_start_ts, oos_end_ts):
    """Aggregate OOS metrics from collected daily PnLs."""
    profit_factor = 0.0
    if oos_daily_pnls:
        big = pd.concat(oos_daily_pnls).sort_index()
        big = big[~big.index.duplicated(keep='first')]
        total_oos_profit = float(big.sum())

        returns = big / float(portfolio_capital)
        if len(returns) > 1 and returns.std() > 0:
            oos_sharpe = float(np.sqrt(252) * returns.mean() / returns.std())
        else:
            oos_sharpe = 0.0

        eq = float(portfolio_capital) + big.cumsum()
        running_max = eq.expanding().max()
        drawdown = eq - running_max
        with np.errstate(divide='ignore', invalid='ignore'):
            dd_pct_s = drawdown / running_max
        oos_max_dd_pct = float(dd_pct_s.min() * 100) if np.isfinite(dd_pct_s.min()) else 0.0

        # Portfolio-level profit factor: sum(up-days) / abs(sum(down-days))
        gross_w = float(big[big > 0].sum())
        gross_l = float(abs(big[big < 0].sum()))
        profit_factor = min((gross_w / gross_l) if gross_l > 0 else 10.0, 10.0)
    else:
        total_oos_profit = 0.0
        oos_sharpe = 0.0
        oos_max_dd_pct = 0.0

    final_eq = portfolio_capital + total_oos_profit
    if total_oos_years > 0 and final_eq > 0:
        cagr = ((final_eq / portfolio_capital) ** (1.0 / total_oos_years) - 1.0) * 100
    elif total_oos_years > 0:
        cagr = -100.0
    else:
        cagr = float('nan')

    avg_train_sharpe = float(np.mean(train_sharpes)) if train_sharpes else 0.0
    wfe = (oos_sharpe / avg_train_sharpe * 100) if avg_train_sharpe > WFE_SHARPE_FLOOR else float('nan')

    return {
        'top_n': top_n,
        'train_months': train_months,
        'test_months': test_months,
        'portfolio_capital': portfolio_capital,
        'profit': total_oos_profit,
        'cagr_pct': cagr,
        'oos_sharpe': oos_sharpe,
        'profit_factor': profit_factor,
        'wfe_sharpe': wfe,
        'train_sharpe_avg': avg_train_sharpe,
        'oos_max_dd_pct': oos_max_dd_pct,
        'total_oos_years': total_oos_years,
        'n_steps': n_steps,
        'n_skipped': n_skipped,
        'n_trades': n_trades_total,
        'avg_selected_size': float(np.mean(selected_sizes)) if selected_sizes else 0.0,
        'roi_pct': (total_oos_profit / portfolio_capital) * 100 if portfolio_capital > 0 else 0.0,
        'steps': steps,
        'oos_start': str(oos_start_ts.date()) if oos_start_ts else '',
        'oos_end': str(oos_end_ts.date()) if oos_end_ts else '',
    }


# ═══════════════════════════════════════════════════════════════════════
# VERIFICATION — Confirm trades are identical across strategies
# ═══════════════════════════════════════════════════════════════════════

def verify_trade_identity(ledger, n_samples=10):
    """
    Sample random dates and verify that all strategies trading on the
    same day produce identical net_pnl. This confirms the ensemble
    assumption.
    """
    multi_strat_dates = (
        ledger.groupby(ledger['date'].dt.normalize())['strategy']
        .nunique()
    )
    multi_dates = multi_strat_dates[multi_strat_dates >= 3].index
    if len(multi_dates) == 0:
        print("  No multi-strategy dates to verify")
        return True

    sample = multi_dates[np.random.choice(len(multi_dates),
                         min(n_samples, len(multi_dates)), replace=False)]
    max_diff = 0.0
    for d in sample:
        day_trades = ledger[ledger['date'].dt.normalize() == d]
        pnls = day_trades['net_pnl'].values
        diff = pnls.max() - pnls.min()
        if diff > max_diff:
            max_diff = diff

    if max_diff < 0.01:
        print(f"  VERIFIED: trades on {len(sample)} random dates are identical "
              f"across strategies (max diff: ${max_diff:.2f})")
        return True
    else:
        print(f"  WARNING: max net_pnl difference across strategies: ${max_diff:.2f}")
        return False


# ═══════════════════════════════════════════════════════════════════════
# HEATMAP PRINTING
# ═══════════════════════════════════════════════════════════════════════

def _fmt_money(v):
    if v >= 0:
        return f"${v:,.0f}"
    return f"-${abs(v):,.0f}"


def print_heatmap(results_df, metric, title, fmt_fn=None):
    """Print a Train×Test heatmap for one metric."""
    if fmt_fn is None:
        fmt_fn = _fmt_money

    print(f"\n  {title}")
    trains = sorted(results_df['train_months'].unique())
    tests = sorted(results_df['test_months'].unique())

    header = f"  {'Train':>7s}"
    for te in tests:
        header += f"  {'Test '+str(te)+'m':>10s}"
    header += f"  {'Row Avg':>10s}"
    print(header)
    print("  " + "─" * (8 + 12 * (len(tests) + 1)))

    for tw in trains:
        row = f"  {str(tw)+'m':>7s}"
        vals = []
        for te in tests:
            cell = results_df[(results_df['train_months'] == tw) &
                             (results_df['test_months'] == te)]
            if cell.empty or tw <= te:
                row += f"  {'---':>10s}"
            else:
                v = float(cell[metric].iloc[0])
                row += f"  {fmt_fn(v):>10s}"
                vals.append(v)
        if vals:
            row += f"  {fmt_fn(np.mean(vals)):>10s}"
        else:
            row += f"  {'---':>10s}"
        print(row)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════
# PARALLEL WFO — Run heatmap cells across CPU cores
# ═══════════════════════════════════════════════════════════════════════

# Module-level ledger + common_oos_start reference for parallel workers.
# (Top-of-file `_SHARED_LEDGER` / `_COMMON_OOS_START` declarations are the
# authoritative globals; this block just defines the worker initializer
# that sets them.)


def _init_worker(ledger_pkl_bytes, common_oos_start=None):
    """Initializer for worker processes — deserialize the shared ledger
    and broadcast the common OOS start date (if any)."""
    global _SHARED_LEDGER, _COMMON_OOS_START
    import pickle as _pkl
    _SHARED_LEDGER = _pkl.loads(ledger_pkl_bytes)
    _COMMON_OOS_START = common_oos_start


def _run_std_cell(args):
    """Worker function for one standard WFO cell."""
    tw, te, tn = args
    return walk_forward_standard(_SHARED_LEDGER, tw, te, tn,
                                 common_oos_start=_COMMON_OOS_START)


def _run_ens_cell(args):
    """Worker function for one ensemble WFO cell."""
    tw, te, K, threshold = args
    return walk_forward_ensemble(_SHARED_LEDGER, tw, te, K=K, threshold=threshold,
                                 common_oos_start=_COMMON_OOS_START)


def run_parallel_standard(ledger, train_windows, test_windows, top_ns, n_workers,
                          common_oos_start=None):
    """Run all standard WFO cells in parallel across CPU cores."""
    cells = [(tw, te, tn)
             for tn in top_ns for tw in train_windows for te in test_windows
             if tw > te]

    if n_workers <= 1 or len(cells) <= 2:
        # Sequential fallback
        results = []
        for c in cells:
            results.append(_run_std_cell_seq(ledger, c,
                                             common_oos_start=common_oos_start))
        return results

    # Serialize ledger once for all workers
    import pickle as _pkl
    ledger_bytes = _pkl.dumps(ledger)

    print(f"  Parallel: {len(cells)} cells across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_init_worker,
                             initargs=(ledger_bytes, common_oos_start)) as pool:
        results = list(pool.map(_run_std_cell, cells, chunksize=2))
    return results


def _run_std_cell_seq(ledger, args, common_oos_start=None):
    """Sequential fallback for standard cell."""
    tw, te, tn = args
    return walk_forward_standard(ledger, tw, te, tn,
                                 common_oos_start=common_oos_start)


def run_parallel_ensemble(ledger, train_windows, test_windows, Ks, thresholds, n_workers,
                          common_oos_start=None):
    """Run all ensemble WFO cells in parallel — multiple K values × thresholds."""
    cells = [(tw, te, K, thr)
             for K in Ks
             for thr in thresholds
             if thr <= K  # skip thresholds > K (impossible consensus)
             for tw in train_windows
             for te in test_windows
             if tw > te]

    if n_workers <= 1 or len(cells) <= 2:
        results = []
        for c in cells:
            tw, te, K_, thr = c
            results.append(walk_forward_ensemble(ledger, tw, te, K=K_, threshold=thr,
                                                 common_oos_start=common_oos_start))
        return results

    import pickle as _pkl
    ledger_bytes = _pkl.dumps(ledger)

    print(f"  Parallel: {len(cells)} cells across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_init_worker,
                             initargs=(ledger_bytes, common_oos_start)) as pool:
        results = list(pool.map(_run_ens_cell, cells, chunksize=2))
    return results


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 100)
    print("  WFO v2 — THREE IMPROVEMENTS + SPEED OPTIMIZATIONS")
    print("  1. Pre-filter: 5000+ → ~500 structurally unique strategies")
    print("  2. Independent signals: ~100 new strategies (VIX premium, autocorrelation, etc.)")
    print("  3. Ensemble: consensus voting on single $16K stream")
    print("  Speed: Numba JIT golden run + parallel WFO cells + vectorized scoring")
    print(f"  Workers: {N_WORKERS} CPU cores")
    print("=" * 100)

    # ── Phase 1: Load & Enrich Data ──────────────────────────────────
    print("\nPhase 1: Loading data...")
    df = load_and_prepare_data()
    print(f"  {len(df)} days, {df.Date.min().date()} to {df.Date.max().date()}")

    print("\nEnriching DataFrame (core-strategy indicators)...")
    df = enrich_dataframe(df)

    print("\nAdding independent signals...")
    df = enrich_independent(df)

    print("\nDownloading cross-asset data (TLT, GLD)...")
    df = enrich_cross_asset(df)

    print("\nAttaching ex-dividend flags...")
    df = attach_ex_dividend_flag(df)

    # ── Phase 2: Build All Strategies ────────────────────────────────
    print("\nPhase 2: Building strategies...")
    strats_core = build_core()
    strats_indep = build_independent()
    all_strategies = strats_core + strats_indep
    print(f"  Total: {len(all_strategies)} strategies "
          f"({len(strats_core)} core + {len(strats_indep)} independent)")

    script_dir = Path(os.path.abspath(__file__)).parent
    rd = script_dir / "results"
    rd.mkdir(exist_ok=True)

    # ── Phase 3: FAST Golden Run (Numba JIT, cached) ─────────────────
    print("\nPhase 3: Fast Golden Run (Numba JIT + compute-once-filter-many)...")
    ledger = fast_golden_run(df, all_strategies, rd, cache_prefix=CACHE_PREFIX)

    if ledger.empty:
        print("  ERROR: Empty ledger. Aborting.")
        return

    # Buy & Hold benchmark
    bh = compute_buy_hold(df[['Date', 'Close']],
                          ledger['date'].min(), ledger['date'].max(),
                          INITIAL_CAPITAL)

    # ── Phase 4: Pre-Filter ──────────────────────────────────────────
    print("\nPhase 4: Pre-filtering strategies...")
    kept_names = greedy_dedup(ledger, max_overlap=PREFILTER_OVERLAP,
                              min_trades=PREFILTER_MIN_TRADES)

    if len(kept_names) < 20:
        print(f"  WARNING: Only {len(kept_names)} strategies survived. "
              f"Relaxing overlap to 0.65...")
        kept_names = greedy_dedup(ledger, max_overlap=0.65,
                                  min_trades=PREFILTER_MIN_TRADES)

    verify_prefilter(ledger, kept_names, PREFILTER_OVERLAP)
    ledger_filtered = filter_ledger(ledger, kept_names)

    n_filtered = ledger_filtered['strategy'].nunique()
    print(f"\n  Filtered ledger: {len(ledger_filtered):,} trades across {n_filtered} strategies")

    # Pre-index for fast date slicing in WFO
    print("  Pre-indexing ledger by date...")
    ledger_filtered = prepare_ledger_index(ledger_filtered)

    # ── Verification ─────────────────────────────────────────────────
    print("\nVerification: trade identity check...")
    verify_trade_identity(ledger_filtered)

    # ── Common-overlap OOS start ─────────────────────────────────────
    # All cells begin their first OOS step at this date so they all walk
    # through identical OOS dates (Option 2 fair-comparison mode).
    common_oos_start = None
    if COMMON_OOS_OVERLAP:
        ledger_first_date = pd.Timestamp(ledger_filtered.index.min())
        common_oos_start = ledger_first_date + relativedelta(
            months=max(TRAIN_WINDOWS))
        print(f"\n  COMMON-OVERLAP MODE: every cell's first OOS step begins at "
              f"{common_oos_start.date()} (= ledger_first_date + "
              f"{max(TRAIN_WINDOWS)}mo).")

    # ── Phase 5: PARALLEL Standard WFO on Pre-Filtered Pool ──────────
    print(f"\n{'='*100}")
    print(f"  Phase 5: PARALLEL STANDARD WFO — {N_WORKERS} cores")
    print(f"  Train: {TRAIN_WINDOWS} | Test: {TEST_WINDOWS} | Top: {TOP_NS}")
    total_std_cells = sum(1 for tw in TRAIN_WINDOWS for te in TEST_WINDOWS
                          for tn in TOP_NS if tw > te)
    print(f"  {total_std_cells} cells to compute")
    print(f"{'='*100}")

    t0 = datetime.now()
    std_results = run_parallel_standard(
        ledger_filtered, TRAIN_WINDOWS, TEST_WINDOWS, TOP_NS, N_WORKERS,
        common_oos_start=common_oos_start)
    std_elapsed = (datetime.now() - t0).total_seconds()
    print(f"  Standard WFO: {len(std_results)} cells in {std_elapsed:.1f}s "
          f"({len(std_results)/max(std_elapsed,0.1):.1f} cells/sec)")

    # Print inline heatmaps
    for top_n in TOP_NS:
        sub_results = [r for r in std_results if r.get('top_n') == top_n]
        print(f"\n  ── Top {top_n} (${INITIAL_CAPITAL * top_n:,}) ──")
        for tw in TRAIN_WINDOWS:
            row_str = f"    Train {tw:2d}m:"
            for te in TEST_WINDOWS:
                if tw <= te:
                    row_str += f"  {'---':>8s}"
                    continue
                cell = [r for r in sub_results
                        if r['train_months'] == tw and r['test_months'] == te]
                if cell:
                    row_str += f"  {_fmt_money(cell[0]['profit']):>8s}"
                else:
                    row_str += f"  {'ERR':>8s}"
            print(row_str)

    std_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'steps'} for r in std_results])

    # ── Phase 6: PARALLEL Ensemble WFO — Multiple K values ────────────
    print(f"\n{'='*100}")
    print(f"  Phase 6: PARALLEL ENSEMBLE WFO — {N_WORKERS} cores")
    print(f"  K values: {ENSEMBLE_KS}  (spread apart to avoid overfitting)")
    print(f"  Thresholds: {ENSEMBLE_THRESHOLDS}  (thresholds > K auto-skipped)")
    total_ens_cells = sum(1 for K in ENSEMBLE_KS for thr in ENSEMBLE_THRESHOLDS
                          if thr <= K
                          for tw in TRAIN_WINDOWS for te in TEST_WINDOWS if tw > te)
    print(f"  {total_ens_cells} cells to compute")
    print(f"{'='*100}")

    t0 = datetime.now()
    ens_results = run_parallel_ensemble(
        ledger_filtered, TRAIN_WINDOWS, TEST_WINDOWS,
        ENSEMBLE_KS, ENSEMBLE_THRESHOLDS, N_WORKERS,
        common_oos_start=common_oos_start)
    ens_elapsed = (datetime.now() - t0).total_seconds()
    print(f"  Ensemble WFO: {len(ens_results)} cells in {ens_elapsed:.1f}s "
          f"({len(ens_results)/max(ens_elapsed,0.1):.1f} cells/sec)")

    ens_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'steps'} for r in ens_results])

    # ── Phase 7: Comparison ──────────────────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 7: RESULTS COMPARISON")
    print(f"{'='*100}")

    # ── 7a. Standard WFO summary ─────────────────────────────────────
    print(f"\n  {'─'*90}")
    print(f"  STANDARD WFO (Pre-Filtered Pool, Simple Scoring)")
    print(f"  {'─'*90}")
    for tn in TOP_NS:
        sub = std_df[std_df['top_n'] == tn]
        profitable = (sub['profit'] > 0).sum()
        n_cells = len(sub)
        robust = (sub['wfe_sharpe'] > 50).sum() if 'wfe_sharpe' in sub.columns else 0
        avg_pf = sub['profit_factor'].mean() if 'profit_factor' in sub.columns else 0
        print(f"  Top {tn:2d} (${INITIAL_CAPITAL*tn:>7,}): "
              f"{profitable}/{n_cells} profitable | "
              f"{robust}/{n_cells} robust (WFE>50%) | "
              f"Net {_fmt_money(sub['profit'].mean())} | "
              f"Sharpe {sub['oos_sharpe'].mean():.2f} | "
              f"PF {avg_pf:.2f} | "
              f"DD {sub['oos_max_dd_pct'].mean():.1f}% | "
              f"Best {_fmt_money(sub['profit'].max())}")
        print_heatmap(sub, 'profit', f'Profit ($) — Top {tn}')

    # ── 7b. Ensemble WFO — Per-K breakdown ───────────────────────────
    # For each K: show threshold sweep, best threshold, and heatmap
    best_per_k = {}  # K -> (best_threshold, avg_profit, avg_sharpe)

    for K in ENSEMBLE_KS:
        print(f"\n  {'─'*90}")
        print(f"  ENSEMBLE WFO — K={K} voters, $16K single stream")
        print(f"  {'─'*90}")

        valid_thresholds = [t for t in ENSEMBLE_THRESHOLDS if t <= K]
        k_best_profit = -1e9
        k_best_thr = None
        k_best_sharpe = 0.0

        for thr in valid_thresholds:
            tag = f'K{K}_T{thr}'
            sub = ens_df[ens_df['top_n'] == tag] if not ens_df.empty else pd.DataFrame()
            if sub.empty:
                continue
            profitable = (sub['profit'] > 0).sum()
            n_cells = len(sub)
            avg_profit = sub['profit'].mean()
            avg_sharpe = sub['oos_sharpe'].mean()
            avg_pf = sub['profit_factor'].mean() if 'profit_factor' in sub.columns else 0
            avg_dd = sub['oos_max_dd_pct'].mean()
            avg_rate = sub['consensus_rate'].mean() if 'consensus_rate' in sub.columns else 0
            print(f"  Threshold {thr:2d} ({thr}/{K}): "
                  f"{profitable}/{n_cells} profitable | "
                  f"Net {_fmt_money(avg_profit)} | "
                  f"Sharpe {avg_sharpe:5.2f} | "
                  f"PF {avg_pf:4.2f} | "
                  f"DD {avg_dd:5.1f}% | "
                  f"Best {_fmt_money(sub['profit'].max())} | "
                  f"Cons {avg_rate:.0%}")

            # Rank by Net Profit only
            if avg_profit > k_best_profit:
                k_best_profit = avg_profit
                k_best_thr = thr
                k_best_sharpe = avg_sharpe

        if k_best_thr is not None:
            best_per_k[K] = (k_best_thr, k_best_profit, k_best_sharpe)
            print(f"\n  BEST for K={K} (by Net Profit): Threshold {k_best_thr} "
                  f"(Net {_fmt_money(k_best_profit)}, "
                  f"Sharpe {k_best_sharpe:.2f})")

            # Heatmap for best threshold of this K
            tag = f'K{K}_T{k_best_thr}'
            best_sub = ens_df[ens_df['top_n'] == tag] if not ens_df.empty else pd.DataFrame()
            if not best_sub.empty:
                print_heatmap(best_sub, 'profit',
                              f'Ensemble Profit ($) — K={K}, Threshold={k_best_thr}')
                print_heatmap(best_sub, 'oos_sharpe',
                              f'Ensemble Sharpe — K={K}, Threshold={k_best_thr}',
                              fmt_fn=lambda v: f"{v:.2f}")

    # ── 7c. Cross-K Comparison Table (sorted by Net Profit) ──────────
    if best_per_k:
        print(f"\n  {'═'*100}")
        print(f"  ENSEMBLE CROSS-K COMPARISON (best threshold per K, sorted by Net Profit)")
        print(f"  {'═'*100}")
        print(f"  {'K':>4s} {'Best T':>7s} {'T/K':>6s} {'Net Profit':>11s} "
              f"{'Best Cell':>11s} {'Sharpe':>8s} {'PF':>6s} "
              f"{'Max DD':>8s} {'Profitable':>11s} {'Consensus':>10s}")
        print(f"  {'─'*100}")

        # Collect rows for sorting
        k_rows = []
        for K in ENSEMBLE_KS:
            if K not in best_per_k:
                continue
            thr, avg_p, avg_sh = best_per_k[K]
            tag = f'K{K}_T{thr}'
            sub = ens_df[ens_df['top_n'] == tag] if not ens_df.empty else pd.DataFrame()
            if sub.empty:
                continue
            k_rows.append({
                'K': K,
                'thr': thr,
                'avg_profit': sub['profit'].mean(),
                'best_cell': sub['profit'].max(),
                'avg_sharpe': sub['oos_sharpe'].mean(),
                'avg_pf': sub['profit_factor'].mean() if 'profit_factor' in sub.columns else 0,
                'avg_dd': sub['oos_max_dd_pct'].mean(),
                'n_prof': (sub['profit'] > 0).sum(),
                'n_cells': len(sub),
                'avg_rate': sub['consensus_rate'].mean() if 'consensus_rate' in sub.columns else 0,
            })

        # Sort by Net Profit descending
        k_rows.sort(key=lambda r: r['avg_profit'], reverse=True)

        for r in k_rows:
            print(f"  {r['K']:4d} {r['thr']:7d} {r['thr']/r['K']:6.0%} "
                  f"{_fmt_money(r['avg_profit']):>11s} "
                  f"{_fmt_money(r['best_cell']):>11s} "
                  f"{r['avg_sharpe']:>8.2f} {r['avg_pf']:>6.2f} "
                  f"{r['avg_dd']:>7.1f}% "
                  f"{r['n_prof']}/{r['n_cells']:>7} "
                  f"{r['avg_rate']:>10.0%}")

        # Identify overall best K (by profit)
        if k_rows:
            best = k_rows[0]
            print(f"\n  OVERALL BEST (by Net Profit): K={best['K']}, Threshold={best['thr']} "
                  f"| Net ${best['avg_profit']:,.0f} | Sharpe {best['avg_sharpe']:.2f} | "
                  f"PF {best['avg_pf']:.2f} | DD {best['avg_dd']:.1f}%")

    # ── 7d. Grand Comparison Table (sorted by Net Profit) ────────────
    print(f"\n  {'═'*100}")
    print(f"  GRAND COMPARISON — All Approaches (sorted by Net Profit)")
    print(f"  {'═'*100}")
    print(f"  {'Approach':<32s} {'Net Profit':>11s} {'Best Cell':>11s} "
          f"{'Sharpe':>8s} {'PF':>6s} {'Max DD':>8s} {'Capital':>10s}")
    print(f"  {'─'*100}")

    # Assemble all rows first, then sort by Net Profit
    grand_rows = []

    for tn in TOP_NS:
        sub = std_df[std_df['top_n'] == tn]
        if not sub.empty:
            grand_rows.append({
                'label': f'Prefiltered Top {tn}',
                'avg_profit': sub['profit'].mean(),
                'best_cell': sub['profit'].max(),
                'sharpe': sub['oos_sharpe'].mean(),
                'pf': sub['profit_factor'].mean() if 'profit_factor' in sub.columns else 0,
                'dd': sub['oos_max_dd_pct'].mean(),
                'capital': INITIAL_CAPITAL * tn,
            })

    for K in ENSEMBLE_KS:
        if K not in best_per_k:
            continue
        thr, avg_p, avg_sh = best_per_k[K]
        tag = f'K{K}_T{thr}'
        sub = ens_df[ens_df['top_n'] == tag] if not ens_df.empty else pd.DataFrame()
        if not sub.empty:
            grand_rows.append({
                'label': f'Ensemble K={K} T={thr}',
                'avg_profit': sub['profit'].mean(),
                'best_cell': sub['profit'].max(),
                'sharpe': sub['oos_sharpe'].mean(),
                'pf': sub['profit_factor'].mean() if 'profit_factor' in sub.columns else 0,
                'dd': sub['oos_max_dd_pct'].mean(),
                'capital': INITIAL_CAPITAL,
            })

    # Sort by Net Profit descending
    grand_rows.sort(key=lambda r: r['avg_profit'], reverse=True)

    for r in grand_rows:
        print(f"  {r['label']:<32s} "
              f"{_fmt_money(r['avg_profit']):>11s} "
              f"{_fmt_money(r['best_cell']):>11s} "
              f"{r['sharpe']:>8.2f} "
              f"{r['pf']:>6.2f} "
              f"{r['dd']:>7.1f}% "
              f"${r['capital']:>9,}")

    # B&H always last for reference
    print(f"  {'─'*100}")
    print(f"  {'B&H SPY ($16K)':<32s} "
          f"{_fmt_money(bh['net']):>11s} "
          f"{'---':>11s} "
          f"{'---':>8s} "
          f"{'---':>6s} "
          f"{'---':>8s} "
          f"${INITIAL_CAPITAL:>9,}")

    # ── Save Results ─────────────────────────────────────────────────
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    tag = "_common" if common_oos_start is not None else ""
    csv_std = rd / f"wfo_standard{tag}_{ts}.csv"
    std_df.to_csv(csv_std, index=False)
    print(f"\n  CSV (Standard): {csv_std.name}")

    csv_ens = rd / f"wfo_ensemble{tag}_{ts}.csv"
    ens_df.to_csv(csv_ens, index=False)
    print(f"  CSV (Ensemble): {csv_ens.name}")

    print(f"\n{'='*100}")
    print(f"  DONE — Pre-filtered {len(all_strategies)} → {n_filtered} strategies")
    print(f"  Standard WFO: {len(std_results)} cells | Ensemble WFO: {len(ens_results)} cells")
    print(f"  Speed: Golden run {std_elapsed + ens_elapsed:.0f}s total WFO time")
    print(f"{'='*100}")

    return std_df, ens_df


if __name__ == "__main__":
    main()
