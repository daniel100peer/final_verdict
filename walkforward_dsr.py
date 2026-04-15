"""
═══════════════════════════════════════════════════════════════════════════
  walkforward_dsr.py — DSR-Scoring Walk-Forward Engine
═══════════════════════════════════════════════════════════════════════════

  Walk-forward runner using Deflated Sharpe Ratio (López de Prado 2014)
  + parameter-neighborhood stability scoring. The companion `walkforward.py`
  uses a simpler pure-Net-Profit ranking on a pre-filtered pool — use this
  one when you want the heavier statistical machinery for comparison.

  Key upgrades over the predecessor walk-forward runner:

  Phase 1 — Portfolio Capital & Aggregate Metrics
    • PORTFOLIO_CAPITAL = INITIAL_CAPITAL × top_n (e.g. $80k for Top 5)
    • Continuous business-day OOS equity curve built from the selected
      strategies' trade logs (capital-consistent Sharpe & max DD).
    • Buy & Hold benchmark re-based to PORTFOLIO_CAPITAL for fair
      comparison per portfolio size.
    • If the correlation filter selects fewer than top_n strategies,
      the missing sleeves sit in cash at 0% — penalises lack of
      diverse opportunities without breaking the math.

  Phase 2 — Multi-Metric Heatmaps
    • Absolute OOS Net Profit ($)  — retained
    • OOS CAGR (%)                 — time-normalised
    • OOS Portfolio Sharpe         — true risk-adjusted return
    • Walk-Forward Efficiency (%)  — Sharpe-ratio based,
      NaN when Train Sharpe ≤ 0.1 (no meaningful baseline).

  Phase 3 — Scoring Math & Bias Removal
    • Ex-dividend days are filtered at backtest time (engine.backtest_strategy
      receives skip_ex_dividend=True; ex-div dates are pulled from yfinance
      and cached to data/spy_ex_dividends.csv).
    • Composite score uses robust percentile ranking (.rank(pct=True)).
    • Score formula reduces to Sharpe (60%) + inverted Max DD (40%) —
      multicollinearity with net profit / profit factor eliminated.
    • Minimum-trade threshold is dynamic: max(15, 2 × train_months).
      Strategies below threshold are assigned -inf and cannot be picked.

  Phase 4 — Correlation Filter
    • select_uncorrelated() walks the training-ranked list greedily;
    • Asymmetric overlap = shared_trade_days / candidate_trade_days;
    • A candidate is discarded if its overlap with ANY already-selected
      strategy exceeds 60%. Candidate pool = top 100. If the pool
      exhausts before top_n is reached, fewer strategies are returned —
      correlation rules are never relaxed to fill the quota.

  Phase 5 — Statistical Robustness (DSR + Neighborhood)
    • Deflated Sharpe Ratio (López de Prado 2014): adjusts each
      strategy's raw Sharpe for the number of strategies tested AND
      that strategy's own sample size, skewness, and kurtosis.
      Strategies that look good only because they're the luckiest
      out of N trials get pushed down; strategies with more trades
      and cleaner distributions are rewarded.
    • Parameter Neighborhood Stability: groups strategies by their
      conceptual structure (same thesis + same indicators, different
      thresholds). An isolated peak — one threshold works but its
      neighbours fail — gets its DSR halved. A real edge should be
      smooth across nearby parameters.
═══════════════════════════════════════════════════════════════════════════
"""

import sys, os, glob, pickle, math, re
from pathlib import Path
from datetime import datetime
from dateutil.relativedelta import relativedelta
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(os.path.abspath(__file__)).parent))
from engine import (load_and_prepare_data, backtest_strategy,
                    calculate_kpis, INITIAL_CAPITAL,
                    attach_ex_dividend_flag, calc_commission)


# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

TRAIN_WINDOWS        = [6, 9, 12, 15, 18, 24]   # months
TEST_WINDOWS         = [1, 2, 3, 6]             # months
TOP_NS               = [3, 5, 10, 30]           # portfolio sizes
OVERLAP_THRESHOLD    = 0.60                     # Phase 4 correlation cutoff
CANDIDATE_POOL_DEPTH = 100                      # scan depth for correlation filter
WFE_SHARPE_FLOOR     = 0.1                      # below → WFE is NaN
USE_CORRELATION_FILTER = True                   # Phase 4 on/off — nocorr wrapper flips this

# Phase 5 — Statistical robustness (DSR + Neighborhood)
USE_DSR              = True                     # Deflated Sharpe Ratio (López de Prado 2014)
USE_NEIGHBORHOOD     = True                     # Parameter-neighborhood stability test
NBHOOD_MAD_MULT      = 3.0                      # MAD multiplier for isolated-peak detection
NBHOOD_PENALTY        = 0.50                     # DSR haircut for isolated peaks
NBHOOD_MIN_GROUP     = 3                        # min group size to run the test
EULER_GAMMA          = 0.5772156649015329        # Euler–Mascheroni constant


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1: GOLDEN RUN — Backtest every strategy once, cache as pickle
# ═══════════════════════════════════════════════════════════════════════

def golden_run(df, strategies, cache_dir):
    """Backtest all strategies on full data. Returns trade-level DataFrame.

    Uses skip_ex_dividend=True so the ledger is already bias-free.
    Cache files are named golden_dsr_*.pkl to avoid colliding with the
    main walkforward.py runner's golden_*.pkl caches.
    """

    pkl_files = sorted(glob.glob(str(cache_dir / "golden_dsr_*.pkl")))
    if pkl_files:
        latest = pkl_files[-1]
        print(f"  Found cached ledger: {os.path.basename(latest)}")
        ledger = pd.read_pickle(latest)
        n_strats = ledger['strategy'].nunique()
        print(f"  Loaded {len(ledger):,} trades across {n_strats} strategies")
        if n_strats >= len(strategies) * 0.95:
            return ledger
        print(f"  Cache has {n_strats} strategies but need {len(strategies)} — rebuilding...")

    print(f"\n  GOLDEN RUN: backtesting {len(strategies)} strategies (skip_ex_dividend=True)...")
    print(f"  (First run only; results are cached for future runs.)")

    all_trades = []
    t0 = datetime.now()

    for si, strat in enumerate(strategies):
        trades = backtest_strategy(df, strat['fn'], skip_ex_dividend=True)
        sname = strat['name']
        sdesc = strat.get('desc', '')
        for t in trades:
            t['strategy'] = sname
            t['description'] = sdesc
        all_trades.extend(trades)

        if (si + 1) % 500 == 0:
            elapsed = (datetime.now() - t0).total_seconds()
            rate = (si + 1) / elapsed
            eta = (len(strategies) - si - 1) / rate
            print(f"    [{si+1:5d}/{len(strategies)}] "
                  f"{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining "
                  f"({rate:.0f} strats/sec)")

    ledger = pd.DataFrame(all_trades)
    if len(ledger) > 0:
        ledger['date'] = pd.to_datetime(ledger['date'])

    elapsed = (datetime.now() - t0).total_seconds()
    n_strats = ledger['strategy'].nunique() if len(ledger) > 0 else 0
    print(f"  Golden Run complete: {len(ledger):,} trades across {n_strats} strategies "
          f"in {elapsed:.0f}s")

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    pkl_path = cache_dir / f"golden_dsr_{ts}.pkl"
    ledger.to_pickle(pkl_path)
    print(f"  Cached: {pkl_path.name}")

    return ledger


# ═══════════════════════════════════════════════════════════════════════
# PORTFOLIO EQUITY — Continuous business-day PnL curve
# ═══════════════════════════════════════════════════════════════════════

def _empty_portfolio_dict():
    return {
        'equity': pd.Series(dtype=float),
        'daily_pnl': pd.Series(dtype=float),
        'net_profit': 0.0,
        'sharpe': 0.0,
        'max_dd_dollar': 0.0,
        'max_dd_pct': 0.0,
        'n_days': 0,
        'n_trades': 0,
    }


def build_portfolio_equity(selected_strategies, ledger, start, end, portfolio_capital):
    """
    Build a continuous business-day-indexed portfolio equity curve.

    No-trade days are $0 PnL (capital parked in cash). Daily return is
    daily_pnl / portfolio_capital — Sharpe is annualised with sqrt(252).
    Max drawdown is computed from the actual equity curve (not averaged
    across individual-strategy drawdowns, which hides joint losses).
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    # Business-day calendar (excludes weekends; a handful of holiday
    # slippage is immaterial for 252-day annualisation).
    last_bday = end_ts - pd.Timedelta(days=1)
    if last_bday < start_ts:
        return _empty_portfolio_dict()
    bdays = pd.bdate_range(start=start_ts, end=last_bday)
    if len(bdays) == 0:
        return _empty_portfolio_dict()

    if not selected_strategies:
        # Empty portfolio — flat equity, cash at 0%
        daily_pnl = pd.Series(0.0, index=bdays)
        equity = pd.Series(float(portfolio_capital), index=bdays)
        return {
            'equity': equity,
            'daily_pnl': daily_pnl,
            'net_profit': 0.0,
            'sharpe': 0.0,
            'max_dd_dollar': 0.0,
            'max_dd_pct': 0.0,
            'n_days': len(bdays),
            'n_trades': 0,
        }

    mask = (
        (ledger['date'] >= start_ts) &
        (ledger['date'] < end_ts) &
        (ledger['strategy'].isin(selected_strategies))
    )
    trades = ledger.loc[mask, ['date', 'net_pnl']]
    n_trades = len(trades)

    if n_trades == 0:
        daily_pnl = pd.Series(0.0, index=bdays)
        equity = pd.Series(float(portfolio_capital), index=bdays)
        return {
            'equity': equity,
            'daily_pnl': daily_pnl,
            'net_profit': 0.0,
            'sharpe': 0.0,
            'max_dd_dollar': 0.0,
            'max_dd_pct': 0.0,
            'n_days': len(bdays),
            'n_trades': 0,
        }

    # Group same-day PnL across the selected strategies
    grouped = trades.groupby(trades['date'].dt.normalize())['net_pnl'].sum()
    daily_pnl = grouped.reindex(bdays, fill_value=0.0)

    equity = float(portfolio_capital) + daily_pnl.cumsum()
    net_profit = float(daily_pnl.sum())

    # Daily returns (simple return on fixed capital base)
    daily_returns = daily_pnl / float(portfolio_capital)
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = float(np.sqrt(252) * daily_returns.mean() / daily_returns.std())
    else:
        sharpe = 0.0

    running_max = equity.expanding().max()
    drawdown = equity - running_max
    dd_dollar = float(drawdown.min())
    with np.errstate(divide='ignore', invalid='ignore'):
        dd_pct_series = drawdown / running_max
    dd_pct = float(dd_pct_series.min() * 100) if np.isfinite(dd_pct_series.min()) else 0.0

    return {
        'equity': equity,
        'daily_pnl': daily_pnl,
        'net_profit': net_profit,
        'sharpe': sharpe,
        'max_dd_dollar': dd_dollar,
        'max_dd_pct': dd_pct,
        'n_days': len(bdays),
        'n_trades': n_trades,
    }


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5 HELPERS — Deflated Sharpe Ratio + Neighborhood Stability
# ═══════════════════════════════════════════════════════════════════════

def _norm_cdf(x):
    """Standard normal CDF via the error function (no scipy needed)."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _expected_max_sr(n_strategies):
    """
    Expected maximum Sharpe ratio from N independent strategies under
    the null hypothesis (all strategies have true SR = 0).
    Formula: López de Prado, "The Deflated Sharpe Ratio" (2014).
    """
    if n_strategies <= 1:
        return 0.0
    ln_n = math.log(n_strategies)
    return (math.sqrt(2 * ln_n) * (1.0 - EULER_GAMMA / ln_n) +
            EULER_GAMMA / math.sqrt(2 * ln_n))


def _deflated_sharpe(sr_raw, n_trades, skew, kurt_raw, n_strategies):
    """
    Per-strategy Deflated Sharpe Ratio (López de Prado 2014).

    Returns a probability in [0, 1] that the observed (non-annualised)
    Sharpe exceeds the noise floor created by testing n_strategies
    alternatives.

    Pipeline:
      1. Compute the standard error of the Sharpe estimator (Lo 2002),
         incorporating skewness and kurtosis (non-normal returns).
      2. Convert the observed SR to a Z-score: z = SR / SE.
      3. Subtract the expected maximum Z from N independent null trials
         (Gumbel approximation): z_deflated = z - E[max(Z | N)].
      4. Return Φ(z_deflated) — the probability that the deflated
         Z-score is positive (= the strategy has a real edge after
         accounting for data-mining).

    Strategies with more trades → tighter SE → higher Z → survive the
    deflation more easily. Strategies with fat tails / skew → wider SE
    → Z is diluted → correctly penalised.
    """
    if n_trades < 5 or sr_raw <= 0 or n_strategies < 1:
        return 0.0

    T = n_trades
    excess_kurt = kurt_raw - 3.0
    var_sr = (1.0
              - skew * sr_raw
              + (excess_kurt / 4.0) * sr_raw ** 2) / max(T - 1, 1)
    # The higher-order terms can drive var_sr negative for extreme SR
    # with platykurtic distributions. Floor at the normal approximation.
    var_sr = max(var_sr, 1.0 / max(T - 1, 1))
    se_sr = math.sqrt(var_sr)

    z_observed = sr_raw / se_sr
    z_max_null = _expected_max_sr(n_strategies)
    z_deflated = z_observed - z_max_null
    return _norm_cdf(z_deflated)


def _concept_key(desc):
    """
    Strip threshold values from a strategy description to get a
    'concept key'. Strategies sharing the same concept key are
    parameter neighbors — same thesis, same indicators, different
    thresholds.

    Only digits that immediately follow comparison operators
    (<, >, >=, <=, =) are stripped; digits embedded in indicator names
    (RSI2, SMA200, DaysDown5) are preserved.

    Examples:
      '[A] P>SMA200 + RSI<25'  → '[A] P>SMA200 + RSI<#'
      '[A] P>SMA200 + RSI<35'  → '[A] P>SMA200 + RSI<#'   (same group)
      '[B] VIX>25 + RSI2<10'   → '[B] VIX># + RSI2<#'
      'Red>=3d'                → 'Red>=#d'
      'SmallGap(0.4-0.7)'     → 'SmallGap(#)'
    """
    key = re.sub(r'([<>=]+)\s*-?\d+\.?\d*%?', r'\1#', str(desc))
    key = re.sub(r'\(\d+\.?\d*-\d+\.?\d*\)', '(#)', key)
    return key


# ═══════════════════════════════════════════════════════════════════════
# SCORING — DSR + Neighborhood Stability + percentile ranking
# ═══════════════════════════════════════════════════════════════════════

def score_strategies(ledger, start, end, min_trades):
    """
    Score all strategies on a date window.

    Pipeline (when all flags are True):
      1. Aggregate per-strategy KPIs (Sharpe, DD, skew, kurtosis).
      2. Compute Deflated Sharpe Ratio (DSR) — adjusts each strategy's
         Sharpe for the number of strategies tested AND that strategy's
         own sample size / distribution shape. Range [0, 1].
      3. Detect parameter-neighborhood outliers — strategies whose raw
         Sharpe is an isolated peak vs neighbours with the same
         conceptual structure. Penalise their DSR by NBHOOD_PENALTY.
      4. Final score = 0.60 × percentile(DSR) + 0.40 × percentile(DD).
         Strategies below min_trades → score = -inf.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (ledger['date'] >= start_ts) & (ledger['date'] < end_ts)
    window = ledger.loc[mask]
    if window.empty:
        return pd.DataFrame()

    # ── Step 1: Per-strategy aggregation ─────────────────────────────
    results = []
    for strat_name, g in window.groupby('strategy'):
        pnls = g['net_pnl']
        n = len(pnls)
        total = float(pnls.sum())
        wins = int((pnls > 0).sum())
        gross_w = float(pnls[pnls > 0].sum())
        gross_l = float(abs(pnls[pnls < 0].sum()))
        pf = min((gross_w / gross_l) if gross_l > 0 else 10.0, 10.0)

        rets = pnls / INITIAL_CAPITAL
        sr_raw = float(rets.mean() / (rets.std() + 1e-10)) if n > 1 else 0.0
        sh_annual = sr_raw * np.sqrt(252)
        sk = float(rets.skew()) if n > 2 else 0.0
        ku_raw = (float(rets.kurtosis()) + 3.0) if n > 3 else 3.0

        eq = INITIAL_CAPITAL + pnls.cumsum()
        running_max = eq.expanding().max()
        dd = float(((eq - running_max) / running_max).min() * 100) if len(eq) > 0 else 0.0

        results.append({
            'strategy': strat_name,
            'trades': n,
            'net_profit': total,
            'win_rate': wins / n * 100 if n > 0 else 0.0,
            'sharpe': sh_annual,
            'profit_factor': pf,
            'max_dd_pct': dd,
            'description': g['description'].iloc[0],
            '_sr_raw': sr_raw,
            '_skew': sk,
            '_kurt_raw': ku_raw,
        })

    if not results:
        return pd.DataFrame()

    rdf = pd.DataFrame(results)
    eligible = rdf['trades'] >= min_trades

    # ── Step 2: Deflated Sharpe Ratio ────────────────────────────────
    # For each strategy, compute the probability that its observed
    # Sharpe beats the noise floor from N multiple-testing trials.
    # Accounts for per-strategy sample size, skewness, and kurtosis.
    rdf['dsr'] = 0.0
    if USE_DSR:
        n_tested = int(eligible.sum())
        if n_tested > 1:
            for idx in rdf.index[eligible]:
                rdf.at[idx, 'dsr'] = _deflated_sharpe(
                    sr_raw=rdf.at[idx, '_sr_raw'],
                    n_trades=int(rdf.at[idx, 'trades']),
                    skew=rdf.at[idx, '_skew'],
                    kurt_raw=rdf.at[idx, '_kurt_raw'],
                    n_strategies=n_tested,
                )
    else:
        rdf.loc[eligible, 'dsr'] = rdf.loc[eligible, 'sharpe'].clip(lower=0)

    # ── Step 3: Neighborhood stability ───────────────────────────────
    # Group strategies by "concept key" (same thesis + indicator
    # structure, different thresholds). Within each group, flag
    # strategies whose raw Sharpe is a statistical outlier — they
    # likely represent parameter-fitted noise, not a stable signal.
    if USE_NEIGHBORHOOD:
        concepts = rdf.loc[eligible, 'description'].apply(_concept_key)
        for _, grp_idx in concepts.groupby(concepts):
            if len(grp_idx) < NBHOOD_MIN_GROUP:
                continue
            group_sharpes = rdf.loc[grp_idx.index, 'sharpe']
            med = group_sharpes.median()
            mad = (group_sharpes - med).abs().median()
            if mad < 0.01:
                continue
            # MAD / 0.6745 ≈ σ for normal distribution
            threshold = med + NBHOOD_MAD_MULT * mad / 0.6745
            outliers = group_sharpes > threshold
            for out_idx in grp_idx.index[outliers]:
                rdf.at[out_idx, 'dsr'] *= NBHOOD_PENALTY

    # ── Step 4: Final score ──────────────────────────────────────────
    rdf['sh_norm'] = rdf['dsr'].rank(pct=True)
    rdf['dd_norm'] = rdf['max_dd_pct'].rank(pct=True)
    rdf['score'] = 0.60 * rdf['sh_norm'] + 0.40 * rdf['dd_norm']

    rdf.loc[~eligible, 'score'] = -np.inf

    rdf = rdf.sort_values('score', ascending=False).reset_index(drop=True)
    rdf['rank'] = range(1, len(rdf) + 1)
    rdf.drop(columns=['_sr_raw', '_skew', '_kurt_raw'], inplace=True, errors='ignore')
    return rdf


# ═══════════════════════════════════════════════════════════════════════
# CORRELATION FILTER — Greedy asymmetric-overlap selection
# ═══════════════════════════════════════════════════════════════════════

def select_top_simple(ranked_df, top_n):
    """
    Plain top-N selection — used when USE_CORRELATION_FILTER is False.
    Still respects the dynamic min-trades filter (score == -inf rows are
    dropped). No correlation check; likely to pick several variants of
    the same underlying signal when they share high ranks.
    """
    if ranked_df.empty:
        return []
    eligible = ranked_df[np.isfinite(ranked_df['score'])]
    if eligible.empty:
        return []
    return eligible.head(top_n)['strategy'].tolist()


def select_uncorrelated(ranked_df, ledger, train_start, train_end, top_n,
                        overlap_threshold=OVERLAP_THRESHOLD,
                        pool_depth=CANDIDATE_POOL_DEPTH):
    """
    Pick up to top_n strategies from the ranked_df, greedy from best-first.

    For each candidate (up to pool_depth), compute the asymmetric overlap
        overlap = shared_trade_days / candidate_trade_days
    against each already-selected strategy. A candidate is DISCARDED if the
    MAXIMUM overlap across selected exceeds overlap_threshold (60%).

    Returns a list of up to top_n strategy names. If the pool exhausts
    before top_n is reached, returns fewer — the missing slots are filled
    with cash at 0% return (see build_portfolio_equity).
    """
    if ranked_df.empty:
        return []

    eligible = ranked_df[np.isfinite(ranked_df['score'])]
    if eligible.empty:
        return []

    start_ts = pd.Timestamp(train_start)
    end_ts = pd.Timestamp(train_end)
    candidates = eligible.head(pool_depth)['strategy'].tolist()

    # Pre-compute trade-day sets for all candidates within the training window
    wmask = (
        (ledger['date'] >= start_ts) &
        (ledger['date'] < end_ts) &
        (ledger['strategy'].isin(candidates))
    )
    sub = ledger.loc[wmask, ['strategy', 'date']]
    trade_days = {}
    for name, g in sub.groupby('strategy'):
        trade_days[name] = set(g['date'].dt.normalize().tolist())

    selected = []
    selected_day_sets = []

    for cand in candidates:
        if len(selected) >= top_n:
            break
        cand_days = trade_days.get(cand, set())
        if not cand_days:
            continue  # defensive; should have been filtered by min_trades

        if not selected_day_sets:
            selected.append(cand)
            selected_day_sets.append(cand_days)
            continue

        max_overlap = 0.0
        for sel_days in selected_day_sets:
            shared = len(cand_days & sel_days)
            overlap = shared / len(cand_days)
            if overlap > max_overlap:
                max_overlap = overlap

        if max_overlap <= overlap_threshold:
            selected.append(cand)
            selected_day_sets.append(cand_days)
        # else: discard and move to next candidate

    return selected


# ═══════════════════════════════════════════════════════════════════════
# WALK-FORWARD — Rolling windows with portfolio-level metrics
# ═══════════════════════════════════════════════════════════════════════

def _empty_cell(portfolio_capital, top_n, train_months, test_months):
    return {
        'top_n': top_n, 'train_months': train_months, 'test_months': test_months,
        'portfolio_capital': portfolio_capital, 'profit': 0.0,
        'cagr_pct': float('nan'), 'oos_sharpe': 0.0, 'wfe_sharpe': float('nan'),
        'train_sharpe_avg': 0.0, 'oos_max_dd_dollar': 0.0, 'oos_max_dd_pct': 0.0,
        'total_oos_years': 0.0, 'n_steps': 0, 'n_skipped': 0, 'n_trades': 0,
        'avg_selected_size': 0.0, 'roi_pct': 0.0,
        'steps': [], 'oos_start': '', 'oos_end': '',
    }


def walk_forward(ledger, train_months, test_months, top_n):
    """
    One heatmap cell: roll through time, train → correlation-filter →
    select → measure continuous OOS portfolio equity. Fixed portfolio
    capital, CAGR + Sharpe-based WFE, portfolio-level drawdown.
    """
    portfolio_capital = INITIAL_CAPITAL * top_n
    min_trades = 0

    if ledger.empty:
        return _empty_cell(portfolio_capital, top_n, train_months, test_months)

    dates = sorted(ledger['date'].unique())
    first_date, last_date = dates[0], dates[-1]

    current = pd.Timestamp(first_date) + relativedelta(months=train_months)
    last_ts = pd.Timestamp(last_date)

    oos_daily_pnls = []
    train_sharpes = []
    oos_step_sharpes = []
    total_oos_years = 0.0
    n_trades_total = 0
    n_steps = 0
    n_skipped = 0
    selected_sizes = []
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

        # Rank training window with robust percentile-based scoring
        ranked = score_strategies(ledger, train_start, train_end, min_trades)
        if ranked.empty or not np.isfinite(ranked['score']).any():
            n_skipped += 1
            current = test_end
            continue

        # Top-N selection — correlation-aware or plain, per global flag
        if USE_CORRELATION_FILTER:
            selected = select_uncorrelated(
                ranked, ledger, train_start, train_end, top_n,
                overlap_threshold=OVERLAP_THRESHOLD,
                pool_depth=CANDIDATE_POOL_DEPTH,
            )
        else:
            selected = select_top_simple(ranked, top_n)
        if not selected:
            n_skipped += 1
            current = test_end
            continue
        selected_sizes.append(len(selected))
        desc_map = dict(zip(ranked['strategy'], ranked['description'])) if not ranked.empty else {}

        # Training-window portfolio Sharpe (WFE denominator).
        # NOTE: portfolio_capital is the TARGET ($16k × top_n), even if
        # fewer strategies were selected — unfilled sleeves = cash at 0%.
        train_port = build_portfolio_equity(
            selected, ledger, train_start, train_end, portfolio_capital
        )
        train_sharpes.append(train_port['sharpe'])

        # OOS-window portfolio equity for this step
        oos_port = build_portfolio_equity(
            selected, ledger, test_start, test_end, portfolio_capital
        )
        if len(oos_port['daily_pnl']) > 0:
            oos_daily_pnls.append(oos_port['daily_pnl'])
        oos_step_sharpes.append(oos_port['sharpe'])
        n_trades_total += oos_port['n_trades']

        # Per-step detail capture
        oos_trade_mask = (
            (ledger['date'] >= pd.Timestamp(test_start)) &
            (ledger['date'] < pd.Timestamp(test_end)) &
            (ledger['strategy'].isin(selected))
        )
        active_trade_days = int(ledger.loc[oos_trade_mask, 'date'].dt.normalize().nunique())
        step_bdays = len(pd.bdate_range(test_start, test_end - pd.Timedelta(days=1)))
        steps.append({
            'step': n_steps + 1,
            'train_start': train_start,
            'train_end': train_end,
            'test_start': test_start,
            'test_end': test_end,
            'selected': [(s, desc_map.get(s, '')) for s in selected],
            'n_selected': len(selected),
            'n_trades': oos_port['n_trades'],
            'profit': float(oos_port['net_profit']),
            'active_days': active_trade_days,
            'total_bdays': step_bdays,
        })
        if oos_start_ts is None:
            oos_start_ts = test_start
        oos_end_ts = test_end

        # Exact elapsed OOS time for CAGR denominator
        step_years = (test_end - test_start).days / 365.25
        total_oos_years += step_years

        n_steps += 1
        current = test_end

    # ─── Aggregate portfolio-level OOS metrics ────────────────────────────
    if oos_daily_pnls:
        big = pd.concat(oos_daily_pnls).sort_index()
        big = big[~big.index.duplicated(keep='first')]
        total_oos_profit = float(big.sum())

        returns = big / float(portfolio_capital)
        if len(returns) > 1 and returns.std() > 0:
            oos_port_sharpe = float(np.sqrt(252) * returns.mean() / returns.std())
        else:
            oos_port_sharpe = 0.0

        eq = float(portfolio_capital) + big.cumsum()
        running_max = eq.expanding().max()
        drawdown = eq - running_max
        oos_max_dd_dollar = float(drawdown.min())
        with np.errstate(divide='ignore', invalid='ignore'):
            dd_pct_series = drawdown / running_max
        oos_max_dd_pct = float(dd_pct_series.min() * 100) if np.isfinite(dd_pct_series.min()) else 0.0
    else:
        total_oos_profit = 0.0
        oos_port_sharpe = 0.0
        oos_max_dd_dollar = 0.0
        oos_max_dd_pct = 0.0

    # CAGR on fixed portfolio capital, using accumulated calendar OOS years
    final_equity = portfolio_capital + total_oos_profit
    if total_oos_years > 0 and final_equity > 0:
        cagr_pct = ((final_equity / portfolio_capital) ** (1.0 / total_oos_years) - 1.0) * 100
    elif total_oos_years > 0 and final_equity <= 0:
        cagr_pct = -100.0
    else:
        cagr_pct = float('nan')

    # WFE — Sharpe ratio based. NaN when training Sharpe is ≤ floor
    # (efficiency on a failed baseline is meaningless).
    avg_train_sharpe = float(np.mean(train_sharpes)) if train_sharpes else 0.0
    if avg_train_sharpe > WFE_SHARPE_FLOOR:
        wfe_sharpe = (oos_port_sharpe / avg_train_sharpe) * 100
    else:
        wfe_sharpe = float('nan')

    return {
        'top_n': top_n,
        'train_months': train_months,
        'test_months': test_months,
        'portfolio_capital': portfolio_capital,
        'profit': total_oos_profit,
        'cagr_pct': cagr_pct,
        'oos_sharpe': oos_port_sharpe,
        'wfe_sharpe': wfe_sharpe,
        'train_sharpe_avg': avg_train_sharpe,
        'oos_max_dd_dollar': oos_max_dd_dollar,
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
# HEATMAP DRIVER
# ═══════════════════════════════════════════════════════════════════════

def _mode_suffix():
    """File-name suffix tag for output artefacts."""
    return "corr" if USE_CORRELATION_FILTER else "nocorr"


def _mode_label_short():
    return "Correlation Filter ON" if USE_CORRELATION_FILTER else "Correlation Filter OFF (plain Top-N)"


def run_all(ledger):
    """Run walk-forward for every (train × test × top_n) combination."""

    valid = sum(1 for tw in TRAIN_WINDOWS for te in TEST_WINDOWS if tw > te)
    total_valid = valid * len(TOP_NS)

    if USE_CORRELATION_FILTER:
        filter_desc = f"ON  (overlap > {OVERLAP_THRESHOLD*100:.0f}%, pool {CANDIDATE_POOL_DEPTH})"
    else:
        filter_desc = "OFF (plain top-N)"

    print(f"\n{'='*100}")
    print(f"  WALK-FORWARD MASTER — {len(TRAIN_WINDOWS)} × {len(TEST_WINDOWS)} × {len(TOP_NS)} = {total_valid} valid cells")
    print(f"  Train: {TRAIN_WINDOWS} months | Test: {TEST_WINDOWS} months")
    print(f"  Portfolio sizes: Top {TOP_NS}  (capital = $16k × top_n)")
    print(f"  Correlation filter: {filter_desc}")
    print(f"  Min trades in train: max(15, 2 × train_months)")
    print(f"{'='*100}")

    all_results = []
    done = 0
    t0 = datetime.now()

    for top_n in TOP_NS:
        print(f"\n  ── Top {top_n} Portfolio  (PORTFOLIO_CAPITAL = ${INITIAL_CAPITAL*top_n:,}) ──")
        for tw in TRAIN_WINDOWS:
            row_cells = []
            for te in TEST_WINDOWS:
                if tw <= te:
                    row_cells.append(None)
                    continue
                r = walk_forward(ledger, tw, te, top_n)
                all_results.append(r)
                row_cells.append(r)
                done += 1

            fmt_cells = []
            for te, r in zip(TEST_WINDOWS, row_cells):
                if r is None:
                    fmt_cells.append(f"{'---':>9}")
                else:
                    p = r['profit']
                    fmt_cells.append(f"${p:>7,.0f}" if p >= 0 else f"-${abs(p):>6,.0f}")
            elapsed = (datetime.now() - t0).total_seconds()
            print(f"  Train {tw:2d}m: " + " | ".join(fmt_cells) + f"  ({done}/{total_valid}, {elapsed:.0f}s)")

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  All {done} cells computed in {elapsed:.0f}s")

    steps_map = {}
    for r in all_results:
        key = (r['top_n'], r['train_months'], r['test_months'])
        steps_map[key] = r.pop('steps', [])

    return pd.DataFrame(all_results), steps_map


# ═══════════════════════════════════════════════════════════════════════
# BUY & HOLD BENCHMARKS (at PORTFOLIO_CAPITAL per top_n)
# ═══════════════════════════════════════════════════════════════════════

def compute_buy_hold(spy_df, start, end, capital):
    """Buy & Hold on SPY from start → end at a given capital base, after IBKR commissions."""
    mask = (spy_df['Date'] >= pd.Timestamp(start)) & (spy_df['Date'] <= pd.Timestamp(end))
    window = spy_df.loc[mask]
    if len(window) < 2:
        return {'net': 0.0, 'return_pct': 0.0, 'shares': 0,
                'start_price': 0.0, 'end_price': 0.0}
    entry_price = float(window['Close'].iloc[0])
    exit_price = float(window['Close'].iloc[-1])
    shares = int(capital / entry_price)
    if shares == 0:
        return {'net': 0.0, 'return_pct': 0.0, 'shares': 0,
                'start_price': entry_price, 'end_price': exit_price}
    gross = shares * (exit_price - entry_price)
    comm = calc_commission(shares, entry_price) + calc_commission(shares, exit_price, is_sell=True)
    net = gross - comm
    return {
        'net': float(net),
        'return_pct': (net / float(capital)) * 100,
        'shares': shares,
        'start_price': entry_price,
        'end_price': exit_price,
    }


# ═══════════════════════════════════════════════════════════════════════
# DISPLAY — 4 heatmaps per top_n
# ═══════════════════════════════════════════════════════════════════════

def _fmt_money(v):
    return f"${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}"

def _fmt_pct(v):
    return f"{v:.2f}%"

def _fmt_roi(v):
    return f"{v:+.1f}%"

def _fmt_sharpe(v):
    return f"{v:.2f}"

def _fmt_wfe(v):
    return f"{v:.1f}%"

def _fmt_int(v):
    return f"{int(v):,}"


def _print_heatmap(sub, metric, fmt_fn, label):
    print(f"\n  {label}")
    print(f"  {'Train':>8}", end="")
    for te in TEST_WINDOWS:
        print(f"  {'T'+str(te)+'m':>10}", end="")
    print(f"  {'RowAvg':>10}")
    print(f"  {'─'*8}" + f"  {'─'*10}" * len(TEST_WINDOWS) + f"  {'─'*10}")

    for tw in TRAIN_WINDOWS:
        print(f"  {str(tw)+'m':>8}", end="")
        vals = []
        for te in TEST_WINDOWS:
            row = sub[(sub['train_months'] == tw) & (sub['test_months'] == te)]
            if row.empty:
                print(f"  {'---':>10}", end="")
            else:
                v = row.iloc[0][metric]
                if pd.isna(v):
                    print(f"  {'N/A':>10}", end="")
                else:
                    vals.append(v)
                    print(f"  {fmt_fn(v):>10}", end="")
        if vals:
            avg = np.mean(vals)
            print(f"  {fmt_fn(avg):>10}")
        else:
            print(f"  {'N/A':>10}")


def _print_step_detail(steps, top_n, port_cap, train_months, test_months):
    """Print step-by-step breakdown for one WFO cell."""
    if not steps:
        return
    print(f"\n  {'─'*100}")
    print(f"  STEP-BY-STEP DETAIL — Train {train_months}m × Test {test_months}m  "
          f"(Top {top_n}, ${port_cap:,} invested)")
    print(f"  {'─'*100}")
    print(f"  {'Step':>4}  {'Train Period':>23}  {'Test Period':>23}  "
          f"{'Strats':>6}  {'Trades':>6}  {'Active Days':>14}  "
          f"{'Profit':>10}  {'ROI':>8}")
    print(f"  {'─'*4}  {'─'*23}  {'─'*23}  {'─'*6}  {'─'*6}  {'─'*14}  {'─'*10}  {'─'*8}")

    total_trades = 0
    total_profit = 0.0
    for s in steps:
        tr_s = pd.Timestamp(s['train_start']).strftime('%Y-%m-%d')
        tr_e = pd.Timestamp(s['train_end']).strftime('%Y-%m-%d')
        te_s = pd.Timestamp(s['test_start']).strftime('%Y-%m-%d')
        te_e = pd.Timestamp(s['test_end']).strftime('%Y-%m-%d')
        pct = (s['active_days'] / s['total_bdays'] * 100) if s['total_bdays'] > 0 else 0
        roi = (s['profit'] / port_cap * 100) if port_cap > 0 else 0
        sign = '+' if s['profit'] >= 0 else ''
        print(f"  {s['step']:4d}  {tr_s} → {tr_e}  {te_s} → {te_e}  "
              f"{s['n_selected']:3d}/{top_n:<2d}  {s['n_trades']:6d}  "
              f"{s['active_days']:3d}/{s['total_bdays']:<3d} ({pct:4.0f}%)  "
              f"{'$':>1}{s['profit']:>9,.0f}  {sign}{roi:.2f}%")
        total_trades += s['n_trades']
        total_profit += s['profit']

    total_roi = (total_profit / port_cap * 100) if port_cap > 0 else 0
    sign = '+' if total_profit >= 0 else ''
    print(f"  {'─'*4}  {'─'*23}  {'─'*23}  {'─'*6}  {'─'*6}  {'─'*14}  {'─'*10}  {'─'*8}")
    print(f"  {'TOTAL':>4}  {'':23}  {'':23}  {'':6}  {total_trades:6d}  "
          f"{'':14}  {'$':>1}{total_profit:>9,.0f}  {sign}{total_roi:.2f}%")

    # Show strategy selections
    print(f"\n  Strategy Selections:")
    for s in steps:
        te_s = pd.Timestamp(s['test_start']).strftime('%Y-%m-%d')
        te_e = pd.Timestamp(s['test_end']).strftime('%Y-%m-%d')
        names = []
        for item in s['selected']:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                names.append(f"{item[0]} [{item[1][:40]}]")
            else:
                names.append(str(item))
        print(f"    Step {s['step']:2d} ({te_s} → {te_e}): {', '.join(names)}")


def print_results(rdf, bh_benchmarks, steps_map=None):
    """Print 6 heatmaps per top_n + step detail + grand summary."""

    # ── Investment Model Explanation ─────────────────────────────────
    print(f"\n{'═'*100}")
    print("  INVESTMENT MODEL")
    print(f"{'═'*100}")
    print(f"  Capital per strategy sleeve:  ${INITIAL_CAPITAL:,}")
    print(f"  Portfolio sizes tested:       Top {TOP_NS}")
    for tn in TOP_NS:
        print(f"    Top {tn:2d} = {tn} × ${INITIAL_CAPITAL:,} = ${INITIAL_CAPITAL*tn:,} total capital")
    print(f"\n  Execution: All selected strategies run IN PARALLEL (simultaneously).")
    print(f"  Each strategy has its own ${INITIAL_CAPITAL:,} sleeve and trades independently.")
    print(f"  On any given day, some strategies may trigger trades while others sit idle.")
    print(f"  If fewer than top_n strategies pass quality filters, unfilled sleeves sit")
    print(f"  in cash at 0% return — no capital is force-deployed.")
    print(f"\n  [Mode: {_mode_label_short()}]")

    for top_n in TOP_NS:
        sub = rdf[rdf['top_n'] == top_n].copy()
        if sub.empty:
            continue

        port_cap = INITIAL_CAPITAL * top_n
        bh = bh_benchmarks.get(top_n, {})
        bh_net = bh.get('net', 0.0)
        bh_ret = bh.get('return_pct', 0.0)

        # Determine OOS date range from any valid cell
        valid_cells = sub[sub['oos_start'] != '']
        if not valid_cells.empty:
            oos_start = valid_cells['oos_start'].min()
            oos_end = valid_cells['oos_end'].max()
            oos_range = f"  OOS date range: {oos_start} → {oos_end}"
        else:
            oos_range = ""

        print(f"\n{'═'*100}")
        print(f"  TOP {top_n} PORTFOLIO")
        print(f"  Investment: ${port_cap:,} ({top_n} strategies × ${INITIAL_CAPITAL:,} each, running in parallel)")
        print(f"  Buy & Hold benchmark (SPY, same ${port_cap:,}): ${bh_net:,.0f}  ({bh_ret:+.1f}%)")
        if oos_range:
            print(oos_range)
        print(f"{'═'*100}")

        _print_heatmap(sub, 'profit', _fmt_money, "HEATMAP 1 — OOS Net Profit ($)")
        _print_heatmap(sub, 'roi_pct', _fmt_roi, "HEATMAP 2 — OOS ROI (%) [profit / invested capital]")
        _print_heatmap(sub, 'cagr_pct', _fmt_pct, "HEATMAP 3 — OOS CAGR (%) [annualized]")
        _print_heatmap(sub, 'oos_sharpe', _fmt_sharpe, "HEATMAP 4 — OOS Portfolio Sharpe")
        _print_heatmap(sub, 'wfe_sharpe', _fmt_wfe,
                       "HEATMAP 5 — Walk-Forward Efficiency %  [OOS Sharpe / Train Sharpe]")
        _print_heatmap(sub, 'n_trades', _fmt_int, "HEATMAP 6 — Total OOS Trades")

        valid = sub[~sub['profit'].isna()]
        n_pos = (valid['profit'] > 0).sum()
        wfe_valid = valid[valid['wfe_sharpe'].notna()]
        n_robust = (wfe_valid['wfe_sharpe'] > 50).sum() if not wfe_valid.empty else 0
        beat_bh = (valid['profit'] > bh_net).sum()
        print(f"\n  Summary Top {top_n}: "
              f"{n_pos}/{len(valid)} profitable | "
              f"{beat_bh}/{len(valid)} beat B&H | "
              f"{n_robust}/{len(wfe_valid)} robust (WFE>50%) | "
              f"Avg profit ${valid['profit'].mean():,.0f} | "
              f"Avg ROI {valid['roi_pct'].mean():+.1f}% | "
              f"Avg CAGR {valid['cagr_pct'].mean():.1f}% | "
              f"Avg Sharpe {valid['oos_sharpe'].mean():.2f} | "
              f"Total trades (avg) {valid['n_trades'].mean():,.0f}")

        # Step-by-step detail for best cell
        if steps_map:
            best_idx = sub['profit'].idxmax()
            best_row = sub.loc[best_idx]
            key = (top_n, int(best_row['train_months']), int(best_row['test_months']))
            cell_steps = steps_map.get(key, [])
            if cell_steps:
                _print_step_detail(cell_steps, top_n, port_cap,
                                   int(best_row['train_months']),
                                   int(best_row['test_months']))

    print(f"\n{'═'*100}")
    print("  GRAND SUMMARY — All Portfolio Sizes")
    print(f"{'═'*100}\n")

    print(f"  {'Portfolio':>10}  {'Capital':>10}  {'Prof/Total':>10}  "
          f"{'B&H':>10}  {'Avg Profit':>10}  {'Avg ROI':>8}  "
          f"{'Avg CAGR':>9}  {'Avg Sharpe':>10}  {'Avg Trades':>10}  {'Best Cell':>40}")
    print(f"  {'─'*10}  {'─'*10}  {'─'*10}  {'─'*10}  {'─'*10}  {'─'*8}  {'─'*9}  {'─'*10}  {'─'*10}  {'─'*40}")

    for tn in TOP_NS:
        sub = rdf[rdf['top_n'] == tn]
        if sub.empty:
            continue
        n_pos = (sub['profit'] > 0).sum()
        best = sub.loc[sub['profit'].idxmax()]
        bh = bh_benchmarks.get(tn, {})
        print(f"  {'Top '+str(tn):>10}  ${INITIAL_CAPITAL*tn:>8,}  "
              f"{n_pos:2d}/{len(sub):2d}      "
              f"${bh.get('net',0):>8,.0f}  "
              f"${sub['profit'].mean():>8,.0f}  "
              f"{sub['roi_pct'].mean():>+7.1f}%  "
              f"{sub['cagr_pct'].mean():>8.1f}%  "
              f"{sub['oos_sharpe'].mean():>10.2f}  "
              f"{sub['n_trades'].mean():>10,.0f}  "
              f"Train {int(best['train_months'])}m×Test {int(best['test_months'])}m "
              f"= ${best['profit']:,.0f} ({best['roi_pct']:+.1f}%)")

    best = rdf.loc[rdf['profit'].idxmax()]
    print(f"\n  BEST CELL (profit): Top {int(best['top_n'])} portfolio "
          f"(${int(best['portfolio_capital']):,} invested), "
          f"Train {int(best['train_months'])}m × Test {int(best['test_months'])}m")
    print(f"    OOS period: {best.get('oos_start','')} → {best.get('oos_end','')}")
    print(f"    Profit ${best['profit']:,.0f} | "
          f"ROI {best['roi_pct']:+.1f}% | "
          f"CAGR {best['cagr_pct']:.2f}% | "
          f"Sharpe {best['oos_sharpe']:.2f} | "
          f"WFE {best['wfe_sharpe']:.1f}% | "
          f"Steps {int(best['n_steps'])} | "
          f"Trades {int(best['n_trades'])} | "
          f"Avg selected {best['avg_selected_size']:.1f}/{int(best['top_n'])}")

    best_cagr_rows = rdf[rdf['cagr_pct'].notna()]
    if not best_cagr_rows.empty:
        best_cagr = best_cagr_rows.loc[best_cagr_rows['cagr_pct'].idxmax()]
        print(f"\n  BEST CELL (CAGR): Top {int(best_cagr['top_n'])} portfolio "
              f"(${int(best_cagr['portfolio_capital']):,}), "
              f"Train {int(best_cagr['train_months'])}m × Test {int(best_cagr['test_months'])}m")
        print(f"    CAGR {best_cagr['cagr_pct']:.2f}% | "
              f"Profit ${best_cagr['profit']:,.0f} | "
              f"ROI {best_cagr['roi_pct']:+.1f}% | "
              f"Sharpe {best_cagr['oos_sharpe']:.2f}")

    best_sh_rows = rdf[rdf['oos_sharpe'].notna()]
    if not best_sh_rows.empty:
        best_sh = best_sh_rows.loc[best_sh_rows['oos_sharpe'].idxmax()]
        print(f"\n  BEST CELL (Sharpe): Top {int(best_sh['top_n'])} portfolio "
              f"(${int(best_sh['portfolio_capital']):,}), "
              f"Train {int(best_sh['train_months'])}m × Test {int(best_sh['test_months'])}m")
        print(f"    Sharpe {best_sh['oos_sharpe']:.2f} | "
              f"CAGR {best_sh['cagr_pct']:.2f}% | "
              f"Profit ${best_sh['profit']:,.0f} | "
              f"ROI {best_sh['roi_pct']:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════
# HTML REPORT — 6 heatmaps + step detail per top_n
# ═══════════════════════════════════════════════════════════════════════

def generate_html(rdf, path, bh_benchmarks, steps_map=None):
    """Generate self-contained HTML report with 6 heatmaps + step detail per top_n."""

    if steps_map is None:
        steps_map = {}

    def fmt_money(v):
        if pd.isna(v):
            return "N/A"
        return f"${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}"

    def fmt_pct(v):
        return "N/A" if pd.isna(v) else f"{v:.2f}%"

    def fmt_roi(v):
        return "N/A" if pd.isna(v) else f"{v:+.1f}%"

    def fmt_sharpe(v):
        return "N/A" if pd.isna(v) else f"{v:.2f}"

    def fmt_wfe(v):
        return "N/A" if pd.isna(v) else f"{v:.1f}%"

    def fmt_trades(v):
        return "N/A" if pd.isna(v) else f"{int(v):,}"

    def classify(metric, v):
        if pd.isna(v):
            return 'dim'
        if metric in ('profit', 'cagr_pct', 'roi_pct'):
            return 'pos' if v > 0 else 'neg'
        if metric == 'oos_sharpe':
            return 'pos' if v > 1.0 else ('dim' if v > 0 else 'neg')
        if metric == 'wfe_sharpe':
            return 'pos' if v > 50 else ('dim' if v > 25 else 'neg')
        if metric == 'n_trades':
            return 'hl' if v > 100 else 'dim'
        return 'dim'

    def heatmap_table(sub, metric, fmt_fn, label):
        rows = ""
        for tw in TRAIN_WINDOWS:
            cells = ""
            for te in TEST_WINDOWS:
                row = sub[(sub['train_months'] == tw) & (sub['test_months'] == te)]
                if row.empty:
                    cells += '<td class="dim">---</td>'
                else:
                    v = row.iloc[0][metric]
                    cls = classify(metric, v)
                    cells += f'<td class="{cls}">{fmt_fn(v)}</td>'
            rows += f'<tr><td><strong>{tw}m</strong></td>{cells}</tr>\n'
        header = "".join(f"<th>Test {te}m</th>" for te in TEST_WINDOWS)
        return f"""
        <h3>{label}</h3>
        <div class="wrap"><table>
        <thead><tr><th>Train</th>{header}</tr></thead>
        <tbody>{rows}</tbody></table></div>"""

    def step_detail_html(cell_steps, top_n, port_cap, train_m, test_m):
        """Build step-by-step detail HTML for one WFO cell."""
        if not cell_steps:
            return ""
        step_rows = ""
        total_trades = 0
        total_profit = 0.0
        for s in cell_steps:
            tr_s = pd.Timestamp(s['train_start']).strftime('%Y-%m-%d')
            tr_e = pd.Timestamp(s['train_end']).strftime('%Y-%m-%d')
            te_s = pd.Timestamp(s['test_start']).strftime('%Y-%m-%d')
            te_e = pd.Timestamp(s['test_end']).strftime('%Y-%m-%d')
            pct = (s['active_days'] / s['total_bdays'] * 100) if s['total_bdays'] > 0 else 0
            roi = (s['profit'] / port_cap * 100) if port_cap > 0 else 0
            cls = 'pos' if s['profit'] > 0 else ('neg' if s['profit'] < 0 else 'dim')
            step_rows += f"""<tr>
                <td>{s['step']}</td>
                <td>{tr_s} &rarr; {tr_e}</td>
                <td>{te_s} &rarr; {te_e}</td>
                <td>{s['n_selected']}/{top_n}</td>
                <td>{s['n_trades']}</td>
                <td>{s['active_days']}/{s['total_bdays']} ({pct:.0f}%)</td>
                <td class="{cls}">{fmt_money(s['profit'])}</td>
                <td class="{cls}">{roi:+.2f}%</td>
            </tr>"""
            total_trades += s['n_trades']
            total_profit += s['profit']

        total_roi = (total_profit / port_cap * 100) if port_cap > 0 else 0
        total_cls = 'pos' if total_profit > 0 else ('neg' if total_profit < 0 else 'dim')
        step_rows += f"""<tr style="border-top:2px solid #2a3f5f;font-weight:700;background:#111620">
            <td colspan="4">TOTAL ({len(cell_steps)} steps)</td>
            <td>{total_trades:,}</td><td>&mdash;</td>
            <td class="{total_cls}">{fmt_money(total_profit)}</td>
            <td class="{total_cls}">{total_roi:+.2f}%</td>
        </tr>"""

        # Strategy selections per step
        strat_rows = ""
        for s in cell_steps:
            te_s = pd.Timestamp(s['test_start']).strftime('%Y-%m-%d')
            te_e = pd.Timestamp(s['test_end']).strftime('%Y-%m-%d')
            names = []
            for item in s['selected']:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    nm, ds = item
                    names.append(f'<code>{nm}</code> <span class="dim">{ds[:50]}</span>')
                else:
                    names.append(f'<code>{item}</code>')
            strat_rows += f"""<tr>
                <td>Step {s['step']}</td>
                <td>{te_s} &rarr; {te_e}</td>
                <td style="text-align:left;font-size:.8rem">{'<br>'.join(names)}</td>
            </tr>"""

        return f"""
        <h3>Step-by-Step Detail &mdash; Best Cell: Train {train_m}m &times; Test {test_m}m</h3>
        <p class="sub">Capital invested: <strong>${port_cap:,}</strong> ({top_n} strategies &times;
        ${INITIAL_CAPITAL:,} each, running <strong>in parallel</strong>).
        Each step: train on past data, select top strategies, then measure real out-of-sample performance.</p>
        <div class="wrap"><table>
        <thead><tr><th>Step</th><th>Train Period</th><th>Test (OOS) Period</th>
        <th>Strategies<br>Filled</th><th>Total<br>Trades</th><th>Active<br>Days</th>
        <th>Profit</th><th>ROI</th></tr></thead>
        <tbody>{step_rows}</tbody></table></div>

        <details style="margin:8px 0 24px"><summary style="cursor:pointer;color:#58a6ff;font-size:.9rem">
        &#9654; Which strategies were selected at each step?</summary>
        <div class="wrap" style="margin-top:8px"><table>
        <thead><tr><th>Step</th><th>Test Period</th><th>Strategies Selected (ID + Description)</th></tr></thead>
        <tbody>{strat_rows}</tbody></table></div>
        </details>"""

    # ── Build sections ───────────────────────────────────────────────
    sections = ""
    for top_n in TOP_NS:
        sub = rdf[rdf['top_n'] == top_n]
        if sub.empty:
            continue
        n_pos = (sub['profit'] > 0).sum()
        wfe_valid = sub[sub['wfe_sharpe'].notna()]
        n_robust = (wfe_valid['wfe_sharpe'] > 50).sum() if not wfe_valid.empty else 0
        port_cap = INITIAL_CAPITAL * top_n
        bh = bh_benchmarks.get(top_n, {})
        beat_bh = (sub['profit'] > bh.get('net', 0.0)).sum()

        # Date range
        valid_cells = sub[sub['oos_start'] != '']
        if not valid_cells.empty:
            oos_range = f"OOS date range: {valid_cells['oos_start'].min()} &rarr; {valid_cells['oos_end'].max()}"
        else:
            oos_range = ""

        profit_tbl = heatmap_table(sub, 'profit', fmt_money, "1. OOS Net Profit ($)")
        roi_tbl = heatmap_table(sub, 'roi_pct', fmt_roi, "2. OOS ROI (%) &mdash; Profit / Invested Capital")
        cagr_tbl = heatmap_table(sub, 'cagr_pct', fmt_pct, "3. OOS CAGR (%) &mdash; Annualized")
        sharpe_tbl = heatmap_table(sub, 'oos_sharpe', fmt_sharpe, "4. OOS Portfolio Sharpe")
        wfe_tbl = heatmap_table(sub, 'wfe_sharpe', fmt_wfe, "5. Walk-Forward Efficiency % (Sharpe-based)")
        trades_tbl = heatmap_table(sub, 'n_trades', fmt_trades, "6. Total OOS Trades Executed")

        # Step detail for best cell
        best_idx = sub['profit'].idxmax()
        best_row = sub.loc[best_idx]
        key = (top_n, int(best_row['train_months']), int(best_row['test_months']))
        detail_html = step_detail_html(
            steps_map.get(key, []), top_n, port_cap,
            int(best_row['train_months']), int(best_row['test_months']))

        sections += f"""
        <section>
        <h2>Top {top_n} Portfolio &mdash; ${port_cap:,}</h2>
        <div class="card">
        <strong>Investment:</strong> ${port_cap:,} = {top_n} strategies &times; ${INITIAL_CAPITAL:,} each,
        all running <strong>in parallel</strong> (simultaneously).<br>
        <strong>Buy &amp; Hold benchmark</strong> (SPY, same ${port_cap:,}):
        <strong>${bh.get('net',0):,.0f}</strong> ({bh.get('return_pct',0):+.1f}%)<br>
        {oos_range}
        </div>
        <p class="sub">{n_pos}/{len(sub)} profitable |
        {beat_bh}/{len(sub)} beat B&amp;H |
        {n_robust}/{len(wfe_valid)} robust (WFE&gt;50%) |
        Avg profit ${sub['profit'].mean():,.0f} |
        Avg ROI {sub['roi_pct'].mean():+.1f}% |
        Avg CAGR {sub['cagr_pct'].mean():.1f}% |
        Avg Sharpe {sub['oos_sharpe'].mean():.2f} |
        Avg trades {sub['n_trades'].mean():,.0f}</p>
        {profit_tbl}
        {roi_tbl}
        {cagr_tbl}
        {sharpe_tbl}
        {wfe_tbl}
        {trades_tbl}
        {detail_html}
        </section>"""

    best = rdf.loc[rdf['profit'].idxmax()]
    best_cagr_rows = rdf[rdf['cagr_pct'].notna()]
    best_cagr = best_cagr_rows.loc[best_cagr_rows['cagr_pct'].idxmax()] if not best_cagr_rows.empty else best
    best_sh_rows = rdf[rdf['oos_sharpe'].notna()]
    best_sh = best_sh_rows.loc[best_sh_rows['oos_sharpe'].idxmax()] if not best_sh_rows.empty else best

    summary_rows = ""
    for tn in TOP_NS:
        sub = rdf[rdf['top_n'] == tn]
        if sub.empty:
            continue
        n_pos = (sub['profit'] > 0).sum()
        b = sub.loc[sub['profit'].idxmax()]
        bh = bh_benchmarks.get(tn, {})
        summary_rows += f"""<tr>
            <td>Top {tn}</td>
            <td>${INITIAL_CAPITAL*tn:,}</td>
            <td>{n_pos}/{len(sub)}</td>
            <td class="{'pos' if sub['profit'].mean()>0 else 'neg'}">${sub['profit'].mean():,.0f}</td>
            <td class="{'pos' if sub['roi_pct'].mean()>0 else 'neg'}">{sub['roi_pct'].mean():+.1f}%</td>
            <td>{sub['cagr_pct'].mean():.1f}%</td>
            <td>{sub['oos_sharpe'].mean():.2f}</td>
            <td>{sub['n_trades'].mean():,.0f}</td>
            <td>${bh.get('net',0):,.0f}</td>
            <td>Train {int(b['train_months'])}m&times;Test {int(b['test_months'])}m
            = ${b['profit']:,.0f} ({b['roi_pct']:+.1f}%)</td>
        </tr>"""

    mode_label = _mode_label_short()
    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>WFO Master — {mode_label}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
background:#0b0e14;color:#c9d1d9;line-height:1.6;padding:32px}}
.w{{max-width:1200px;margin:0 auto}}
h1{{font-size:2rem;color:#e6edf3;margin-bottom:8px}}
h2{{font-size:1.3rem;color:#58a6ff;margin:32px 0 12px;padding-bottom:8px;border-bottom:2px solid #1f6feb}}
h3{{font-size:1rem;color:#e6edf3;margin:20px 0 8px}}
p,.sub{{color:#7d8590;font-size:.9rem;margin-bottom:12px}}
table{{width:100%;border-collapse:collapse;font-size:.85rem;margin:8px 0 20px}}
th{{background:#161d2b;color:#e6edf3;font-weight:600;text-align:left;padding:10px 14px;
border-bottom:2px solid #2a3f5f;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}}
td{{padding:9px 14px;border-bottom:1px solid #1e2a3a;text-align:right}}
td:first-child{{text-align:left}}
tr:hover{{background:#161d2b}}
.pos{{color:#3fb950;font-weight:600}}.neg{{color:#f85149;font-weight:600}}
.dim{{color:#7d8590}}.hl{{color:#58a6ff;font-weight:600}}
.wrap{{overflow-x:auto;border-radius:8px;border:1px solid #1e2a3a;margin:8px 0 20px}}
.card{{background:#111620;border:1px solid #1e2a3a;border-radius:8px;padding:20px;margin:16px 0}}
.card.accent{{border-left:3px solid #58a6ff}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:20px 0}}
.kpi div{{background:#111620;border:1px solid #1e2a3a;border-radius:8px;padding:16px;text-align:center}}
.kpi .v{{font-size:1.4rem;font-weight:700;margin-bottom:4px}}
.kpi .l{{font-size:.72rem;color:#7d8590;text-transform:uppercase;letter-spacing:.06em}}
section{{margin-bottom:48px}}
details{{margin:8px 0}}
details summary{{cursor:pointer}}
code{{background:#1e2a3a;padding:2px 6px;border-radius:4px;font-size:.82rem}}
.foot{{margin-top:48px;padding-top:24px;border-top:1px solid #1e2a3a;color:#7d8590;font-size:.8rem}}
</style></head><body><div class="w">
<h1>Walk-Forward Optimization &mdash; Master Engine</h1>
<p class="sub"><strong>{mode_label}</strong> |
Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} |
Train windows: {TRAIN_WINDOWS} months | Test windows: {TEST_WINDOWS} months |
Portfolio sizes: Top {TOP_NS} |
{'Overlap filter: ' + str(int(OVERLAP_THRESHOLD*100)) + '%' if USE_CORRELATION_FILTER else 'Overlap filter: DISABLED'} |
Min trades: max(15, 2 &times; train_months)</p>

<div class="card accent">
<h3 style="margin-top:0;color:#58a6ff">How This Simulation Works</h3>
<p style="margin:8px 0"><strong>Investment model:</strong> For each portfolio size (Top N),
<strong>${INITIAL_CAPITAL:,}</strong> is allocated per strategy sleeve &mdash; all running
<strong>simultaneously in parallel</strong>.<br>
Example: Top 5 = 5 &times; ${INITIAL_CAPITAL:,} = <strong>${INITIAL_CAPITAL*5:,}</strong> total capital deployed.</p>
<p style="margin:8px 0"><strong>Execution:</strong> At each rebalance point, the best N strategies from the
training window are selected. They then trade independently during the test window.
On any given day, some strategies may trigger trades while others sit idle &mdash;
not every strategy fires every day.</p>
<p style="margin:8px 0"><strong>Capital not always active:</strong> If fewer than N strategies pass the
quality filters, the empty sleeves sit in cash at 0% return &mdash; no capital is force-deployed.
The &ldquo;Strategies Filled&rdquo; column in step details shows how many slots were actually used.</p>
<p style="margin:8px 0"><strong>Reading the heatmaps:</strong> Each cell is one <em>Train window &times; Test window</em>
combination. The simulation rolls forward through time: train on historical data, pick strategies,
then test on the next unseen period. Repeat until data runs out. The reported metrics
(profit, ROI, Sharpe, etc.) are aggregated across all out-of-sample (OOS) test windows.</p>
</div>

<div class="kpi">
<div><div class="v" style="color:#58a6ff">{len(rdf)}</div><div class="l">WFO Cells Tested</div></div>
<div><div class="v" style="color:#3fb950">{(rdf['profit']>0).sum()}</div><div class="l">Profitable Cells</div></div>
<div><div class="v" style="color:#d29922">{(rdf['wfe_sharpe']>50).sum()}</div><div class="l">Robust (WFE&gt;50%)</div></div>
<div><div class="v" style="color:#bc8cff">${best['profit']:,.0f}</div><div class="l">Best Cell Profit</div></div>
<div><div class="v" style="color:#3fb950">{best['roi_pct']:+.1f}%</div><div class="l">Best Cell ROI</div></div>
<div><div class="v" style="color:#58a6ff">{best_sh['oos_sharpe']:.2f}</div><div class="l">Best Cell Sharpe</div></div>
</div>

<div class="card accent">
<strong>Best profit:</strong> Top {int(best['top_n'])} portfolio (${int(best['portfolio_capital']):,} invested),
Train {int(best['train_months'])}m &times; Test {int(best['test_months'])}m,
OOS: {best.get('oos_start','')} &rarr; {best.get('oos_end','')}
= <span class="pos">${best['profit']:,.0f}</span> (ROI {best['roi_pct']:+.1f}%),
CAGR {best['cagr_pct']:.2f}%, Sharpe {best['oos_sharpe']:.2f},
{int(best['n_trades'])} trades in {int(best['n_steps'])} steps
<br>
<strong>Best CAGR:</strong> Top {int(best_cagr['top_n'])} portfolio (${int(best_cagr['portfolio_capital']):,}),
Train {int(best_cagr['train_months'])}m &times; Test {int(best_cagr['test_months'])}m
= <span class="pos">{best_cagr['cagr_pct']:.2f}%</span>
(${best_cagr['profit']:,.0f}, ROI {best_cagr['roi_pct']:+.1f}%, Sharpe {best_cagr['oos_sharpe']:.2f})
<br>
<strong>Best Sharpe:</strong> Top {int(best_sh['top_n'])} portfolio (${int(best_sh['portfolio_capital']):,}),
Train {int(best_sh['train_months'])}m &times; Test {int(best_sh['test_months'])}m
= <span class="hl">{best_sh['oos_sharpe']:.2f}</span>
(${best_sh['profit']:,.0f}, ROI {best_sh['roi_pct']:+.1f}%, CAGR {best_sh['cagr_pct']:.2f}%)
</div>

<h2>Grand Summary</h2>
<div class="wrap"><table>
<thead><tr><th>Portfolio</th><th>Capital<br>Invested</th><th>Profitable<br>Cells</th>
<th>Avg Profit</th><th>Avg ROI</th><th>Avg CAGR</th><th>Avg Sharpe</th><th>Avg Trades</th>
<th>B&amp;H<br>Benchmark</th><th>Best Cell</th></tr></thead>
<tbody>{summary_rows}</tbody></table></div>

{sections}

<div class="foot">
<h3 style="color:#e6edf3;margin-bottom:12px">Methodology Notes</h3>
<p><strong>Portfolio Capital:</strong> Fixed at INITIAL_CAPITAL ($16,000) &times; top_n.
All N strategy sleeves run in parallel with independent position sizing.
Aggregate metrics come from a continuous business-day OOS equity curve,
not averages of per-strategy figures. Unfilled sleeves sit in cash at 0%.
ROI = Total OOS Profit / Portfolio Capital &times; 100.</p>
<p><strong>CAGR:</strong> Computed from fixed portfolio capital and total elapsed OOS calendar years.
WFE = OOS_Sharpe / Train_Sharpe &times; 100; N/A when Train Sharpe &le; {WFE_SHARPE_FLOOR}.</p>
<p><strong>Ex-dividend filter:</strong> Active (engine.backtest_strategy skip_ex_dividend=True).
Min trades in training window = max(15, 2 &times; train_months).</p>
<p><strong>Statistical robustness:</strong> {'DSR ACTIVE (L&oacute;pez de Prado 2014): Sharpe deflated for ' if USE_DSR else 'DSR DISABLED. '}{'N trials + sample size + skew + kurtosis. ' if USE_DSR else ''}{'Neighborhood stability ACTIVE: isolated parameter peaks penalised &times;' + str(NBHOOD_PENALTY) + ' (MAD&times;' + str(NBHOOD_MAD_MULT) + ', min group ' + str(NBHOOD_MIN_GROUP) + ').' if USE_NEIGHBORHOOD else 'Neighborhood filter DISABLED.'}
Scoring = 0.60 &times; percentile(DSR) + 0.40 &times; percentile(Max DD).</p>
<p><strong>Correlation filter:</strong> {'ACTIVE: asymmetric overlap (shared/candidate). Discard if max overlap with any already-selected strategy &gt; ' + str(int(OVERLAP_THRESHOLD*100)) + '%. Candidate pool depth = ' + str(CANDIDATE_POOL_DEPTH) + '. No quota relaxation.' if USE_CORRELATION_FILTER else 'DISABLED &mdash; plain top-N selection from ranked strategies. The same underlying signal (e.g. RSI&lt;15, RSI&lt;20, RSI&lt;25) can fill multiple portfolio sleeves, concentrating risk on overlapping trade days.'}</p>
</div>
</div></body></html>"""

    Path(path).write_text(html, encoding='utf-8')
    return path


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 100)
    print(f"  WALK-FORWARD MASTER — Institutional Edition  [{_mode_label_short()}]")
    print(f"  Train: {TRAIN_WINDOWS} months | Test: {TEST_WINDOWS} months")
    print(f"  Portfolio sizes: Top {TOP_NS}")
    if USE_CORRELATION_FILTER:
        print(f"  Overlap filter: {OVERLAP_THRESHOLD*100:.0f}% | Pool depth: {CANDIDATE_POOL_DEPTH}")
    else:
        print(f"  Overlap filter: DISABLED (plain top-N by score)")
    print(f"  Ex-dividend filter: ON | Dynamic min-trades: ON")
    dsr_lbl = "ON" if USE_DSR else "OFF"
    nb_lbl = "ON" if USE_NEIGHBORHOOD else "OFF"
    print(f"  Deflated Sharpe (DSR): {dsr_lbl} | Neighborhood stability: {nb_lbl}")
    print("=" * 100)

    print("\nLoading data...")
    df = load_and_prepare_data()
    print(f"  {len(df)} days, {df.Date.min().date()} to {df.Date.max().date()}")

    from strategies import build, enrich_dataframe
    print("\nEnriching DataFrame...")
    df = enrich_dataframe(df)

    # Phase 3: ex-dividend bias removal
    print("\nAttaching SPY ex-dividend flags...")
    df = attach_ex_dividend_flag(df)
    n_exdiv = int(df['Is_Ex_Dividend'].sum())
    print(f"  Ex-dividend days in data window: {n_exdiv}")

    print("\nBuilding core strategy pool...")
    strategies = build()
    print(f"  Total: {len(strategies)} strategies")

    script_dir = Path(os.path.abspath(__file__)).parent
    rd = script_dir / "results"
    rd.mkdir(exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Phase 1: Golden Run (cached, ex-div aware)
    ledger = golden_run(df, strategies, rd)

    # Buy & Hold benchmarks — one per top_n capital level. Uses the full
    # golden ledger time range for a conservative, consistent reference.
    if len(ledger) > 0:
        bh_start = ledger['date'].min()
        bh_end = ledger['date'].max()
    else:
        bh_start = df['Date'].iloc[0]
        bh_end = df['Date'].iloc[-1]
    bh_benchmarks = {}
    for tn in TOP_NS:
        bh_benchmarks[tn] = compute_buy_hold(
            df[['Date', 'Close']], bh_start, bh_end, INITIAL_CAPITAL * tn
        )

    print(f"\nBuy & Hold benchmarks ({pd.Timestamp(bh_start).date()} → {pd.Timestamp(bh_end).date()}):")
    for tn in TOP_NS:
        b = bh_benchmarks[tn]
        print(f"  Top {tn:2d}  (${INITIAL_CAPITAL*tn:>7,}): "
              f"${b['net']:>10,.0f}  ({b['return_pct']:+.1f}%)")

    # Phase 2: Walk-Forward Heatmaps
    rdf, steps_map = run_all(ledger)

    # Display
    print_results(rdf, bh_benchmarks, steps_map)

    # Save — filenames tagged with correlation-filter mode so both
    # variants can coexist in results/
    mode = _mode_suffix()
    csv_path = rd / f"wfo_dsr_{mode}_{ts}.csv"
    rdf.to_csv(csv_path, index=False)
    print(f"\n  CSV: {csv_path}")

    html_path = rd / f"wfo_dsr_{mode}_report.html"
    generate_html(rdf, html_path, bh_benchmarks, steps_map)
    print(f"  HTML: {html_path}")

    print("=" * 100)
    return rdf, ledger


if __name__ == "__main__":
    main()
