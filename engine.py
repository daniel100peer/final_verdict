"""
═══════════════════════════════════════════════════════════════════════════
  SPY Gap Trading — Backtest Engine
═══════════════════════════════════════════════════════════════════════════

  This module provides two backtest implementations sharing the same
  cost-model, entry/exit rules, and position-sizing logic:

    1. Pure-Python reference engine  (backtest_strategy + calculate_kpis)
       - Row-by-row loop with pandas
       - Slow but easy to audit cell-by-cell
       - Canonical source of truth for cost & execution math

    2. Numba-JIT fast engine          (build_universal_trade_table +
                                       fast_golden_run)
       - Compiled-to-machine-code compute_trades_core
       - Compute-once-filter-many architecture
       - 100–200× faster on 5000+ strategy sweeps
       - Falls back to pure Python if Numba is unavailable

  Core features:
    - IBKR Tiered commissions ($0.0035/share, min $0.35, + regulatory)
    - Realistic slippage ($0.05/share per side for SPY)
    - Institutional KPIs: Sharpe, Max Drawdown, Profit Factor, etc.
    - Volatility-scaled position sizing via ATR
    - Pessimistic fill assumption when TP and SL hit in same candle
    - All indicators pre-computed once; zero look-ahead bias via _Prev cols

  Data: SPY daily OHLCV (2020–2024) + VIX daily
  Capital: $16,000 per trade (fixed position sizing per side)
"""

import pandas as pd
import numpy as np
import os
import sys
import glob
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── numpy 1.x / 2.x pickle compatibility shim ────────────────────────
# Golden-run caches pickled under numpy ≥ 2.0 reference `numpy._core.*`
# submodules that older numpy versions expose under `numpy.core.*`.
# Alias the new-style submodule names onto the legacy ones so
# `pd.read_pickle` can resolve them. `setdefault` never overwrites real
# modules in newer numpy.
try:
    import numpy.core as _np_core_legacy
    sys.modules.setdefault('numpy._core', _np_core_legacy)
    for _sub in ('numeric', 'multiarray', 'umath',
                 '_multiarray_umath', 'overrides', 'fromnumeric',
                 'shape_base', 'records', 'einsumfunc'):
        try:
            _mod = __import__(f'numpy.core.{_sub}', fromlist=['*'])
            sys.modules.setdefault(f'numpy._core.{_sub}', _mod)
        except ImportError:
            pass
except ImportError:
    pass

# ── Try Numba, fall back gracefully ──────────────────────────────────
# When Numba is available, the fast engine is 100–200× faster on bulk
# strategy sweeps. Without it, `@njit` becomes a no-op and the fast
# engine still runs — just in pure Python, at ~20 min for 5000 strats.
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        """No-op decorator when Numba is unavailable."""
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

# ═══════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

INITIAL_CAPITAL = 16000
MIN_GAP_PERCENT = 0.20    # Minimum gap size in %
MAX_GAP_PERCENT = 8.0     # Maximum gap size in %

# IBKR Tiered Commission (US Stocks/ETFs) — Verified March 2026
# Source: https://www.interactivebrokers.com/en/pricing/commissions-stocks.php
COMMISSION_PER_SHARE = 0.0035   # $0.0035/share (tier 1: ≤300K shares/month)
COMMISSION_MIN_ORDER = 0.35     # $0.35 minimum per order
COMMISSION_MAX_PCT = 0.01       # 1% of trade value maximum
# Regulatory & clearing fees (sells only except clearing)
SEC_FEE_RATE = 0.0000206        # SEC Transaction Fee: $20.60 per $1M (effective Apr 4 2026)
FINRA_TAF = 0.000195            # FINRA TAF: $0.000195/share sold (max $9.79/trade)
NSCC_CLEARING = 0.0002          # NSCC/DTC Clearing: $0.0002/share (max 0.5% trade value)
# Slippage — fixed per-share for SPY (most liquid ETF in the world)
SLIPPAGE_PER_SHARE = 0.05       # $0.05 realistic worst-case for Market-on-Open SPY
# ATR-based TP and SL — asymmetric risk (breathing room for morning whipsaw)
ATR_TP_MULT = 1.0               # Take Profit = 1.0 × ATR from entry
ATR_SL_MULT = 1.5               # Stop Loss = 1.5 × ATR from entry (wider = breathing room)


# ═══════════════════════════════════════════════════════════════════════
# 2. DATA LOADING & INDICATOR PRE-COMPUTATION
# ═══════════════════════════════════════════════════════════════════════

def load_and_prepare_data():
    """Load SPY + VIX data, compute ALL indicators once."""
    script_dir = Path(os.path.abspath(__file__)).parent
    project_root = script_dir.parent
    data_dir = project_root / "data"

    # Load SPY
    spy_path = data_dir / "7J0OK1VR.csv"
    if not spy_path.exists():
        print(f"ERROR: {spy_path} not found")
        sys.exit(1)
    df = pd.read_csv(spy_path, parse_dates=['Date'])
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Load VIX and merge
    vix_path = data_dir / "VIX_History.csv"
    if vix_path.exists():
        vix = pd.read_csv(vix_path)
        vix['Date'] = pd.to_datetime(vix['DATE'], dayfirst=True, errors='coerce')
        vix = vix.dropna(subset=['Date'])[['Date', 'OPEN', 'HIGH', 'LOW', 'CLOSE']]
        vix.columns = ['Date', 'VIX_Open', 'VIX_High', 'VIX_Low', 'VIX_Close']
        df = df.merge(vix, on='Date', how='left')
        df['VIX_Prev'] = df['VIX_Close'].shift(1)
        df['VIX_MA'] = df['VIX_Close'].rolling(20).mean()
        df['VIX_Change'] = df['VIX_Close'] - df['VIX_Prev']
        df['VIX_Change_Pct'] = df['VIX_Change'] / (df['VIX_Prev'] + 1e-10) * 100
    else:
        print("WARNING: VIX data not found, VIX-based strategies will be skipped")
        for col in ['VIX_Open','VIX_High','VIX_Low','VIX_Close','VIX_Prev','VIX_MA','VIX_Change','VIX_Change_Pct']:
            df[col] = np.nan

    # ── Gap ──
    df['PrevClose'] = df['Close'].shift(1)
    df['Gap'] = df['Open'] - df['PrevClose']
    df['GapPct'] = (df['Gap'] / (df['PrevClose'] + 1e-10)) * 100
    df['GapUp'] = df['GapPct'] > MIN_GAP_PERCENT
    df['GapDown'] = df['GapPct'] < -MIN_GAP_PERCENT
    df['AbsGapPct'] = df['GapPct'].abs()

    # ── Moving Averages ──
    for p in [5, 10, 20, 50, 200]:
        df[f'SMA_{p}'] = df['Close'].rolling(p).mean()
    df['EMA_8'] = df['Close'].ewm(span=8, adjust=False).mean()
    df['EMA_21'] = df['Close'].ewm(span=21, adjust=False).mean()

    # ── RSI (14-period) ──
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    df['RSI_Prev'] = df['RSI'].shift(1)

    # ── Bollinger Bands (20, 2) ──
    df['BB_Mid'] = df['SMA_20']
    bb_std = df['Close'].rolling(20).std()
    df['BB_Upper'] = df['BB_Mid'] + 2 * bb_std
    df['BB_Lower'] = df['BB_Mid'] - 2 * bb_std
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Width_Avg'] = df['BB_Width'].rolling(20).mean()

    # ── MACD (12, 26, 9) ──
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

    # ── Stochastic (14, 3) ──
    low14 = df['Low'].rolling(14).min()
    high14 = df['High'].rolling(14).max()
    df['Stoch_K'] = ((df['Close'] - low14) / (high14 - low14 + 1e-10)) * 100
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    # ── ATR (14-period) ──
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()
    df['ATR_Prev'] = df['ATR'].shift(1)
    df['ATR_Pct'] = df['ATR'] / (df['Close'] + 1e-10)
    df['ATR_Pct_Med'] = df['ATR_Pct'].rolling(50).median()

    # ── ADX (14-period) ──
    plus_dm = df['High'].diff().clip(lower=0)
    minus_dm = (-df['Low'].diff()).clip(lower=0)
    atr14 = tr.rolling(14).mean()
    df['ADX_PlusDI'] = 100 * plus_dm.rolling(14).mean() / (atr14 + 1e-10)
    df['ADX_MinusDI'] = 100 * minus_dm.rolling(14).mean() / (atr14 + 1e-10)
    dx = 100 * (df['ADX_PlusDI'] - df['ADX_MinusDI']).abs() / (df['ADX_PlusDI'] + df['ADX_MinusDI'] + 1e-10)
    df['ADX'] = dx.rolling(14).mean()

    # ── OBV ──
    df['OBV'] = (df['Volume'] * ((df['Close'] > df['Close'].shift(1)).astype(int) * 2 - 1)).cumsum()
    df['OBV_Prev'] = df['OBV'].shift(1)

    # ── Volume ──
    df['Vol_MA20'] = df['Volume'].rolling(20).mean()
    df['Vol_Ratio'] = df['Volume'] / (df['Vol_MA20'] + 1e-10)

    # ── Momentum & ROC ──
    df['Momentum'] = df['Close'] - df['Close'].shift(10)
    df['ROC'] = ((df['Close'] - df['Close'].shift(10)) / (df['Close'].shift(10) + 1e-10)) * 100

    # ── CCI (20-period) ──
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df['CCI'] = (tp - tp_sma) / (0.015 * tp_mad + 1e-10)

    # ── MFI (14-period) ──
    mf = tp * df['Volume']
    pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
    neg_mf = mf.where(tp <= tp.shift(1), 0).rolling(14).sum()
    df['MFI'] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-10)))

    # ── Williams %R (14-period) ──
    df['WilliamsR'] = ((high14 - df['Close']) / (high14 - low14 + 1e-10)) * -100

    # ── IBS (Internal Bar Strength) — from QuantifiedStrategies research ──
    df['IBS'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'] + 1e-10)

    # ── RSI 5-period (short-term, used by quant traders) ──
    delta5 = df['Close'].diff()
    gain5 = delta5.where(delta5 > 0, 0).rolling(5).mean()
    loss5 = (-delta5.where(delta5 < 0, 0)).rolling(5).mean()
    df['RSI5'] = 100 - (100 / (1 + gain5 / (loss5 + 1e-10)))

    # ── Month position (for month-end / first-of-month effects) ──
    df['DayOfMonth'] = df['Date'].dt.day
    df['IsMonthEnd'] = df['Date'].dt.is_month_end | (df['Date'].shift(-1).dt.month != df['Date'].dt.month)
    df['IsNearMonthEnd'] = df['DayOfMonth'] >= 25

    # ── Day of week ──
    df['DayOfWeek'] = df['Date'].dt.dayofweek

    # ── Consecutive red days (using PREVIOUS day's data, known at open) ──
    is_red = (df['Close'] < df['Open']).astype(int)
    df['ConsecRed'] = is_red.groupby((is_red != is_red.shift()).cumsum()).cumsum() * is_red
    df['ConsecRed_Prev'] = df['ConsecRed'].shift(1)  # Streak as of yesterday's close

    # ── Prev day color ──
    df['PrevGreen'] = df['Close'].shift(1) > df['Open'].shift(1)
    df['PrevRed'] = df['Close'].shift(1) < df['Open'].shift(1)

    # ══════════════════════════════════════════════════════════════════════
    # LOOK-AHEAD FIX: Shift all indicators by 1 day.
    # Entry is at today's Open, so conditions must use only data known
    # at the open — i.e. indicators computed through yesterday's close.
    # Columns ending in _Prev represent the indicator value as of the
    # PREVIOUS trading day's close, which IS available at today's open.
    # ══════════════════════════════════════════════════════════════════════
    for col in ['SMA_5', 'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200',
                'EMA_8', 'EMA_21',
                'BB_Width', 'BB_Width_Avg', 'BB_Upper', 'BB_Lower',
                'MACD', 'MACD_Signal', 'MACD_Hist',
                'Stoch_K', 'Stoch_D',
                'ADX',
                'ATR_Pct', 'ATR_Pct_Med',
                'Vol_Ratio',
                'Momentum', 'ROC',
                'CCI', 'MFI', 'WilliamsR',
                'IBS', 'RSI5']:
        df[f'{col}_Prev'] = df[col].shift(1)

    # Prev2 columns for "rising/falling" comparisons (was it rising YESTERDAY?)
    df['OBV_Prev2'] = df['OBV'].shift(2)
    df['ATR_Prev2'] = df['ATR'].shift(2)
    df['RSI_Prev2'] = df['RSI'].shift(2)
    df['VIX_Prev2'] = df['VIX_Close'].shift(2)
    df['VIX_Change_Pct_Prev'] = df.get('VIX_Change_Pct', pd.Series(dtype=float)).shift(1) if 'VIX_Change_Pct' in df.columns else np.nan
    df['VIX_MA_Prev'] = df['VIX_MA'].shift(1) if 'VIX_MA' in df.columns else np.nan

    return df


# ═══════════════════════════════════════════════════════════════════════
# 3. COMMISSION & SLIPPAGE CALCULATOR
# ═══════════════════════════════════════════════════════════════════════

def calc_commission(shares, price, is_sell=False):
    """
    Calculate IBKR Tiered commission + regulatory & clearing fees.
    Based on verified IBKR pricing as of March 2026.
    Returns total cost in dollars.
    """
    trade_value = shares * price

    # Base commission: $0.0035/share, min $0.35, max 1% of trade value
    comm = max(shares * COMMISSION_PER_SHARE, COMMISSION_MIN_ORDER)
    comm = min(comm, trade_value * COMMISSION_MAX_PCT)

    # NSCC/DTC Clearing fee: $0.0002/share (both sides, max 0.5% trade value)
    clearing = min(shares * NSCC_CLEARING, trade_value * 0.005)
    comm += clearing

    # Regulatory fees (sell-side only)
    if is_sell:
        sec_fee = trade_value * SEC_FEE_RATE          # SEC: $20.60 per $1M
        finra_fee = min(shares * FINRA_TAF, 9.79)     # FINRA TAF: capped at $9.79
        comm += sec_fee + finra_fee

    return comm


def calc_slippage(shares):
    """Calculate slippage cost for one side of a trade."""
    return shares * SLIPPAGE_PER_SHARE


# ═══════════════════════════════════════════════════════════════════════
#  EX-DIVIDEND SUPPORT
#  SPY ex-dividend dates mechanically create "gap downs" equal to the
#  dividend amount. Those are not tradable mean-reversion signals — they
#  are accounting events. Filtering them out removes a structural bias.
# ═══════════════════════════════════════════════════════════════════════

def load_spy_ex_dividends(data_dir=None, force_refresh=False):
    """
    Return a set of pandas Timestamps for SPY ex-dividend dates.

    Cached locally to data/spy_ex_dividends.csv on first run, then loaded
    from disk on every subsequent run (keeps the engine offline-clean).
    On cache miss, fetches once via yfinance; if yfinance is unavailable
    or the network fetch fails, returns an empty set and prints a warning.
    """
    if data_dir is None:
        script_dir = Path(os.path.abspath(__file__)).parent
        data_dir = script_dir.parent / "data"
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "spy_ex_dividends.csv"

    if cache_path.exists() and not force_refresh:
        try:
            cached = pd.read_csv(cache_path, parse_dates=['date'])
            return set(pd.to_datetime(cached['date']).dt.normalize().tolist())
        except Exception as e:
            print(f"  WARNING: failed to read {cache_path.name}: {e}")

    try:
        import yfinance as yf
    except ImportError:
        print("  WARNING: yfinance not installed — ex-dividend filter disabled.")
        print("           Install with: pip install yfinance")
        return set()

    try:
        print(f"  Fetching SPY ex-dividend dates from yfinance (one-time, cached)...")
        divs = yf.Ticker("SPY").dividends
        if divs is None or len(divs) == 0:
            print("  WARNING: yfinance returned no dividend data.")
            return set()
        ex_dates = pd.to_datetime(divs.index).tz_localize(None).normalize()
        out = pd.DataFrame({'date': ex_dates, 'amount': divs.values})
        out.to_csv(cache_path, index=False)
        print(f"  Cached {len(out)} SPY ex-dividend dates → {cache_path.name}")
        return set(ex_dates.tolist())
    except Exception as e:
        print(f"  WARNING: yfinance fetch failed ({e}) — ex-dividend filter disabled.")
        return set()


def attach_ex_dividend_flag(df, ex_div_dates=None):
    """
    Tag each row with Is_Ex_Dividend (bool). If ex_div_dates is None, the
    helper loads (and caches) them via load_spy_ex_dividends(). A missing
    column on the input is treated the same as all-False by backtest_strategy.
    """
    if ex_div_dates is None:
        ex_div_dates = load_spy_ex_dividends()
    if ex_div_dates:
        norm_dates = pd.to_datetime(df['Date']).dt.normalize()
        df['Is_Ex_Dividend'] = norm_dates.isin(ex_div_dates)
    else:
        df['Is_Ex_Dividend'] = False
    return df


# ═══════════════════════════════════════════════════════════════════════
# 4. CONDITION BUILDING BLOCKS
#    Maps condition names to lambda functions over (row, df, i)
# ═══════════════════════════════════════════════════════════════════════

COND = {
    # ══════════════════════════════════════════════════════════════════
    # LOOK-AHEAD-FREE CONDITIONS
    # All indicator conditions use _Prev (yesterday's close) values,
    # because the entry decision is made at today's Open.
    # Only GapPct, DayOfWeek, PrevGreen/PrevRed are known intraday.
    # ══════════════════════════════════════════════════════════════════
    # RSI (yesterday's)
    "rsi bearish": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] > 65,
    "rsi strong": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] > 55,
    "rsi weak": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] < 40,
    # BB (yesterday's)
    "bb narrow": lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] < r.get('BB_Width_Avg_Prev', 999),
    "bb squeeze active": lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] < r.get('BB_Width_Avg_Prev', 999)*0.85,
    "bb wide": lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] > r.get('BB_Width_Avg_Prev', 0)*1.15,
    "price near bb lower": lambda r,d,i: pd.notna(r.get('BB_Lower_Prev')) and r.get('PrevClose', 0) < r['BB_Lower_Prev']*1.02,
    "price near bb upper": lambda r,d,i: pd.notna(r.get('BB_Upper_Prev')) and r.get('PrevClose', 0) > r['BB_Upper_Prev']*0.98,
    # MACD (yesterday's)
    "macd bearish": lambda r,d,i: pd.notna(r.get('MACD_Prev')) and r['MACD_Prev'] < r.get('MACD_Signal_Prev', 0),
    "macd bullish": lambda r,d,i: pd.notna(r.get('MACD_Prev')) and r['MACD_Prev'] > r.get('MACD_Signal_Prev', 0),
    # Stochastic (yesterday's)
    "stoch neutral": lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and 25 < r['Stoch_K_Prev'] < 75,
    "stoch bearish": lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] > 70,
    "stoch bullish": lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] < 30,
    # OBV — was OBV rising YESTERDAY? (Prev > Prev2)
    "obv rising": lambda r,d,i: pd.notna(r.get('OBV_Prev')) and pd.notna(r.get('OBV_Prev2')) and r['OBV_Prev'] > r['OBV_Prev2'],
    # Volume (yesterday's)
    "volume trend up": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > 1.2,
    "normal volume": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and 0.5 < r['Vol_Ratio_Prev'] < 2.0,
    "low volume": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] < 0.7,
    # ATR — was ATR expanding/contracting YESTERDAY? (Prev vs Prev2)
    "atr expanding": lambda r,d,i: pd.notna(r.get('ATR_Prev')) and pd.notna(r.get('ATR_Prev2')) and r['ATR_Prev'] > r['ATR_Prev2']*1.05,
    "atr contracting": lambda r,d,i: pd.notna(r.get('ATR_Prev')) and pd.notna(r.get('ATR_Prev2')) and r['ATR_Prev'] < r['ATR_Prev2']*0.95,
    "low volatility": lambda r,d,i: pd.notna(r.get('ATR_Pct_Prev')) and r['ATR_Pct_Prev'] < r.get('ATR_Pct_Med_Prev', 999),
    "normal volatility": lambda r,d,i: pd.notna(r.get('ATR_Pct_Prev')) and r.get('ATR_Pct_Med_Prev') is not None and abs(r['ATR_Pct_Prev']-r['ATR_Pct_Med_Prev']) < r['ATR_Pct_Med_Prev']*0.3,
    # ADX (yesterday's)
    "adx trending": lambda r,d,i: pd.notna(r.get('ADX_Prev')) and r['ADX_Prev'] > 25,
    "adx nontrending": lambda r,d,i: pd.notna(r.get('ADX_Prev')) and r['ADX_Prev'] < 20,
    # Momentum (yesterday's)
    "momentum positive": lambda r,d,i: pd.notna(r.get('Momentum_Prev')) and r['Momentum_Prev'] > 0,
    "momentum negative": lambda r,d,i: pd.notna(r.get('Momentum_Prev')) and r['Momentum_Prev'] < 0,
    "roc positive": lambda r,d,i: pd.notna(r.get('ROC_Prev')) and r['ROC_Prev'] > 0,
    # CCI / MFI / Williams (yesterday's)
    "cci bullish": lambda r,d,i: pd.notna(r.get('CCI_Prev')) and r['CCI_Prev'] > 0,
    "mfi weak": lambda r,d,i: pd.notna(r.get('MFI_Prev')) and r['MFI_Prev'] < 45,
    "mfi strong": lambda r,d,i: pd.notna(r.get('MFI_Prev')) and r['MFI_Prev'] > 55,
    "williams overbought": lambda r,d,i: pd.notna(r.get('WilliamsR_Prev')) and r['WilliamsR_Prev'] > -20,
    # Trend — PrevClose vs yesterday's SMA
    "uptrend sma20": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and r['PrevClose'] > r['SMA_20_Prev'],
    "downtrend sma20": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and r['PrevClose'] < r['SMA_20_Prev'],
    "uptrend sma50": lambda r,d,i: pd.notna(r.get('SMA_50_Prev')) and r['PrevClose'] > r['SMA_50_Prev'],
    "downtrend sma50": lambda r,d,i: pd.notna(r.get('SMA_50_Prev')) and r['PrevClose'] < r['SMA_50_Prev'],
    "strong uptrend": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and pd.notna(r.get('SMA_50_Prev')) and r['SMA_20_Prev'] > r['SMA_50_Prev'],
    "strong downtrend": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and pd.notna(r.get('SMA_50_Prev')) and r['SMA_20_Prev'] < r['SMA_50_Prev'],
    "trend alignment": lambda r,d,i: pd.notna(r.get('SMA_5_Prev')) and r['SMA_5_Prev'] > r.get('SMA_10_Prev', 999) and r.get('SMA_10_Prev', 0) > r.get('SMA_20_Prev', 999),
    "sma 5 above 10": lambda r,d,i: pd.notna(r.get('SMA_5_Prev')) and r['SMA_5_Prev'] > r.get('SMA_10_Prev', 999),
    "sma 10 above 20": lambda r,d,i: pd.notna(r.get('SMA_10_Prev')) and r['SMA_10_Prev'] > r.get('SMA_20_Prev', 999),
    "ema 8 above 21": lambda r,d,i: pd.notna(r.get('EMA_8_Prev')) and r['EMA_8_Prev'] > r.get('EMA_21_Prev', 999),
    # Gap — uses Open vs PrevClose (KNOWN at open, no change needed)
    "medium gap": lambda r,d,i: 0.5 <= r.get('AbsGapPct', 0) <= 2.0,
    "small gap": lambda r,d,i: 0.2 <= r.get('AbsGapPct', 0) < 0.8,
    "gap up": lambda r,d,i: r.get('GapPct', 0) > 0.2,
    "gap down": lambda r,d,i: r.get('GapPct', 0) < -0.2,
    # Day of week (KNOWN at open, no change needed)
    "mid week": lambda r,d,i: r.get('DayOfWeek', -1) in (1, 2, 3),
    "early week": lambda r,d,i: r.get('DayOfWeek', -1) in (0, 1),
    "late week": lambda r,d,i: r.get('DayOfWeek', -1) in (3, 4),
    "friday": lambda r,d,i: r.get('DayOfWeek', -1) == 4,
    "not monday": lambda r,d,i: r.get('DayOfWeek', 0) != 0,
    # Previous candle context (already uses shift(1) data, no change needed)
    "after green day": lambda r,d,i: r.get('PrevGreen', False),
    "after red day": lambda r,d,i: r.get('PrevRed', False),
    "after 2 red days": lambda r,d,i: r.get('ConsecRed_Prev', 0) >= 2,
    "after 3 red days": lambda r,d,i: r.get('ConsecRed_Prev', 0) >= 3,
    # VIX (yesterday's close)
    "vix low": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and r['VIX_Prev'] < 15,
    "vix moderate": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and 15 <= r['VIX_Prev'] <= 22,
    "vix high": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and r['VIX_Prev'] > 22,
    "vix rising": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_Prev2')) and r['VIX_Prev'] > r['VIX_Prev2'],
    "vix falling": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_Prev2')) and r['VIX_Prev'] < r['VIX_Prev2'],
    "vix spike": lambda r,d,i: pd.notna(r.get('VIX_Change_Pct_Prev')) and r['VIX_Change_Pct_Prev'] > 10,
    "vix drop": lambda r,d,i: pd.notna(r.get('VIX_Change_Pct_Prev')) and r['VIX_Change_Pct_Prev'] < -10,
    "vix contango": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and r['VIX_Prev'] < 18,
    "vix below avg": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_MA_Prev')) and r['VIX_Prev'] < r['VIX_MA_Prev'],
    "vix above avg": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_MA_Prev')) and r['VIX_Prev'] > r['VIX_MA_Prev'],
    # Top strategy conditions (all using yesterday's values)
    "base gap trading": lambda r,d,i: True,
    "price above bb upper": lambda r,d,i: pd.notna(r.get('BB_Upper_Prev')) and r.get('PrevClose', 0) > r['BB_Upper_Prev'],
    "price below bb lower": lambda r,d,i: pd.notna(r.get('BB_Lower_Prev')) and r.get('PrevClose', 0) < r['BB_Lower_Prev'],
    "macd cross down": lambda r,d,i: pd.notna(r.get('MACD_Prev')) and r['MACD_Prev'] < r.get('MACD_Signal_Prev', 0),
    "volume spike": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > 2.0,
    "rsi overbought 70": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] > 70,
    "rsi overbought 65": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] > 65,
    "oversold bounce": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] < 30,
    "mean reversion": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and (r['RSI_Prev'] < 35 or r['RSI_Prev'] > 65),
    "bullish engulfing": lambda r,d,i: i >= 2 and d.iloc[i-2]['Close'] < d.iloc[i-2]['Open'] and d.iloc[i-1]['Close'] > d.iloc[i-1]['Open'] and d.iloc[i-1]['Close'] > d.iloc[i-2]['Open'],
    "ma 5 10 cross": lambda r,d,i: pd.notna(r.get('SMA_5_Prev')) and r['SMA_5_Prev'] > r.get('SMA_10_Prev', 999),
    "ma20 above": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and r.get('PrevClose', 0) > r['SMA_20_Prev'],
    "not friday": lambda r,d,i: r.get('DayOfWeek', 4) != 4,
    "ma10 above": lambda r,d,i: pd.notna(r.get('SMA_10_Prev')) and r.get('PrevClose', 0) > r['SMA_10_Prev'],
    "trend following": lambda r,d,i: pd.notna(r.get('SMA_20_Prev')) and pd.notna(r.get('SMA_50_Prev')) and r['SMA_20_Prev'] > r['SMA_50_Prev'],
    "ma 10 20 cross": lambda r,d,i: pd.notna(r.get('SMA_10_Prev')) and r['SMA_10_Prev'] > r.get('SMA_20_Prev', 999),
    # HF conditions (yesterday's values)
    "vix medium": lambda r,d,i: pd.notna(r.get('VIX_Prev')) and 15 <= r['VIX_Prev'] <= 22,
    "stoch k above d": lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] > r.get('Stoch_D_Prev', 999),
    "tuesday": lambda r,d,i: r.get('DayOfWeek', -1) == 1,
    "volume price confirmation": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > 1.3,
    "after gap up": lambda r,d,i: r.get('GapPct', 0) > 0.3,
    "rising volume": lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > 1.2,
    "obv falling": lambda r,d,i: pd.notna(r.get('OBV_Prev')) and pd.notna(r.get('OBV_Prev2')) and r['OBV_Prev'] < r['OBV_Prev2'],
    "ema ribbon bullish": lambda r,d,i: pd.notna(r.get('EMA_8_Prev')) and r['EMA_8_Prev'] > r.get('EMA_21_Prev', 999),
    "rsi rising": lambda r,d,i: pd.notna(r.get('RSI_Prev')) and pd.notna(r.get('RSI_Prev2')) and r['RSI_Prev'] > r['RSI_Prev2'],
}


def make_and_fn(c1_key, c2_key):
    """Create a combined AND condition function from two condition keys."""
    fn1 = COND.get(c1_key)
    fn2 = COND.get(c2_key)
    if fn1 and fn2:
        return lambda r, d, i, f1=fn1, f2=fn2: f1(r, d, i) and f2(r, d, i)
    elif fn1:
        return fn1
    elif fn2:
        return fn2
    return None


def parse_two_conditions(desc):
    """Parse 'X And Y' from a description string into two condition keys."""
    import re
    parts = re.split(r' And ', desc, maxsplit=1)
    c1 = parts[0].strip().lower()
    c2 = parts[1].strip().lower() if len(parts) > 1 else None
    return c1, c2


# ═══════════════════════════════════════════════════════════════════════
# 4b. STRATEGY BUILDER — Reads all 302 strategy files + adds extras
# ═══════════════════════════════════════════════════════════════════════

def build_strategies():
    """
    Build ~300 strategies by scanning all strategy files for their descriptions
    and mapping each to a condition function through the COND dictionary.
    Also adds standalone strategies that don't come from files.
    """
    import re as _re
    strategies = []
    seen_names = set()

    def add(name, desc, fn):
        if name not in seen_names and fn is not None:
            strategies.append({'name': name, 'desc': desc, 'fn': fn})
            seen_names.add(name)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  AUTO-GENERATE from strategy files (gap_and_go, high_frequency, etc.)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    script_dir = Path(os.path.abspath(__file__)).parent
    strat_dir = script_dir / "strategies"

    for root, dirs, files in os.walk(strat_dir):
        for fname in sorted(files):
            if not fname.endswith('.py') or fname.startswith('__'):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, encoding='utf-8', errors='ignore') as fh:
                content = fh.read()

            m = _re.search(r'description="([^"]+)"', content)
            if not m:
                continue
            desc = m.group(1)

            # Extract strategy name
            m_name = _re.search(r'name="([^"]+)"', content)
            name = m_name.group(1) if m_name else fname.replace('.py', '')

            # Parse conditions from description
            fn = None

            # Gap & Go: "Trades gaps with X And Y"
            m_gap = _re.search(r'Trades gaps with (.+)', desc)
            if m_gap:
                c1, c2 = parse_two_conditions(m_gap.group(1))
                fn = make_and_fn(c1, c2)

            # HF: "HF - X And Y"
            m_hf = _re.search(r'HF - (.+)', desc)
            if not fn and m_hf:
                c1, c2 = parse_two_conditions(m_hf.group(1))
                fn = make_and_fn(c1, c2)

            # Top: "Gap trading - X"
            m_top = _re.search(r'Gap trading - (.+)', desc)
            if not fn and m_top:
                key = m_top.group(1).strip().lower()
                fn = COND.get(key)

            # Fallback: try description as-is
            if not fn:
                key = desc.strip().lower()
                fn = COND.get(key)

            if fn:
                add(name, desc, fn)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  HARDCODED strategies (files without descriptions + extras)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # Base strategy (no filter)
    add('Base Gap Fade (No Filter)', 'Pure gap-fade: short gap-ups, long gap-downs', lambda r,d,i: True)

    # ── Single-indicator extras (using yesterday's RSI — look-ahead-free) ──
    for thresh, label in [(30, 'Oversold (<30)'), (35, 'Weak (<35)'), (40, 'Below 40'),
                          (55, 'Strong (>55)'), (60, 'Bullish (>60)'), (65, 'Overbought (>65)'),
                          (70, 'Very Overbought (>70)')]:
        if thresh < 50:
            add(f'RSI {label}', f'RSI < {thresh}', lambda r,d,i,t=thresh: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] < t)
        else:
            add(f'RSI {label}', f'RSI > {thresh}', lambda r,d,i,t=thresh: pd.notna(r.get('RSI_Prev')) and r['RSI_Prev'] > t)

    # ── Bollinger Band extras (yesterday's BB — look-ahead-free) ──
    add('BB Squeeze (Width < Avg)', 'BB squeeze', lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] < r.get('BB_Width_Avg_Prev', 999))
    add('BB Tight Squeeze (<80% Avg)', 'Tight BB', lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] < r.get('BB_Width_Avg_Prev', 999)*0.8)
    add('BB Expansion (>120% Avg)', 'Wide BB', lambda r,d,i: pd.notna(r.get('BB_Width_Prev')) and r['BB_Width_Prev'] > r.get('BB_Width_Avg_Prev', 0)*1.2)

    # Ignore the old massive block below — jump to compact extras
    # (The strategy file scanner above already covers 266 strategies)
    _SKIP_OLD = True  # marker

    # ── VIX extras (yesterday's VIX — look-ahead-free) ──
    for lo, hi, label in [(0,13,'Very Low'), (0,15,'Low'), (13,18,'Normal'), (15,22,'Moderate'),
                          (18,25,'Elevated'), (22,35,'High'), (25,80,'Very High')]:
        add(f'VIX {label} ({lo}-{hi})', f'VIX {lo}-{hi}',
            lambda r,d,i, lo=lo, hi=hi: pd.notna(r.get('VIX_Prev')) and lo <= r['VIX_Prev'] <= hi)

    add('VIX Rising', 'VIX up vs prev', lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_Prev2')) and r['VIX_Prev']>r['VIX_Prev2'])
    add('VIX Falling', 'VIX down vs prev', lambda r,d,i: pd.notna(r.get('VIX_Prev')) and pd.notna(r.get('VIX_Prev2')) and r['VIX_Prev']<r['VIX_Prev2'])

    # ── MA Cross extras (yesterday's SMAs — look-ahead-free) ──
    for fast, slow in [(5,10),(5,20),(10,20),(10,50),(20,50),(50,200)]:
        add(f'MA {fast}/{slow} Cross', f'SMA{fast}>SMA{slow}',
            lambda r,d,i, f=fast, s=slow: pd.notna(r.get(f'SMA_{f}_Prev')) and pd.notna(r.get(f'SMA_{s}_Prev')) and r[f'SMA_{f}_Prev']>r[f'SMA_{s}_Prev'])

    # ── ATR / ADX extras (yesterday's values — look-ahead-free) ──
    add('Low Volatility', 'ATR% < median', lambda r,d,i: pd.notna(r.get('ATR_Pct_Prev')) and r['ATR_Pct_Prev'] < r.get('ATR_Pct_Med_Prev', 999))
    add('High Volatility', 'ATR% > median', lambda r,d,i: pd.notna(r.get('ATR_Pct_Prev')) and r['ATR_Pct_Prev'] > r.get('ATR_Pct_Med_Prev', 0))
    add('ATR Expanding', 'ATR growing', lambda r,d,i: pd.notna(r.get('ATR_Prev')) and pd.notna(r.get('ATR_Prev2')) and r['ATR_Prev'] > r['ATR_Prev2']*1.05)
    add('ATR Contracting', 'ATR shrinking', lambda r,d,i: pd.notna(r.get('ATR_Prev')) and pd.notna(r.get('ATR_Prev2')) and r['ATR_Prev'] < r['ATR_Prev2']*0.95)
    add('ADX Trending (>25)', 'ADX>25', lambda r,d,i: pd.notna(r.get('ADX_Prev')) and r['ADX_Prev'] > 25)
    add('ADX Range-Bound (<20)', 'ADX<20', lambda r,d,i: pd.notna(r.get('ADX_Prev')) and r['ADX_Prev'] < 20)

    # ── Day of week extras ──
    for day, name in [(0,'Monday'),(1,'Tuesday'),(2,'Wednesday'),(3,'Thursday'),(4,'Friday')]:
        add(f'{name} Only', f'{name}', lambda r,d,i, day=day: r.get('DayOfWeek') == day)
    add('Mid-Week (Tue-Thu)', 'Tue-Thu', lambda r,d,i: r.get('DayOfWeek', -1) in (1,2,3))
    add('Not Monday', 'Skip Mon', lambda r,d,i: r.get('DayOfWeek', 0) != 0)
    add('Not Friday', 'Skip Fri', lambda r,d,i: r.get('DayOfWeek', 4) != 4)

    # ── Gap size extras ──
    add('Small Gap (0.2-0.5%)', 'Small gap', lambda r,d,i: 0.2 <= r.get('AbsGapPct', 0) <= 0.5)
    add('Medium Gap (0.5-1.5%)', 'Medium gap', lambda r,d,i: 0.5 < r.get('AbsGapPct', 0) <= 1.5)
    add('Large Gap (>1.5%)', 'Large gap', lambda r,d,i: r.get('AbsGapPct', 0) > 1.5)
    add('Gap Up Only', 'Long shorts only', lambda r,d,i: r.get('GapPct', 0) > MIN_GAP_PERCENT)
    add('Gap Down Only', 'Long buys only', lambda r,d,i: r.get('GapPct', 0) < -MIN_GAP_PERCENT)

    # ── Candle pattern extras (already look-ahead-free) ──
    add('After Green Day', 'Prev green', lambda r,d,i: r.get('PrevGreen', False))
    add('After Red Day', 'Prev red', lambda r,d,i: r.get('PrevRed', False))
    add('After 2+ Red Days', '2+ red', lambda r,d,i: r.get('ConsecRed_Prev', 0) >= 2)
    add('After 3+ Red Days', '3+ red', lambda r,d,i: r.get('ConsecRed_Prev', 0) >= 3)

    # ── Volume / OBV extras (yesterday's values — look-ahead-free) ──
    add('High Volume (>1.5x)', 'Vol>1.5x', lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > 1.5)
    add('Low Volume (<0.7x)', 'Vol<0.7x', lambda r,d,i: pd.notna(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] < 0.7)
    add('OBV Rising', 'OBV up', lambda r,d,i: pd.notna(r.get('OBV_Prev')) and pd.notna(r.get('OBV_Prev2')) and r['OBV_Prev'] > r['OBV_Prev2'])
    add('MACD Bearish', 'MACD<Signal', lambda r,d,i: pd.notna(r.get('MACD_Prev')) and r['MACD_Prev'] < r.get('MACD_Signal_Prev', 0))
    add('MACD Bullish', 'MACD>Signal', lambda r,d,i: pd.notna(r.get('MACD_Prev')) and r['MACD_Prev'] > r.get('MACD_Signal_Prev', 0))

    # ── Stochastic extras (yesterday's — look-ahead-free) ──
    add('Stoch Overbought (K>80)', 'Stoch>80', lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] > 80)
    add('Stoch Oversold (K<20)', 'Stoch<20', lambda r,d,i: pd.notna(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] < 20)

    # ── CCI / MFI / Williams extras (yesterday's — look-ahead-free) ──
    add('CCI Bullish (>0)', 'CCI>0', lambda r,d,i: pd.notna(r.get('CCI_Prev')) and r['CCI_Prev'] > 0)
    add('CCI Overbought (>100)', 'CCI>100', lambda r,d,i: pd.notna(r.get('CCI_Prev')) and r['CCI_Prev'] > 100)
    add('MFI Weak (<45)', 'MFI<45', lambda r,d,i: pd.notna(r.get('MFI_Prev')) and r['MFI_Prev'] < 45)
    add('MFI Strong (>55)', 'MFI>55', lambda r,d,i: pd.notna(r.get('MFI_Prev')) and r['MFI_Prev'] > 55)
    add('Williams OB (>-20)', 'WR>-20', lambda r,d,i: pd.notna(r.get('WilliamsR_Prev')) and r['WilliamsR_Prev'] > -20)
    add('Williams OS (<-80)', 'WR<-80', lambda r,d,i: pd.notna(r.get('WilliamsR_Prev')) and r['WilliamsR_Prev'] < -80)

    return strategies


# ═# 5. BACKTESTING ENGINE (with commissions & slippage)
# ═══════════════════════════════════════════════════════════════════════

def backtest_strategy(df, condition_fn, initial_capital=INITIAL_CAPITAL, skip_ex_dividend=False):
    """
    Gap-fade backtest — institutional grade:
    - Fixed $0.05/share slippage (realistic SPY Market-on-Open)
    - TP = ATR_TP_MULT × ATR (volatility-scaled target)
    - SL = ATR_SL_MULT × ATR (wider stop = breathing room for morning whip)
    - Pessimistic execution: if BOTH TP and SL hit in same candle,
      assume SL was hit first (worst case — non-negotiable)
    - skip_ex_dividend: when True, rows tagged Is_Ex_Dividend are skipped
      (ex-div mechanical gaps are not tradable signals). Requires
      attach_ex_dividend_flag() to have been called on df beforehand.
    """
    trades = []
    start_idx = 50
    has_exdiv_col = 'Is_Ex_Dividend' in df.columns

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        gap_pct = row.get('GapPct', 0)

        if pd.isna(gap_pct) or abs(gap_pct) < MIN_GAP_PERCENT or abs(gap_pct) > MAX_GAP_PERCENT:
            continue

        if skip_ex_dividend and has_exdiv_col and bool(row.get('Is_Ex_Dividend', False)):
            continue

        try:
            if not condition_fn(row, df, i):
                continue
        except Exception:
            continue

        atr = row.get('ATR_Prev', None)
        if atr is None or pd.isna(atr) or atr <= 0:
            continue

        entry_price = row['Open']
        slip = SLIPPAGE_PER_SHARE
        current_capital = initial_capital

        # --- VOLATILITY-BASED POSITION SIZING ---
        MAX_ACCEPTABLE_DRAWDOWN = 0.15  # 15% max account drop tolerance
        MAX_CONSECUTIVE_LOSSES = 10     # from binomial probability of win rate
        dynamic_risk_pct = MAX_ACCEPTABLE_DRAWDOWN / MAX_CONSECUTIVE_LOSSES
        max_risk_dollars = current_capital * dynamic_risk_pct
        risk_per_share = (ATR_SL_MULT * atr) + (slip * 2)
        ideal_shares = int(max_risk_dollars / risk_per_share) if risk_per_share > 0 else 0
        max_possible_shares = int(current_capital / entry_price)
        shares = min(ideal_shares, max_possible_shares)
        if shares == 0:
            continue
        # -----------------------------------------

        if gap_pct > 0:  # Gap up -> SHORT
            direction = 'SHORT'
            entry_adj = entry_price - slip            # sell at worse (lower) price
            tp = entry_adj - ATR_TP_MULT * atr        # target below entry
            sl = entry_adj + ATR_SL_MULT * atr        # stop above entry

            tp_hit = row['Low'] <= tp
            sl_hit = row['High'] >= sl

            if tp_hit and sl_hit:
                exit_raw = sl                         # PESSIMISTIC
            elif tp_hit:
                exit_raw = tp
            elif sl_hit:
                exit_raw = sl
            else:
                exit_raw = row['Close']

            exit_adj = exit_raw + slip                # buy back at worse price
            gross_pnl = shares * (entry_adj - exit_adj)

        else:  # Gap down -> LONG
            direction = 'LONG'
            entry_adj = entry_price + slip            # buy at worse price
            tp = entry_adj + ATR_TP_MULT * atr        # target above entry
            sl = entry_adj - ATR_SL_MULT * atr        # stop below entry

            tp_hit = row['High'] >= tp
            sl_hit = row['Low'] <= sl

            if tp_hit and sl_hit:
                exit_raw = sl                         # PESSIMISTIC
            elif tp_hit:
                exit_raw = tp
            elif sl_hit:
                exit_raw = sl
            else:
                exit_raw = row['Close']

            exit_adj = exit_raw - slip
            gross_pnl = shares * (exit_adj - entry_adj)

        if shares == 0:
            continue

        entry_comm = calc_commission(shares, entry_adj, is_sell=(direction == 'SHORT'))
        exit_comm = calc_commission(shares, exit_adj, is_sell=(direction == 'LONG'))
        total_comm = entry_comm + exit_comm
        net_pnl = gross_pnl - total_comm

        trades.append({
            'date': row['Date'], 'direction': direction,
            'entry': entry_adj, 'exit': exit_adj, 'shares': shares,
            'gross_pnl': gross_pnl, 'commission': total_comm,
            'net_pnl': net_pnl, 'gap_pct': gap_pct,
        })

    return trades


# ═══════════════════════════════════════════════════════════════════════
# 6. PROFESSIONAL KPI CALCULATOR
# ═══════════════════════════════════════════════════════════════════════

def calculate_kpis(trades, initial_capital=INITIAL_CAPITAL):
    """Calculate professional trading KPIs from trade list."""
    if not trades:
        return None

    tdf = pd.DataFrame(trades)
    n = len(tdf)
    net_pnls = tdf['net_pnl']
    gross_pnls = tdf['gross_pnl']

    # Win/Loss
    winners = tdf[net_pnls > 0]
    losers = tdf[net_pnls < 0]
    n_win = len(winners)
    n_lose = len(losers)

    total_net = net_pnls.sum()
    total_gross = gross_pnls.sum()
    total_comm = tdf['commission'].sum()

    win_rate = (n_win / n * 100) if n > 0 else 0
    avg_win = winners['net_pnl'].mean() if n_win > 0 else 0
    avg_loss = losers['net_pnl'].mean() if n_lose > 0 else 0

    # Profit Factor
    gross_profit = winners['net_pnl'].sum() if n_win > 0 else 0
    gross_loss = abs(losers['net_pnl'].sum()) if n_lose > 0 else 0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float('inf') if gross_profit > 0 else 0)

    # Max Drawdown
    equity = initial_capital + net_pnls.cumsum()
    running_max = equity.expanding().max()
    drawdown = equity - running_max
    max_dd_dollar = drawdown.min()
    max_dd_pct = (drawdown / running_max).min() * 100

    # Sharpe Ratio (annualized, assume ~252 trading days)
    if n > 1:
        returns = net_pnls / initial_capital
        sharpe = np.sqrt(252) * returns.mean() / (returns.std() + 1e-10)
    else:
        sharpe = 0

    # ROI
    roi = (total_net / initial_capital) * 100

    return {
        'total_trades': n,
        'winning_trades': n_win,
        'losing_trades': n_lose,
        'win_rate': round(win_rate, 2),
        'gross_profit': round(total_gross, 2),
        'total_commission': round(total_comm, 2),
        'net_profit': round(total_net, 2),
        'roi_pct': round(roi, 2),
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'profit_factor': round(profit_factor, 2),
        'sharpe_ratio': round(sharpe, 3),
        'max_dd_dollar': round(max_dd_dollar, 2),
        'max_dd_pct': round(max_dd_pct, 2),
        'avg_pnl_per_trade': round(total_net / n, 2),
        'final_equity': round(initial_capital + total_net, 2),
    }


# ═══════════════════════════════════════════════════════════════════════
# 7. MAIN RUNNER
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 90)
    print("  SPY GAP TRADING — PROFESSIONAL BACKTESTER")
    print("  IBKR Tiered Commissions | Realistic Slippage | Full KPIs")
    print("=" * 90)

    # Load data
    print("\nLoading and computing indicators...")
    df = load_and_prepare_data()
    print(f"Data: {len(df)} days, {df.Date.min().date()} to {df.Date.max().date()}")
    print(f"SPY: ${df.Close.iloc[0]:.2f} -> ${df.Close.iloc[-1]:.2f}")

    # Buy & Hold benchmark
    bh_return = ((df.Close.iloc[-1] / df.Close.iloc[0]) - 1) * 100
    bh_shares = int(INITIAL_CAPITAL / df.Close.iloc[0])
    bh_profit = bh_shares * (df.Close.iloc[-1] - df.Close.iloc[0])
    bh_comm = calc_commission(bh_shares, df.Close.iloc[0]) + calc_commission(bh_shares, df.Close.iloc[-1], is_sell=True)
    bh_net = bh_profit - bh_comm
    print(f"\nBENCHMARK: Buy & Hold SPY = +{bh_return:.1f}% (${bh_net:,.2f} net on ${INITIAL_CAPITAL:,})")
    print(f"\n  IBKR Tiered Commissions (verified March 2026):")
    print(f"    Base:       ${COMMISSION_PER_SHARE}/share (min ${COMMISSION_MIN_ORDER}/order, max 1%)")
    print(f"    Clearing:   ${NSCC_CLEARING}/share (NSCC/DTC)")
    print(f"    SEC Fee:    ${SEC_FEE_RATE*1e6:.2f} per $1M sold")
    print(f"    FINRA TAF:  ${FINRA_TAF}/share sold (cap $9.79)")
    print(f"    Slippage:   ${SLIPPAGE_PER_SHARE}/share per side (SPY realistic worst-case)")
    print(f"    ATR TP/SL:  {ATR_TP_MULT}x / {ATR_SL_MULT}x ATR (asymmetric, pessimistic execution)")

    # Build strategies
    strategies = build_strategies()
    print(f"\nRunning {len(strategies)} strategies...")
    print("-" * 90)

    # Run all
    results = []
    for idx, strat in enumerate(strategies):
        trades = backtest_strategy(df, strat['fn'])
        kpis = calculate_kpis(trades)
        if kpis and kpis['total_trades'] > 0:
            kpis['strategy'] = strat['name']
            kpis['description'] = strat['desc']
            results.append(kpis)
            print(f"  [{idx+1:3d}/{len(strategies)}] {strat['name']:42s} | "
                  f"{kpis['total_trades']:4d} trades | "
                  f"{kpis['win_rate']:5.1f}% win | "
                  f"Net ${kpis['net_profit']:>10,.2f} | "
                  f"Sharpe {kpis['sharpe_ratio']:6.2f} | "
                  f"DD {kpis['max_dd_pct']:6.1f}%")
        else:
            print(f"  [{idx+1:3d}/{len(strategies)}] {strat['name']:42s} | 0 trades (conditions too restrictive)")

    # Create results DataFrame
    rdf = pd.DataFrame(results)
    if rdf.empty:
        print("\nNo strategies produced trades.")
        return

    # ── SUMMARY ──
    print("\n" + "=" * 90)
    print("  RESULTS SUMMARY")
    print("=" * 90)
    print(f"\n  Strategies tested:     {len(strategies)}")
    print(f"  Strategies with trades: {len(rdf)}")
    print(f"  Buy & Hold benchmark:  +{bh_return:.1f}% (${bh_net:,.2f} net)")

    # Top 10 by Net Profit
    print(f"\n{'─'*90}")
    print("  TOP 10 BY NET PROFIT (after commissions & slippage)")
    print(f"{'─'*90}")
    cols = ['strategy', 'total_trades', 'win_rate', 'net_profit', 'sharpe_ratio', 'max_dd_pct', 'profit_factor']
    top_profit = rdf.nlargest(10, 'net_profit')
    for _, r in top_profit.iterrows():
        beat = "BEATS B&H" if r['net_profit'] > bh_net else ""
        print(f"  {r['strategy']:42s} | {r['total_trades']:4d} tr | "
              f"{r['win_rate']:5.1f}% | Net ${r['net_profit']:>9,.2f} | "
              f"PF {r['profit_factor']:5.2f} | Sharpe {r['sharpe_ratio']:5.2f} | "
              f"DD {r['max_dd_pct']:5.1f}% {beat}")

    # Top 10 by Sharpe
    print(f"\n{'─'*90}")
    print("  TOP 10 BY SHARPE RATIO (risk-adjusted return)")
    print(f"{'─'*90}")
    valid_sharpe = rdf[rdf['sharpe_ratio'] > 0]
    if len(valid_sharpe) > 0:
        top_sharpe = valid_sharpe.nlargest(10, 'sharpe_ratio')
        for _, r in top_sharpe.iterrows():
            print(f"  {r['strategy']:42s} | {r['total_trades']:4d} tr | "
                  f"Sharpe {r['sharpe_ratio']:5.2f} | Net ${r['net_profit']:>9,.2f} | "
                  f"PF {r['profit_factor']:5.2f} | DD {r['max_dd_pct']:5.1f}%")

    # Top 10 by Profit Factor
    print(f"\n{'─'*90}")
    print("  TOP 10 BY PROFIT FACTOR (gross profit / gross loss)")
    print(f"{'─'*90}")
    valid_pf = rdf[(rdf['profit_factor'] > 0) & (rdf['profit_factor'] < 100)]
    if len(valid_pf) > 0:
        top_pf = valid_pf.nlargest(10, 'profit_factor')
        for _, r in top_pf.iterrows():
            print(f"  {r['strategy']:42s} | {r['total_trades']:4d} tr | "
                  f"PF {r['profit_factor']:5.2f} | Win {r['win_rate']:5.1f}% | "
                  f"Avg W ${r['avg_win']:>7,.2f} / Avg L ${r['avg_loss']:>7,.2f}")

    # Lowest Drawdown
    print(f"\n{'─'*90}")
    print("  TOP 10 LOWEST MAX DRAWDOWN (safest strategies)")
    print(f"{'─'*90}")
    profitable = rdf[rdf['net_profit'] > 0].copy()
    if len(profitable) > 0:
        low_dd = profitable.nlargest(10, 'max_dd_pct')  # Closest to 0 (least negative)
        for _, r in low_dd.iterrows():
            print(f"  {r['strategy']:42s} | Net ${r['net_profit']:>9,.2f} | "
                  f"DD {r['max_dd_pct']:5.1f}% (${r['max_dd_dollar']:>8,.2f}) | "
                  f"Win {r['win_rate']:5.1f}%")

    # Overall stats
    print(f"\n{'─'*90}")
    print("  OVERALL STATISTICS")
    print(f"{'─'*90}")
    print(f"  Profitable strategies:  {len(rdf[rdf['net_profit'] > 0])} / {len(rdf)} "
          f"({len(rdf[rdf['net_profit'] > 0])/len(rdf)*100:.0f}%)")
    print(f"  Beat Buy&Hold:          {len(rdf[rdf['net_profit'] > bh_net])} / {len(rdf)}")
    print(f"  Avg Net Profit:         ${rdf['net_profit'].mean():,.2f}")
    print(f"  Avg Sharpe Ratio:       {rdf['sharpe_ratio'].mean():.3f}")
    print(f"  Avg Win Rate:           {rdf['win_rate'].mean():.1f}%")
    print(f"  Total Commissions Paid: ${rdf['total_commission'].sum():,.2f}")

    # Save to CSV
    script_dir = Path(os.path.abspath(__file__)).parent
    results_dir = script_dir / "results"
    results_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = results_dir / f"gap_strategies_professional_{ts}.csv"
    rdf.to_csv(csv_path, index=False)
    print(f"\n  Results saved: {csv_path}")

    print("\n" + "=" * 90)
    print("  BACKTEST COMPLETE")
    print("=" * 90)

    return rdf


# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
#               FAST ENGINE  (Numba JIT + compute-once-filter-many)
# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
#
# The functions below are the "fast path": they produce exactly the same
# trade results as `backtest_strategy()` above, but 100–200× faster.
# Strategy of the speedup:
#
#   1. Every strategy, on any given day, produces the SAME per-share
#      trade (same gap direction, same ATR-based TP/SL, same position
#      size — because `current_capital` is reset to `INITIAL_CAPITAL`
#      every trade). So compute the full trade-table ONCE across all
#      gap days, then each strategy just *filters* to the days it fires.
#
#   2. The per-row trade math (_compute_trades_core) is compiled to
#      machine code by Numba. Pure Python fallback when Numba is missing.
#
#   3. Pandas Series access is replaced with dict access (50× faster
#      for lambda conditions).
#
# Public API:  build_universal_trade_table(df)
#              fast_golden_run(df, strategies, cache_dir, cache_prefix="golden")
#              verify_against_original(df, strategies, n_sample=20)
# ═══════════════════════════════════════════════════════════════════════


@njit(cache=True)
def _compute_trades_core(open_arr, high_arr, low_arr, close_arr,
                         atr_arr, gap_pct_arr, exdiv_arr,
                         capital, slip, atr_tp, atr_sl,
                         min_gap, max_gap,
                         comm_per_share, comm_min, comm_max_pct,
                         nscc_rate, sec_rate, finra_rate):
    """
    Compute trade results for every row. Compiled to machine code by Numba.

    Returns parallel arrays:
      net_pnl, gross_pnl, shares, direction, valid,
      entry_adj, exit_adj, commission
    """
    n = len(open_arr)
    net_pnl = np.zeros(n, dtype=np.float64)
    gross_pnl = np.zeros(n, dtype=np.float64)
    shares = np.zeros(n, dtype=np.int64)
    direction = np.zeros(n, dtype=np.int8)   # 1=LONG, -1=SHORT
    valid = np.zeros(n, dtype=np.bool_)
    entry_adj = np.zeros(n, dtype=np.float64)
    exit_adj = np.zeros(n, dtype=np.float64)
    commission = np.zeros(n, dtype=np.float64)

    max_dd = 0.15
    max_consec = 10.0
    risk_pct = max_dd / max_consec

    for i in range(n):
        gp = gap_pct_arr[i]
        atr = atr_arr[i]

        # ── Skip invalid rows ──
        if np.isnan(gp) or abs(gp) < min_gap or abs(gp) > max_gap:
            continue
        if np.isnan(atr) or atr <= 0.0:
            continue
        if exdiv_arr[i]:
            continue

        entry = open_arr[i]
        if np.isnan(entry) or entry <= 0.0:
            continue

        # ── Position sizing (volatility-based) ──
        risk_per_share = (atr_sl * atr) + (slip * 2.0)
        max_risk = capital * risk_pct
        if risk_per_share > 0.0:
            ideal = int(max_risk / risk_per_share)
        else:
            ideal = 0
        max_poss = int(capital / entry)
        sh = min(ideal, max_poss)
        if sh <= 0:
            continue

        shares[i] = sh
        valid[i] = True

        # ── Trade execution ──
        if gp > 0.0:  # Gap up → SHORT (fade)
            direction[i] = -1
            e_adj = entry - slip
            tp = e_adj - atr_tp * atr
            sl = e_adj + atr_sl * atr
            tp_hit = low_arr[i] <= tp
            sl_hit = high_arr[i] >= sl

            if tp_hit and sl_hit:
                exit_raw = sl           # pessimistic
            elif tp_hit:
                exit_raw = tp
            elif sl_hit:
                exit_raw = sl
            else:
                exit_raw = close_arr[i]

            x_adj = exit_raw + slip     # buy back at worse price
            gp_pnl = sh * (e_adj - x_adj)

        else:  # Gap down → LONG (fade)
            direction[i] = 1
            e_adj = entry + slip
            tp = e_adj + atr_tp * atr
            sl = e_adj - atr_sl * atr
            tp_hit = high_arr[i] >= tp
            sl_hit = low_arr[i] <= sl

            if tp_hit and sl_hit:
                exit_raw = sl           # pessimistic
            elif tp_hit:
                exit_raw = tp
            elif sl_hit:
                exit_raw = sl
            else:
                exit_raw = close_arr[i]

            x_adj = exit_raw - slip
            gp_pnl = sh * (x_adj - e_adj)

        entry_adj[i] = e_adj
        exit_adj[i] = x_adj
        gross_pnl[i] = gp_pnl

        # ── Commission (IBKR tiered) ──
        tv_entry = sh * e_adj
        c_entry = max(sh * comm_per_share, comm_min)
        c_entry = min(c_entry, tv_entry * comm_max_pct)
        c_entry += min(sh * nscc_rate, tv_entry * 0.005)

        tv_exit = sh * x_adj
        c_exit = max(sh * comm_per_share, comm_min)
        c_exit = min(c_exit, tv_exit * comm_max_pct)
        c_exit += min(sh * nscc_rate, tv_exit * 0.005)

        # Sell-side regulatory fees
        if direction[i] == -1:  # SHORT: entry is sell
            sell_val = tv_entry
        else:                   # LONG: exit is sell
            sell_val = tv_exit
        sec_fee = sell_val * sec_rate
        finra_fee = min(sh * finra_rate, 9.79)

        total_comm = c_entry + c_exit + sec_fee + finra_fee
        commission[i] = total_comm
        net_pnl[i] = gp_pnl - total_comm

    return net_pnl, gross_pnl, shares, direction, valid, entry_adj, exit_adj, commission


def build_universal_trade_table(df):
    """
    Compute the trade result for every row in df using Numba.
    Returns (trade_table DataFrame, gap_indices array).

    The trade_table contains one row per valid gap day with all trade
    details (entry, exit, shares, pnl, commission). These are IDENTICAL
    for all strategies — the only variable is WHICH days each strategy fires.
    """
    t0 = datetime.now()

    open_arr = df['Open'].values.astype(np.float64)
    high_arr = df['High'].values.astype(np.float64)
    low_arr = df['Low'].values.astype(np.float64)
    close_arr = df['Close'].values.astype(np.float64)
    atr_arr = df['ATR_Prev'].values.astype(np.float64)
    gap_pct_arr = df['GapPct'].values.astype(np.float64)

    if 'Is_Ex_Dividend' in df.columns:
        exdiv_arr = df['Is_Ex_Dividend'].values.astype(np.bool_)
    else:
        exdiv_arr = np.zeros(len(df), dtype=np.bool_)

    # Warmup: skip first 50 rows for indicator stabilization
    open_arr[:50] = np.nan

    (net_pnl, gross_pnl, shares, direction, valid,
     entry_adj, exit_adj, commission) = _compute_trades_core(
        open_arr, high_arr, low_arr, close_arr,
        atr_arr, gap_pct_arr, exdiv_arr,
        float(INITIAL_CAPITAL), float(SLIPPAGE_PER_SHARE),
        float(ATR_TP_MULT), float(ATR_SL_MULT),
        float(MIN_GAP_PERCENT), float(MAX_GAP_PERCENT),
        float(COMMISSION_PER_SHARE), float(COMMISSION_MIN_ORDER),
        float(COMMISSION_MAX_PCT), float(NSCC_CLEARING),
        float(SEC_FEE_RATE), float(FINRA_TAF),
    )

    gap_indices = np.where(valid)[0]

    dir_map = {-1: 'SHORT', 1: 'LONG'}
    trade_table = pd.DataFrame({
        'date': df['Date'].values[gap_indices],
        'direction': [dir_map.get(int(direction[i]), 'LONG') for i in gap_indices],
        'entry': entry_adj[gap_indices],
        'exit': exit_adj[gap_indices],
        'shares': shares[gap_indices],
        'gross_pnl': gross_pnl[gap_indices],
        'commission': commission[gap_indices],
        'net_pnl': net_pnl[gap_indices],
        'gap_pct': gap_pct_arr[gap_indices],
    })

    elapsed = (datetime.now() - t0).total_seconds()
    label = "Numba JIT" if HAS_NUMBA else "pure Python"
    print(f"  Universal trade table: {len(trade_table)} gap-day trades "
          f"computed in {elapsed:.3f}s ({label})")

    return trade_table, gap_indices


def fast_golden_run(df, strategies, cache_dir, cache_prefix="golden"):
    """
    Golden run using compute-once-filter-many architecture.

    1. Compute universal trade table (Numba, ~3ms — or first-call compile ~2s)
    2. Pre-build gap-day row dicts for fast lambda evaluation
    3. For each strategy, evaluate condition on gap days → filter trades
    4. Assemble ledger DataFrame
    5. Cache as pickle

    ~2–5 seconds for 5,000 strategies with Numba (vs ~20 min pure Python).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Check cache ──
    pkl_files = sorted(glob.glob(str(cache_dir / f"{cache_prefix}_*.pkl")))
    if pkl_files:
        latest = pkl_files[-1]
        print(f"  Found cached ledger: {os.path.basename(latest)}")
        ledger = pd.read_pickle(latest)
        n_strats = ledger['strategy'].nunique()
        print(f"  Loaded {len(ledger):,} trades across {n_strats} strategies")
        if n_strats >= len(strategies) * 0.95:
            return ledger
        print(f"  Cache has {n_strats} but need {len(strategies)} — rebuilding...")

    print(f"\n  FAST GOLDEN RUN: {len(strategies)} strategies")
    t0_total = datetime.now()

    # ── Step 1: Universal trade table (Numba) ────────────────────────
    trade_table, gap_indices = build_universal_trade_table(df)
    n_gap_days = len(gap_indices)

    if n_gap_days == 0:
        print("  WARNING: No valid gap days found")
        return pd.DataFrame()

    # ── Step 2: Pre-build row dicts (50x faster than pandas Series) ──
    t1 = datetime.now()
    gap_df = df.iloc[gap_indices]
    gap_dicts = gap_df.to_dict('records')
    print(f"  Pre-built {len(gap_dicts)} row dicts in "
          f"{(datetime.now() - t1).total_seconds():.3f}s")

    # ── Step 3: Evaluate conditions + filter trades ──────────────────
    t2 = datetime.now()
    all_trades = []
    n_total_trades = 0

    tt_dates = trade_table['date'].values
    tt_dirs = trade_table['direction'].values
    tt_entries = trade_table['entry'].values
    tt_exits = trade_table['exit'].values
    tt_shares = trade_table['shares'].values
    tt_gross = trade_table['gross_pnl'].values
    tt_comm = trade_table['commission'].values
    tt_net = trade_table['net_pnl'].values
    tt_gap = trade_table['gap_pct'].values

    for si, strat in enumerate(strategies):
        fn = strat['fn']
        name = strat['name']
        desc = strat.get('desc', '')

        for j in range(n_gap_days):
            try:
                if fn(gap_dicts[j], df, int(gap_indices[j])):
                    all_trades.append((
                        tt_dates[j], tt_dirs[j],
                        tt_entries[j], tt_exits[j], tt_shares[j],
                        tt_gross[j], tt_comm[j], tt_net[j], tt_gap[j],
                        name, desc,
                    ))
                    n_total_trades += 1
            except Exception:
                pass

        if (si + 1) % 1000 == 0:
            elapsed = (datetime.now() - t2).total_seconds()
            rate = (si + 1) / elapsed
            eta = (len(strategies) - si - 1) / rate
            print(f"    [{si+1:5d}/{len(strategies)}] "
                  f"{n_total_trades:,} trades, "
                  f"{elapsed:.1f}s elapsed, ~{eta:.0f}s remaining "
                  f"({rate:.0f} strats/sec)")

    eval_time = (datetime.now() - t2).total_seconds()
    print(f"  Condition evaluation: {len(strategies)} strategies × "
          f"{n_gap_days} gap days in {eval_time:.1f}s "
          f"({len(strategies) * n_gap_days / eval_time / 1e6:.1f}M evals/sec)")

    # ── Step 4: Build ledger DataFrame ───────────────────────────────
    if all_trades:
        ledger = pd.DataFrame(all_trades, columns=[
            'date', 'direction', 'entry', 'exit', 'shares',
            'gross_pnl', 'commission', 'net_pnl', 'gap_pct',
            'strategy', 'description',
        ])
        ledger['date'] = pd.to_datetime(ledger['date'])
    else:
        ledger = pd.DataFrame()

    n_strats = ledger['strategy'].nunique() if len(ledger) > 0 else 0
    total_time = (datetime.now() - t0_total).total_seconds()
    print(f"  Golden Run complete: {len(ledger):,} trades across "
          f"{n_strats} strategies in {total_time:.1f}s")

    # ── Step 5: Cache ────────────────────────────────────────────────
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    pkl_path = cache_dir / f"{cache_prefix}_{ts}.pkl"
    ledger.to_pickle(pkl_path)
    print(f"  Cached: {pkl_path.name}")

    return ledger


def verify_against_original(df, strategies, n_sample=20):
    """
    Run a sample of strategies through both the reference and fast engines.
    Verify that net_pnl values match within floating-point tolerance.
    """
    trade_table, gap_indices = build_universal_trade_table(df)
    gap_dicts = df.iloc[gap_indices].to_dict('records')

    tt_net = trade_table['net_pnl'].values
    n_gap = len(gap_indices)

    import random
    sample = random.sample(strategies, min(n_sample, len(strategies)))

    mismatches = 0
    max_diff = 0.0

    for strat in sample:
        fn = strat['fn']

        fast_trades = []
        for j in range(n_gap):
            try:
                if fn(gap_dicts[j], df, int(gap_indices[j])):
                    fast_trades.append(tt_net[j])
            except Exception:
                pass

        orig_trades = backtest_strategy(df, fn, skip_ex_dividend=True)
        orig_pnls = [t['net_pnl'] for t in orig_trades]

        if len(fast_trades) != len(orig_pnls):
            print(f"  MISMATCH: {strat['name']} — {len(fast_trades)} fast vs {len(orig_pnls)} orig trades")
            mismatches += 1
            continue

        for ft, ot in zip(fast_trades, orig_pnls):
            diff = abs(ft - ot)
            if diff > max_diff:
                max_diff = diff
            if diff > 0.02:
                mismatches += 1

    if mismatches == 0:
        print(f"  VERIFIED: {len(sample)} strategies match "
              f"(max diff: ${max_diff:.4f})")
    else:
        print(f"  WARNING: {mismatches} mismatches found "
              f"(max diff: ${max_diff:.4f})")

    return mismatches == 0


if __name__ == "__main__":
    main()
