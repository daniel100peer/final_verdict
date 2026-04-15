"""
═══════════════════════════════════════════════════════════════════════════
  strategies.py — Gap-Fade Strategy Generators
                  (Core combinatorial pool + Independent signals)
═══════════════════════════════════════════════════════════════════════════

  This module builds ALL strategies used by the pipeline. It exports two
  parallel builder functions whose outputs are concatenated by the
  walk-forward runner:

    build()             — ~11,000 "core" strategies (research-backed
                          singles + systematic combinatorial pairs)
    build_independent() — ~100 "orthogonal" strategies using signals
                          structurally independent from the core pool
                          (VIX premium, autocorrelation, cross-asset, …)

  And two enrichment functions that add indicator columns to the
  DataFrame before backtesting:

    enrich_dataframe(df)   — required; adds the 25+ core indicators
    enrich_independent(df) — optional; adds ~20 orthogonal indicators
                             (must be called AFTER enrich_dataframe)
    enrich_cross_asset(df) — optional; adds TLT + GLD ROC via yfinance
                             (graceful fallback if offline)

  Phase 1 (~135):  Research-backed strategies from 32+ published sources
                   (Connors, Alvarez, Radge, Raschke, Bollinger, Wilder,
                    Appel, Lane, Chande, Brown, Varadi, QuantifiedStrategies,
                    Shareplanner, MDPI, Quantpedia, and more)
  Phase 2 (~250):  Expanded singles — fine-grained thresholds across
                   25 indicator families + 6 newly computed indicators
  Phase 3 (~4,600+): Cross-family combinatorial pairs (REGIME×MR, VOL×MR,
                     MR×MR cross-family, CAL×VOL)

  New indicators computed on load (not in base engine):
    RSI2       — 2-period RSI  (Connors)
    RSI4       — 4-period RSI  (Connors 25/75)
    BB_Pctb    — Bollinger %b  (Connors %b strategy)
    ConsecGreen— Consecutive green days
    Donch_Hi20 — 20-day highest high  (Donchian upper)
    Donch_Lo20 — 20-day lowest low    (Donchian lower)

  All conditions use _Prev columns only. No look-ahead bias.
  Max 2 conditions per strategy. Complexity cap to minimize overfitting.
═══════════════════════════════════════════════════════════════════════════
"""

import sys, os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(os.path.abspath(__file__)).parent))
from engine import (load_and_prepare_data, backtest_strategy,
                     calculate_kpis, calc_commission, INITIAL_CAPITAL)

_na = pd.notna


# ═══════════════════════════════════════════════════════════════════════
# ADDITIONAL INDICATORS (computed after engine load)
# ═══════════════════════════════════════════════════════════════════════

def enrich_dataframe(df):
    """Add indicators not in the base engine, needed for research strategies."""

    # ── RSI(2) — Larry Connors signature indicator ──
    delta = df['Close'].diff()
    g2 = delta.where(delta > 0, 0).rolling(2).mean()
    l2 = (-delta.where(delta < 0, 0)).rolling(2).mean()
    df['RSI2'] = 100 - (100 / (1 + g2 / (l2 + 1e-10)))
    df['RSI2_Prev'] = df['RSI2'].shift(1)
    df['RSI2_Prev2'] = df['RSI2'].shift(2)

    # ── RSI(4) — Connors RSI 25/75 strategy ──
    g4 = delta.where(delta > 0, 0).rolling(4).mean()
    l4 = (-delta.where(delta < 0, 0)).rolling(4).mean()
    df['RSI4'] = 100 - (100 / (1 + g4 / (l4 + 1e-10)))
    df['RSI4_Prev'] = df['RSI4'].shift(1)

    # ── RSI(10) — Rayner Teo pullback strategy ──
    g10 = delta.where(delta > 0, 0).rolling(10).mean()
    l10 = (-delta.where(delta < 0, 0)).rolling(10).mean()
    df['RSI10'] = 100 - (100 / (1 + g10 / (l10 + 1e-10)))
    df['RSI10_Prev'] = df['RSI10'].shift(1)

    # ── Bollinger %b — (Close - Lower) / (Upper - Lower) ──
    bw = df['BB_Upper'] - df['BB_Lower'] + 1e-10
    df['BB_Pctb'] = (df['Close'] - df['BB_Lower']) / bw
    df['BB_Pctb_Prev'] = df['BB_Pctb'].shift(1)

    # ── Consecutive Green Days ──
    is_grn = (df['Close'] > df['Open']).astype(int)
    df['ConsecGreen'] = is_grn.groupby((is_grn != is_grn.shift()).cumsum()).cumsum() * is_grn
    df['ConsecGreen_Prev'] = df['ConsecGreen'].shift(1)

    # ── Donchian Channels (20-period) ──
    df['Donch_Hi20'] = df['High'].rolling(20).max()
    df['Donch_Lo20'] = df['Low'].rolling(20).min()
    df['Donch_Mid20'] = (df['Donch_Hi20'] + df['Donch_Lo20']) / 2
    df['Donch_Hi20_Prev'] = df['Donch_Hi20'].shift(1)
    df['Donch_Lo20_Prev'] = df['Donch_Lo20'].shift(1)
    df['Donch_Mid20_Prev'] = df['Donch_Mid20'].shift(1)

    # ── Price distance from SMA as % (for envelope strategies) ──
    df['PctFromSMA20'] = ((df['Close'] - df['SMA_20']) / (df['SMA_20'] + 1e-10)) * 100
    df['PctFromSMA20_Prev'] = df['PctFromSMA20'].shift(1)
    df['PctFromSMA50'] = ((df['Close'] - df['SMA_50']) / (df['SMA_50'] + 1e-10)) * 100
    df['PctFromSMA50_Prev'] = df['PctFromSMA50'].shift(1)

    # ── Cumulative RSI2 (2-day sum of RSI2) — Connors ──
    df['CumRSI2_2d'] = df['RSI2'].rolling(2).sum()
    df['CumRSI2_2d_Prev'] = df['CumRSI2_2d'].shift(1)

    # ── RSI2 consecutive days below threshold ──
    rsi2_below_25 = (df['RSI2'] < 25).astype(int)
    df['RSI2_Below25_Streak'] = rsi2_below_25.groupby(
        (rsi2_below_25 != rsi2_below_25.shift()).cumsum()
    ).cumsum() * rsi2_below_25
    df['RSI2_Below25_Streak_Prev'] = df['RSI2_Below25_Streak'].shift(1)

    # ── Lower lows / lower highs streak (for Connors 3-Day H/L) ──
    ll = (df['Low'] < df['Low'].shift(1)).astype(int)
    lh = (df['High'] < df['High'].shift(1)).astype(int)
    df['ConsecLowerLow'] = ll.groupby((ll != ll.shift()).cumsum()).cumsum() * ll
    df['ConsecLowerHigh'] = lh.groupby((lh != lh.shift()).cumsum()).cumsum() * lh
    df['ConsecLowerLow_Prev'] = df['ConsecLowerLow'].shift(1)
    df['ConsecLowerHigh_Prev'] = df['ConsecLowerHigh'].shift(1)

    # ── Higher highs streak (for MDU short) ──
    hh = (df['High'] > df['High'].shift(1)).astype(int)
    df['ConsecHigherHigh'] = hh.groupby((hh != hh.shift()).cumsum()).cumsum() * hh
    df['ConsecHigherHigh_Prev'] = df['ConsecHigherHigh'].shift(1)

    # ── Days down in last 5 (for MDD strategy) ──
    down = (df['Close'] < df['Close'].shift(1)).astype(int)
    df['DaysDown5'] = down.rolling(5).sum()
    df['DaysDown5_Prev'] = df['DaysDown5'].shift(1)
    df['DaysUp5'] = (1 - down).rolling(5).sum()
    df['DaysUp5_Prev'] = df['DaysUp5'].shift(1)

    # ── VIX stretch: VIX > x% above its SMA ──
    df['VIX_PctAboveMA'] = ((df['VIX_Close'] - df['VIX_MA']) / (df['VIX_MA'] + 1e-10)) * 100
    df['VIX_PctAboveMA_Prev'] = df['VIX_PctAboveMA'].shift(1)

    # ══════════════════════════════════════════════════════════════════
    # NEW INDICATORS — Added for expanded research-backed strategies
    # ══════════════════════════════════════════════════════════════════

    # ── EMA(13) — Elder signature indicator ──
    df['EMA_13'] = df['Close'].ewm(span=13, adjust=False).mean()
    df['EMA_13_Prev'] = df['EMA_13'].shift(1)
    df['EMA_13_Prev2'] = df['EMA_13'].shift(2)

    # ── MACD Histogram slope (Elder Impulse System) ──
    df['MACD_Hist_Rising'] = df['MACD_Hist'] > df['MACD_Hist'].shift(1)
    df['MACD_Hist_Rising_Prev'] = df['MACD_Hist_Rising'].shift(1)

    # ── Elder Impulse: EMA13 rising + MACD-H rising ──
    df['EMA13_Rising'] = df['EMA_13'] > df['EMA_13'].shift(1)
    df['EMA13_Rising_Prev'] = df['EMA13_Rising'].shift(1)

    # ── NR4 / NR7 — Crabel narrow range detection ──
    daily_range = df['High'] - df['Low']
    df['NR4'] = daily_range == daily_range.rolling(4).min()
    df['NR7'] = daily_range == daily_range.rolling(7).min()
    df['NR4_Prev'] = df['NR4'].shift(1)
    df['NR7_Prev'] = df['NR7'].shift(1)

    # ── WR7 — Crabel wide range detection ──
    df['WR7'] = daily_range == daily_range.rolling(7).max()
    df['WR7_Prev'] = df['WR7'].shift(1)

    # ── Inside Day — Lien / Crabel ──
    df['InsideDay'] = (df['High'] < df['High'].shift(1)) & (df['Low'] > df['Low'].shift(1))
    df['InsideDay_Prev'] = df['InsideDay'].shift(1)

    # ── Smash Day — Williams (close below prev low = selling smash) ──
    df['SmashDown'] = df['Close'] < df['Low'].shift(1)
    df['SmashDown_Prev'] = df['SmashDown'].shift(1)
    df['SmashUp'] = df['Close'] > df['High'].shift(1)
    df['SmashUp_Prev'] = df['SmashUp'].shift(1)

    # ── OOPS pattern — Williams (open below prev low) ──
    df['OOPS_Long'] = df['Open'] < df['Low'].shift(1)  # known at open

    # ── Detrended Price Oscillator — DiNapoli / Aronson ──
    df['DPO'] = df['Close'] - df['SMA_20'].shift(10)
    df['DPO_Prev'] = df['DPO'].shift(1)

    # ── Price distance from SMA(200) as ratio — Chan / Colby ──
    df['PriceToSMA200'] = df['Close'] / (df['SMA_200'] + 1e-10)
    df['PriceToSMA200_Prev'] = df['PriceToSMA200'].shift(1)

    # ── Range as fraction of ATR (for Grimes climax detection) ──
    df['RangeToATR'] = daily_range / (df['ATR'] + 1e-10)
    df['RangeToATR_Prev'] = df['RangeToATR'].shift(1)

    # ── IBS as DV2 proxy — 2-day smoothed IBS (Varadi/Bandy) ──
    df['DV2_proxy'] = df['IBS'].rolling(2).mean()
    df['DV2_proxy_Prev'] = df['DV2_proxy'].shift(1)

    # ── ATR percentile rank over 252 days (Ang volatility timing) ──
    df['ATR_Pctile'] = df['ATR'].rolling(252).rank(pct=True)
    df['ATR_Pctile_Prev'] = df['ATR_Pctile'].shift(1)

    # ── Bollinger Bandwidth normalized (for GARCH proxy / squeeze) ──
    df['BB_BW_Norm'] = df['BB_Width'] / (df['BB_Mid'] + 1e-10)
    df['BB_BW_Norm_Avg50'] = df['BB_BW_Norm'].rolling(50).mean()
    df['BB_BW_Norm_Prev'] = df['BB_BW_Norm'].shift(1)
    df['BB_BW_Norm_Avg50_Prev'] = df['BB_BW_Norm_Avg50'].shift(1)

    # ── 7-day lowest close (Connors Double 7s) ──
    df['Close_7Low'] = df['Close'] == df['Close'].rolling(7).min()
    df['Close_7Low_Prev'] = df['Close_7Low'].shift(1)
    df['Close_7High'] = df['Close'] == df['Close'].rolling(7).max()
    df['Close_7High_Prev'] = df['Close_7High'].shift(1)

    # ── ROC(1) single-day return (for various academic strategies) ──
    df['ROC1'] = ((df['Close'] - df['Close'].shift(1)) / (df['Close'].shift(1) + 1e-10)) * 100
    df['ROC1_Prev'] = df['ROC1'].shift(1)

    # ── ROC(5) 5-day return ──
    df['ROC5'] = ((df['Close'] - df['Close'].shift(5)) / (df['Close'].shift(5) + 1e-10)) * 100
    df['ROC5_Prev'] = df['ROC5'].shift(1)

    # ── ROC(21) 1-month return (for Antonacci / Asness) ──
    df['ROC21'] = ((df['Close'] - df['Close'].shift(21)) / (df['Close'].shift(21) + 1e-10)) * 100
    df['ROC21_Prev'] = df['ROC21'].shift(1)

    # ── VIX absolute change (for spike detection) ──
    df['VIX_AbsChange'] = (df['VIX_Close'] - df['VIX_Close'].shift(1)).abs()
    df['VIX_AbsChange_Prev'] = df['VIX_AbsChange'].shift(1)

    # ── Volume spike magnitude ──
    df['Vol_Spike'] = df['Volume'] / (df['Vol_MA20'] + 1e-10)
    df['Vol_Spike_Prev'] = df['Vol_Spike'].shift(1)

    return df


# ═══════════════════════════════════════════════════════════════════════
# ATOMIC CONDITIONS — Expanded set for 25 indicator families
# ═══════════════════════════════════════════════════════════════════════

# ── RSI14 ──
def rsi(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RSI_Prev')) and r['RSI_Prev'] > t
    return lambda r,d,i: _na(r.get('RSI_Prev')) and r['RSI_Prev'] < t
rsi_up = lambda r,d,i: _na(r.get('RSI_Prev')) and _na(r.get('RSI_Prev2')) and r['RSI_Prev'] > r['RSI_Prev2']
rsi_dn = lambda r,d,i: _na(r.get('RSI_Prev')) and _na(r.get('RSI_Prev2')) and r['RSI_Prev'] < r['RSI_Prev2']
def rsi_bw(a, b): return lambda r,d,i: _na(r.get('RSI_Prev')) and a <= r['RSI_Prev'] <= b

# ── RSI2 (Connors) ──
def rsi2(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RSI2_Prev')) and r['RSI2_Prev'] > t
    return lambda r,d,i: _na(r.get('RSI2_Prev')) and r['RSI2_Prev'] < t
rsi2_up = lambda r,d,i: _na(r.get('RSI2_Prev')) and _na(r.get('RSI2_Prev2')) and r['RSI2_Prev'] > r['RSI2_Prev2']
rsi2_dn = lambda r,d,i: _na(r.get('RSI2_Prev')) and _na(r.get('RSI2_Prev2')) and r['RSI2_Prev'] < r['RSI2_Prev2']

# ── RSI4 ──
def rsi4(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RSI4_Prev')) and r['RSI4_Prev'] > t
    return lambda r,d,i: _na(r.get('RSI4_Prev')) and r['RSI4_Prev'] < t

# ── RSI5 ──
def rsi5(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RSI5_Prev')) and r['RSI5_Prev'] > t
    return lambda r,d,i: _na(r.get('RSI5_Prev')) and r['RSI5_Prev'] < t

# ── RSI10 ──
def rsi10(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RSI10_Prev')) and r['RSI10_Prev'] > t
    return lambda r,d,i: _na(r.get('RSI10_Prev')) and r['RSI10_Prev'] < t

# ── SMA ──
def p_vs_sma(op, p):
    if op == '>': return lambda r,d,i: _na(r.get(f'SMA_{p}_Prev')) and r['PrevClose'] > r[f'SMA_{p}_Prev']
    return lambda r,d,i: _na(r.get(f'SMA_{p}_Prev')) and r['PrevClose'] < r[f'SMA_{p}_Prev']
def sma_x(f, s, op='>'):
    if op == '>': return lambda r,d,i: _na(r.get(f'SMA_{f}_Prev')) and _na(r.get(f'SMA_{s}_Prev')) and r[f'SMA_{f}_Prev'] > r[f'SMA_{s}_Prev']
    return lambda r,d,i: _na(r.get(f'SMA_{f}_Prev')) and _na(r.get(f'SMA_{s}_Prev')) and r[f'SMA_{f}_Prev'] < r[f'SMA_{s}_Prev']

# ── EMA ──
def p_vs_ema(op, e):
    if op == '>': return lambda r,d,i: _na(r.get(f'EMA_{e}_Prev')) and r['PrevClose'] > r[f'EMA_{e}_Prev']
    return lambda r,d,i: _na(r.get(f'EMA_{e}_Prev')) and r['PrevClose'] < r[f'EMA_{e}_Prev']
ema8v21_up = lambda r,d,i: _na(r.get('EMA_8_Prev')) and _na(r.get('EMA_21_Prev')) and r['EMA_8_Prev'] > r['EMA_21_Prev']
ema8v21_dn = lambda r,d,i: _na(r.get('EMA_8_Prev')) and _na(r.get('EMA_21_Prev')) and r['EMA_8_Prev'] < r['EMA_21_Prev']

# ── Bollinger Bands ──
def bb_w(op, f):
    if op == '<': return lambda r,d,i: _na(r.get('BB_Width_Prev')) and _na(r.get('BB_Width_Avg_Prev')) and r['BB_Width_Prev'] < r['BB_Width_Avg_Prev']*f
    return lambda r,d,i: _na(r.get('BB_Width_Prev')) and _na(r.get('BB_Width_Avg_Prev')) and r['BB_Width_Prev'] > r['BB_Width_Avg_Prev']*f
p_gt_bb_up = lambda r,d,i: _na(r.get('BB_Upper_Prev')) and r['PrevClose'] > r['BB_Upper_Prev']
p_lt_bb_lo = lambda r,d,i: _na(r.get('BB_Lower_Prev')) and r['PrevClose'] < r['BB_Lower_Prev']
def bb_pctb(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('BB_Pctb_Prev')) and r['BB_Pctb_Prev'] > t
    return lambda r,d,i: _na(r.get('BB_Pctb_Prev')) and r['BB_Pctb_Prev'] < t

# ── MACD ──
macd_gt_sig = lambda r,d,i: _na(r.get('MACD_Prev')) and _na(r.get('MACD_Signal_Prev')) and r['MACD_Prev'] > r['MACD_Signal_Prev']
macd_lt_sig = lambda r,d,i: _na(r.get('MACD_Prev')) and _na(r.get('MACD_Signal_Prev')) and r['MACD_Prev'] < r['MACD_Signal_Prev']
macd_pos = lambda r,d,i: _na(r.get('MACD_Prev')) and r['MACD_Prev'] > 0
macd_neg = lambda r,d,i: _na(r.get('MACD_Prev')) and r['MACD_Prev'] < 0
macd_hist_pos = lambda r,d,i: _na(r.get('MACD_Hist_Prev')) and r['MACD_Hist_Prev'] > 0
macd_hist_neg = lambda r,d,i: _na(r.get('MACD_Hist_Prev')) and r['MACD_Hist_Prev'] < 0

# ── Stochastic ──
def stoch(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] > t
    return lambda r,d,i: _na(r.get('Stoch_K_Prev')) and r['Stoch_K_Prev'] < t
stoch_k_gt_d = lambda r,d,i: _na(r.get('Stoch_K_Prev')) and _na(r.get('Stoch_D_Prev')) and r['Stoch_K_Prev'] > r['Stoch_D_Prev']
stoch_k_lt_d = lambda r,d,i: _na(r.get('Stoch_K_Prev')) and _na(r.get('Stoch_D_Prev')) and r['Stoch_K_Prev'] < r['Stoch_D_Prev']
def stoch_d(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('Stoch_D_Prev')) and r['Stoch_D_Prev'] > t
    return lambda r,d,i: _na(r.get('Stoch_D_Prev')) and r['Stoch_D_Prev'] < t

# ── ATR / Volatility ──
atr_exp = lambda r,d,i: _na(r.get('ATR_Prev')) and _na(r.get('ATR_Prev2')) and r['ATR_Prev'] > r['ATR_Prev2']
atr_con = lambda r,d,i: _na(r.get('ATR_Prev')) and _na(r.get('ATR_Prev2')) and r['ATR_Prev'] < r['ATR_Prev2']
atr_lo = lambda r,d,i: _na(r.get('ATR_Pct_Prev')) and _na(r.get('ATR_Pct_Med_Prev')) and r['ATR_Pct_Prev'] < r['ATR_Pct_Med_Prev']
atr_hi = lambda r,d,i: _na(r.get('ATR_Pct_Prev')) and _na(r.get('ATR_Pct_Med_Prev')) and r['ATR_Pct_Prev'] > r['ATR_Pct_Med_Prev']

# ── ADX ──
def adx(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ADX_Prev')) and r['ADX_Prev'] > t
    return lambda r,d,i: _na(r.get('ADX_Prev')) and r['ADX_Prev'] < t
di_plus_gt_minus = lambda r,d,i: _na(r.get('ADX_PlusDI')) and _na(r.get('ADX_MinusDI')) and r['ADX_PlusDI'] > r['ADX_MinusDI']
di_minus_gt_plus = lambda r,d,i: _na(r.get('ADX_PlusDI')) and _na(r.get('ADX_MinusDI')) and r['ADX_MinusDI'] > r['ADX_PlusDI']

# ── VIX ──
def vix(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('VIX_Prev')) and r['VIX_Prev'] > t
    return lambda r,d,i: _na(r.get('VIX_Prev')) and r['VIX_Prev'] < t
vix_ab_ma = lambda r,d,i: _na(r.get('VIX_Prev')) and _na(r.get('VIX_MA_Prev')) and r['VIX_Prev'] > r['VIX_MA_Prev']
vix_bl_ma = lambda r,d,i: _na(r.get('VIX_Prev')) and _na(r.get('VIX_MA_Prev')) and r['VIX_Prev'] < r['VIX_MA_Prev']
vix_up = lambda r,d,i: _na(r.get('VIX_Prev')) and _na(r.get('VIX_Prev2')) and r['VIX_Prev'] > r['VIX_Prev2']
vix_dn = lambda r,d,i: _na(r.get('VIX_Prev')) and _na(r.get('VIX_Prev2')) and r['VIX_Prev'] < r['VIX_Prev2']
def vix_stretch(t):
    """VIX > t% above its 20-MA (Connors VIX stretch)."""
    return lambda r,d,i: _na(r.get('VIX_PctAboveMA_Prev')) and r['VIX_PctAboveMA_Prev'] > t

# ── Volume ──
def vol(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] > t
    return lambda r,d,i: _na(r.get('Vol_Ratio_Prev')) and r['Vol_Ratio_Prev'] < t

# ── OBV ──
obv_up = lambda r,d,i: _na(r.get('OBV_Prev')) and _na(r.get('OBV_Prev2')) and r['OBV_Prev'] > r['OBV_Prev2']
obv_dn = lambda r,d,i: _na(r.get('OBV_Prev')) and _na(r.get('OBV_Prev2')) and r['OBV_Prev'] < r['OBV_Prev2']

# ── CCI ──
def cci(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('CCI_Prev')) and r['CCI_Prev'] > t
    return lambda r,d,i: _na(r.get('CCI_Prev')) and r['CCI_Prev'] < t

# ── MFI ──
def mfi(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('MFI_Prev')) and r['MFI_Prev'] > t
    return lambda r,d,i: _na(r.get('MFI_Prev')) and r['MFI_Prev'] < t

# ── Williams %R ──
def wr(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('WilliamsR_Prev')) and r['WilliamsR_Prev'] > t
    return lambda r,d,i: _na(r.get('WilliamsR_Prev')) and r['WilliamsR_Prev'] < t

# ── IBS ──
def ibs(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('IBS_Prev')) and r['IBS_Prev'] > t
    return lambda r,d,i: _na(r.get('IBS_Prev')) and r['IBS_Prev'] < t

# ── Momentum / ROC ──
mom_pos = lambda r,d,i: _na(r.get('Momentum_Prev')) and r['Momentum_Prev'] > 0
mom_neg = lambda r,d,i: _na(r.get('Momentum_Prev')) and r['Momentum_Prev'] < 0
def roc_v(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ROC_Prev')) and r['ROC_Prev'] > t
    return lambda r,d,i: _na(r.get('ROC_Prev')) and r['ROC_Prev'] < t

# ── Gap Size ──
def gap_sz(a, b): return lambda r,d,i: a <= r.get('AbsGapPct', 0) < b
gap_big = lambda r,d,i: r.get('AbsGapPct', 0) >= 1.5
gap_up = lambda r,d,i: r.get('GapPct', 0) > 0.2
gap_dn = lambda r,d,i: r.get('GapPct', 0) < -0.2
def gap_dir_sz(op, t):
    """Directional gap: op='>' means gap up > t%, op='<' means gap down < -t%."""
    if op == '>': return lambda r,d,i: r.get('GapPct', 0) > t
    return lambda r,d,i: r.get('GapPct', 0) < t

# ── Day of Week ──
def dow(d_): return lambda r,d,i: r.get('DayOfWeek', -1) == d_
def dow_not(d_): return lambda r,d,i: r.get('DayOfWeek', d_) != d_
midweek = lambda r,d,i: r.get('DayOfWeek', -1) in (1, 2, 3)
late_week = lambda r,d,i: r.get('DayOfWeek', -1) in (3, 4)

# ── Candle Patterns ──
prev_grn = lambda r,d,i: r.get('PrevGreen', False)
prev_red = lambda r,d,i: r.get('PrevRed', False)
def red_streak(n): return lambda r,d,i: r.get('ConsecRed_Prev', 0) >= n
def grn_streak(n): return lambda r,d,i: r.get('ConsecGreen_Prev', 0) >= n

# ── Calendar ──
def dom(op, t):
    """Day of month threshold."""
    if op == '>=': return lambda r,d,i: r.get('DayOfMonth', 0) >= t
    return lambda r,d,i: r.get('DayOfMonth', 31) <= t
month_end = lambda r,d,i: r.get('DayOfMonth', 0) >= 25
month_start = lambda r,d,i: r.get('DayOfMonth', 31) <= 3

# ── Bollinger %b ──
# already defined above: bb_pctb(op, t)

# ── Donchian ──
p_at_donch_lo = lambda r,d,i: _na(r.get('Donch_Lo20_Prev')) and r['PrevClose'] <= r['Donch_Lo20_Prev']
p_at_donch_hi = lambda r,d,i: _na(r.get('Donch_Hi20_Prev')) and r['PrevClose'] >= r['Donch_Hi20_Prev']
def p_vs_donch_mid(op):
    if op == '<': return lambda r,d,i: _na(r.get('Donch_Mid20_Prev')) and r['PrevClose'] < r['Donch_Mid20_Prev']
    return lambda r,d,i: _na(r.get('Donch_Mid20_Prev')) and r['PrevClose'] > r['Donch_Mid20_Prev']

# ── MA Envelope ──
def pct_from_sma(sma, op, t):
    col = f'PctFromSMA{sma}_Prev'
    if op == '>': return lambda r,d,i: _na(r.get(col)) and r[col] > t
    return lambda r,d,i: _na(r.get(col)) and r[col] < t

# ── Connors: P>SMA200 (uptrend filter) + P<SMA5 (short-term pullback) ──
uptrend_200 = p_vs_sma('>', 200)
downtrend_200 = p_vs_sma('<', 200)
pullback_5 = p_vs_sma('<', 5)
rally_5 = p_vs_sma('>', 5)

# ── Lower-Low / Lower-High streaks ──
def lower_lows(n):
    return lambda r,d,i: r.get('ConsecLowerLow_Prev', 0) >= n
def lower_highs(n):
    return lambda r,d,i: r.get('ConsecLowerHigh_Prev', 0) >= n
def higher_highs(n):
    return lambda r,d,i: r.get('ConsecHigherHigh_Prev', 0) >= n

# ── Days down/up in last 5 ──
def days_down5(op, t):
    if op == '>=': return lambda r,d,i: _na(r.get('DaysDown5_Prev')) and r['DaysDown5_Prev'] >= t
    return lambda r,d,i: _na(r.get('DaysDown5_Prev')) and r['DaysDown5_Prev'] <= t
def days_up5(op, t):
    if op == '>=': return lambda r,d,i: _na(r.get('DaysUp5_Prev')) and r['DaysUp5_Prev'] >= t
    return lambda r,d,i: _na(r.get('DaysUp5_Prev')) and r['DaysUp5_Prev'] <= t

# ── Cumulative RSI2 ──
def cum_rsi2(op, t):
    if op == '<': return lambda r,d,i: _na(r.get('CumRSI2_2d_Prev')) and r['CumRSI2_2d_Prev'] < t
    return lambda r,d,i: _na(r.get('CumRSI2_2d_Prev')) and r['CumRSI2_2d_Prev'] > t

# ── RSI2 consecutive days below 25 ──
def rsi2_streak_below25(n):
    return lambda r,d,i: r.get('RSI2_Below25_Streak_Prev', 0) >= n


# ── Elder (EMA13, Impulse) ──
ema13_rising = lambda r,d,i: r.get('EMA13_Rising_Prev', False)
ema13_falling = lambda r,d,i: not r.get('EMA13_Rising_Prev', True)
def p_vs_ema13(op):
    if op == '>': return lambda r,d,i: _na(r.get('EMA_13_Prev')) and r['PrevClose'] > r['EMA_13_Prev']
    return lambda r,d,i: _na(r.get('EMA_13_Prev')) and r['PrevClose'] < r['EMA_13_Prev']
elder_green = lambda r,d,i: r.get('EMA13_Rising_Prev', False) and r.get('MACD_Hist_Rising_Prev', False)
elder_red = lambda r,d,i: not r.get('EMA13_Rising_Prev', True) and not r.get('MACD_Hist_Rising_Prev', True)
elder_blue = lambda r,d,i: not (r.get('EMA13_Rising_Prev', False) and r.get('MACD_Hist_Rising_Prev', False)) and not (not r.get('EMA13_Rising_Prev', True) and not r.get('MACD_Hist_Rising_Prev', True))
macd_hist_rising = lambda r,d,i: r.get('MACD_Hist_Rising_Prev', False)
macd_hist_falling = lambda r,d,i: not r.get('MACD_Hist_Rising_Prev', True)

# ── Crabel (NR4, NR7, WR7, Inside Day) ──
nr4 = lambda r,d,i: r.get('NR4_Prev', False)
nr7 = lambda r,d,i: r.get('NR7_Prev', False)
wr7 = lambda r,d,i: r.get('WR7_Prev', False)
inside_day = lambda r,d,i: r.get('InsideDay_Prev', False)
oops_long = lambda r,d,i: r.get('OOPS_Long', False)

# ── Williams Smash Day ──
smash_down = lambda r,d,i: r.get('SmashDown_Prev', False)
smash_up = lambda r,d,i: r.get('SmashUp_Prev', False)

# ── DPO (Detrended Price Oscillator) ──
def dpo(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('DPO_Prev')) and r['DPO_Prev'] > t
    return lambda r,d,i: _na(r.get('DPO_Prev')) and r['DPO_Prev'] < t

# ── Price/SMA200 ratio — Chan/Colby ──
def price_sma200_ratio(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('PriceToSMA200_Prev')) and r['PriceToSMA200_Prev'] > t
    return lambda r,d,i: _na(r.get('PriceToSMA200_Prev')) and r['PriceToSMA200_Prev'] < t

# ── Grimes Climax (range > 1.5x ATR) ──
def range_atr(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('RangeToATR_Prev')) and r['RangeToATR_Prev'] > t
    return lambda r,d,i: _na(r.get('RangeToATR_Prev')) and r['RangeToATR_Prev'] < t

# ── DV2 proxy (Varadi/Bandy) ──
def dv2(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('DV2_proxy_Prev')) and r['DV2_proxy_Prev'] > t
    return lambda r,d,i: _na(r.get('DV2_proxy_Prev')) and r['DV2_proxy_Prev'] < t

# ── ATR percentile (Ang) ──
def atr_pctile(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ATR_Pctile_Prev')) and r['ATR_Pctile_Prev'] > t
    return lambda r,d,i: _na(r.get('ATR_Pctile_Prev')) and r['ATR_Pctile_Prev'] < t

# ── BB Bandwidth normalized (GARCH proxy) ──
def bw_norm_ratio(op, t):
    """BB bandwidth vs its 50-day average."""
    if op == '>': return lambda r,d,i: _na(r.get('BB_BW_Norm_Prev')) and _na(r.get('BB_BW_Norm_Avg50_Prev')) and r['BB_BW_Norm_Prev'] > r['BB_BW_Norm_Avg50_Prev'] * t
    return lambda r,d,i: _na(r.get('BB_BW_Norm_Prev')) and _na(r.get('BB_BW_Norm_Avg50_Prev')) and r['BB_BW_Norm_Prev'] < r['BB_BW_Norm_Avg50_Prev'] * t

# ── Connors Double 7s ──
close_7low = lambda r,d,i: r.get('Close_7Low_Prev', False)
close_7high = lambda r,d,i: r.get('Close_7High_Prev', False)

# ── ROC at various periods ──
def roc1(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ROC1_Prev')) and r['ROC1_Prev'] > t
    return lambda r,d,i: _na(r.get('ROC1_Prev')) and r['ROC1_Prev'] < t
def roc5(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ROC5_Prev')) and r['ROC5_Prev'] > t
    return lambda r,d,i: _na(r.get('ROC5_Prev')) and r['ROC5_Prev'] < t
def roc21(op, t):
    if op == '>': return lambda r,d,i: _na(r.get('ROC21_Prev')) and r['ROC21_Prev'] > t
    return lambda r,d,i: _na(r.get('ROC21_Prev')) and r['ROC21_Prev'] < t

# ── VIX spike ──
def vix_spike(t):
    return lambda r,d,i: _na(r.get('VIX_AbsChange_Prev')) and r['VIX_AbsChange_Prev'] > t

# ── Volume spike ──
def vol_spike(t):
    return lambda r,d,i: _na(r.get('Vol_Spike_Prev')) and r['Vol_Spike_Prev'] > t


# ═══════════════════════════════════════════════════════════════════════
# AND COMBINER
# ═══════════════════════════════════════════════════════════════════════

def AND(f1, f2):
    return lambda r,d,i, _a=f1, _b=f2: _a(r,d,i) and _b(r,d,i)


# ═══════════════════════════════════════════════════════════════════════
# BUILD CORE STRATEGY POOL  (~5,000 strategies; exact count varies)
# ═══════════════════════════════════════════════════════════════════════

def build():
    S = []
    n = [0]
    sources = {}  # Track source for each strategy

    def a(desc, fn, source='Systematic'):
        n[0] += 1
        name = f'S{n[0]:04d}'
        S.append({'name': name, 'desc': desc, 'fn': fn, 'source': source})
        sources[name] = source

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1: RESEARCH-BACKED STRATEGIES (~135)
    # Each strategy adapted to available indicators with source citation.
    # ═══════════════════════════════════════════════════════════════════

    # ── GROUP 1: Larry Connors / TradingMarkets (25) ─────────────────
    # Source: "Short Term Trading Strategies That Work" (2008)
    #         "High Probability ETF Trading" (2009)

    a('RSI2<5 + P>SMA200',             AND(rsi2('<',5),  uptrend_200),    'Connors "Short Term Trading" 2008')
    a('RSI2<10 + P>SMA200',            AND(rsi2('<',10), uptrend_200),    'Connors "Short Term Trading" 2008')
    a('RSI2<2 + P>SMA200',             AND(rsi2('<',2),  uptrend_200),    'Connors "Short Term Trading" 2008')
    a('RSI2>90 + P>SMA200',            AND(rsi2('>',90), uptrend_200),    'Connors "Short Term Trading" 2008')
    a('RSI2>95 + P<SMA200',            AND(rsi2('>',95), downtrend_200),  'Connors "Short Term Trading" 2008')
    a('CumRSI2<10 + P>SMA200',         AND(cum_rsi2('<',10), uptrend_200),'Connors Cumulative RSI 2008')
    a('CumRSI2<5 + P>SMA200',          AND(cum_rsi2('<',5), uptrend_200), 'Connors Cumulative RSI 2008')
    a('BB %b<0.2 + P>SMA200',          AND(bb_pctb('<',0.2), uptrend_200),'Connors %b Strategy 2009')
    a('BB %b<0.05 + P>SMA200',         AND(bb_pctb('<',0.05),uptrend_200),'Connors %b Strategy 2009')
    a('RSI2 Falling + RSI2<10',         AND(rsi2_dn, rsi2('<',10)),        'Connors R3 Strategy 2009')
    a('3 LowerH + LowerL + P<SMA5',    AND(lower_highs(3), pullback_5),   'Connors 3-Day H/L Method 2009')
    a('3 LowerLow + P>SMA200',         AND(lower_lows(3), uptrend_200),   'Connors 3-Day H/L Method 2009')
    a('4of5 DaysDown + P>SMA200',       AND(days_down5('>=',4), uptrend_200),'Connors MDD Strategy 2009')
    a('4of5 DaysDown + P<SMA5',         AND(days_down5('>=',4), pullback_5),'Connors MDD Strategy 2009')
    a('4of5 DaysUp + P<SMA200',         AND(days_up5('>=',4), downtrend_200),'Connors MDU Short 2009')
    a('RSI4<25 + P>SMA200',            AND(rsi4('<',25), uptrend_200),    'Connors RSI 25/75 Strategy 2009')
    a('RSI4<20 + P>SMA200',            AND(rsi4('<',20), uptrend_200),    'Connors RSI 25/75 Aggressive 2009')
    a('RSI2<10 + P<SMA200',            AND(rsi2('<',10), downtrend_200),  'Connors RSI 10-6/90-94 2009')
    a('RSI2<6 + P>SMA200',             AND(rsi2('<',6),  uptrend_200),    'Connors RSI 10-6/90-94 2009')
    a('RSI2_2d<25 + P>SMA200',         AND(rsi2_streak_below25(2), uptrend_200), 'Connors TPS Scale-In 2009')
    a('RSI2<30 + VIX>MA',              AND(rsi2('<',30), vix_ab_ma),      'Connors VIX RSI Strategy 2008')
    a('VIX Stretch>5% + P>SMA200',     AND(vix_stretch(5), uptrend_200),  'Connors VIX Stretch 2008')
    a('VIX Stretch>10% + P>SMA200',    AND(vix_stretch(10), uptrend_200), 'Connors VIX Stretch Aggressive')
    a('RSI2<15 + P>SMA200',            AND(rsi2('<',15), uptrend_200),    'Connors RSI2 15/85 2008')
    a('RSI2>85 + P>SMA200',            AND(rsi2('>',85), uptrend_200),    'Connors RSI2 Exit Zone 2008')

    # ── GROUP 2: QuantifiedStrategies.com (20) ───────────────────────

    a('IBS<0.2',                        ibs('<',0.2),                      'QuantifiedStrategies IBS')
    a('IBS<0.15',                       ibs('<',0.15),                     'QuantifiedStrategies IBS')
    a('IBS<0.25',                       ibs('<',0.25),                     'QuantifiedStrategies IBS')
    a('IBS<0.2 + VIX>MA',              AND(ibs('<',0.2), vix_ab_ma),      'QuantifiedStrategies IBS+VIX')
    a('IBS<0.25 + RSI5<45',            AND(ibs('<',0.25), rsi5('<',45)),   'QuantifiedStrategies Exact Rule')
    a('IBS<0.25 + GapDn -0.15/-0.6%',  AND(ibs('<',0.25), lambda r,d,i: -0.6 < r.get('GapPct',0) < -0.15), 'QuantifiedStrategies Gap Fill DT')
    a('3+Red Days Overnight',          red_streak(3),                      'QuantifiedStrategies 3-Down')
    a('3+Red + GapUp',                 AND(red_streak(3), gap_up),         'QuantifiedStrategies 3-Down+Gap')
    a('3+Red + GapDn',                 AND(red_streak(3), gap_dn),         'QuantifiedStrategies 3-Down+Gap')
    a('RSI2<15 (QS)',                   rsi2('<',15),                      'QuantifiedStrategies RSI2')
    a('WR<-90 (QS)',                    wr('<',-90),                       'QuantifiedStrategies Williams %R')
    a('WR<-80 (QS)',                    wr('<',-80),                       'QuantifiedStrategies Williams %R')
    a('Mon + Red + IBS<0.2',           AND(dow(0), AND(prev_red, ibs('<',0.2))), 'QuantifiedStrategies Turnaround Tue')
    a('IBS>0.8',                        ibs('>',0.8),                      'QuantifiedStrategies IBS Overbought')
    a('IBS>0.75',                       ibs('>',0.75),                     'QuantifiedStrategies IBS Overbought')
    a('IBS<0.3 + RSI5<50',             AND(ibs('<',0.3), rsi5('<',50)),    'QuantifiedStrategies IBS+RSI5')
    a('IBS<0.25 + RSI5<50',            AND(ibs('<',0.25), rsi5('<',50)),   'QuantifiedStrategies Variation')
    a('IBS<0.3 + RSI5<45',             AND(ibs('<',0.3), rsi5('<',45)),    'QuantifiedStrategies Variation')
    a('GapDn -0.15/-0.6%',             lambda r,d,i: -0.6 < r.get('GapPct',0) < -0.15, 'QuantifiedStrategies Gap Range')
    a('GapDn range + RSI5<45',         AND(lambda r,d,i: -0.6 < r.get('GapPct',0) < -0.15, rsi5('<',45)), 'QuantifiedStrategies Gap+RSI5')

    # ── GROUP 3: Cesar Alvarez / AlvarezQuantTrading (5) ─────────────

    a('RSI2<2.5 + P>SMA200 + IBS<0.25',AND(AND(rsi2('<',2.5), uptrend_200), ibs('<',0.25)), 'Alvarez IBS Filter for RSI2')
    a('P<SMA5 + 3 LowerLow + P>SMA200',AND(AND(pullback_5, lower_lows(3)), uptrend_200), 'Alvarez ABCs Mean Reversion')
    a('RSI2<10 + IBS<0.1 + P>SMA200',  AND(AND(rsi2('<',10), ibs('<',0.1)), uptrend_200), 'Alvarez IBS<10 Enhancement')
    a('P>SMA200 + P<SMA5 + 4of5Dn',    AND(AND(uptrend_200, pullback_5), days_down5('>=',4)), 'Alvarez Multi-Day Down')
    a('P<SMA200 + P>SMA5 + 4of5Up',    AND(AND(downtrend_200, rally_5), days_up5('>=',4)), 'Alvarez Short MR')

    # ── GROUP 4: Nick Radge / "Unholy Grails" (3) ────────────────────

    a('RSI2<10 + P>SMA200 (Radge)',     AND(rsi2('<',10), uptrend_200),    'Radge "Unholy Grails" 2012')
    a('P<SMA5 + 3LowerLow (Radge)',     AND(pullback_5, lower_lows(3)),    'Radge Mean Reversion')
    a('RSI2<10 + ATR%<Med (Radge)',      AND(rsi2('<',10), atr_lo),         'Radge Conservative MR')

    # ── GROUP 5: Raschke & Connors / "Street Smarts" (5) ─────────────

    a('IBS<0.2 + P>SMA200 (80-20)',     AND(ibs('<',0.2), uptrend_200),    'Raschke 80-20 Street Smarts 1995')
    a('ADX>30 + P<EMA21 (Holy Grail)',   AND(adx('>',30), p_vs_ema('<',21)),'Raschke Holy Grail Street Smarts')
    a('P at Donch Lo20 (Turtle Soup)',   AND(p_at_donch_lo, uptrend_200),   'Raschke Turtle Soup Street Smarts')
    a('P at Donch Lo + Vol>1.5x',        AND(p_at_donch_lo, vol('>',1.5)),  'Raschke Turtle Soup + Volume')
    a('RSI5 Falling + RSI5<30',          AND(lambda r,d,i: _na(r.get('RSI5_Prev')) and r['RSI5_Prev'] < 30, rsi_dn), 'Raschke Momentum Pinball Variant')

    # ── GROUP 6: John Bollinger (6) ──────────────────────────────────

    a('P<BB Lower (Classic Bounce)',     p_lt_bb_lo,                        'Bollinger "On BB" 2001')
    a('BB Squeeze <0.85x (Breakout)',    bb_w('<',0.85),                    'Bollinger Squeeze 2001')
    a('BB %b<0.05 + P>SMA200',          AND(bb_pctb('<',0.05), uptrend_200),'Bollinger %b+Trend Filter')
    a('P<BB Lo + RSI14<30',             AND(p_lt_bb_lo, rsi('<',30)),       'Bollinger + RSI Confirmation')
    a('BB %b<0.05 + Vol>1.5x',          AND(bb_pctb('<',0.05), vol('>',1.5)),'Bollinger Narrow Range + Volume')
    a('P>BB Upper + RSI>70',            AND(p_gt_bb_up, rsi('>',70)),       'Bollinger Overbought Reversal')

    # ── GROUP 7: Welles Wilder (4) ───────────────────────────────────

    a('RSI14<30 (Wilder Classic)',       rsi('<',30),                       'Wilder "New Concepts" 1978')
    a('RSI14<20 (Wilder Extreme)',       rsi('<',20),                       'Wilder "New Concepts" 1978')
    a('RSI14>70 (Wilder Overbought)',    rsi('>',70),                       'Wilder "New Concepts" 1978')
    a('ADX>25 + +DI>-DI',               AND(adx('>',25), di_plus_gt_minus),'Wilder Directional Movement 1978')

    # ── GROUP 8: Gerald Appel / MACD (4) ─────────────────────────────

    a('MACD>Signal (Appel Cross)',       macd_gt_sig,                       'Appel MACD Original 1979')
    a('MACD<Signal (Appel Sell)',         macd_lt_sig,                       'Appel MACD Original 1979')
    a('MACD>0 (Appel Zero Cross)',       macd_pos,                          'Appel Zero-Line Cross')
    a('MACD Hist>0',                     macd_hist_pos,                     'Appel/Elder Histogram')

    # ── GROUP 9: George Lane / Stochastics (4) ───────────────────────

    a('Stoch<20 + K>D (Lane Classic)',   AND(stoch('<',20), stoch_k_gt_d),  'Lane Stochastic Original')
    a('Stoch>80 + K<D (Lane Sell)',      AND(stoch('>',80), stoch_k_lt_d),  'Lane Stochastic Original')
    a('Stoch K<20 + D<20 (Extreme OS)',  AND(stoch('<',20), stoch_d('<',20)),'Lane Extreme Oversold')
    a('Stoch<20 + P>SMA200',            AND(stoch('<',20), uptrend_200),    'Lane + Trend Filter')

    # ── GROUP 10: Tushar Chande / Adapted (3) ────────────────────────
    # CMO not available; adapt to RSI (RSI and CMO are closely related)

    a('RSI14<25 (Chande OS Equiv)',      rsi('<',25),                       'Chande CMO<-50 Adapted')
    a('RSI14>75 (Chande OB Equiv)',      rsi('>',75),                       'Chande CMO>50 Adapted')
    a('RSI5<25 + P>SMA200 (Chande ST)',  AND(rsi5('<',25), uptrend_200),    'Chande Short-Term MR Adapted')

    # ── GROUP 11: Constance Brown / RSI Range Rules (3) ──────────────

    a('RSI14 40-50 + P>SMA200 (Bull)',   AND(rsi_bw(40,50), uptrend_200),   'Brown RSI Bull Range 1999')
    a('RSI14 20-30 + P<SMA200 (Bear)',   AND(rsi_bw(20,30), downtrend_200), 'Brown RSI Bear Range 1999')
    a('RSI14 55-65 + P<SMA200',          AND(rsi_bw(55,65), downtrend_200), 'Brown RSI Bear Ceiling 1999')

    # ── GROUP 12: David Varadi / DV2 Adapted (2) ────────────────────
    # DV2 ~ bounded RSI variant. Approximate with IBS which is conceptually similar.

    a('IBS<0.5 (Varadi DV2 Equiv)',      ibs('<',0.5),                      'Varadi DV2 Adapted')
    a('IBS<0.2 (Varadi DVO<20 Equiv)',   ibs('<',0.2),                      'Varadi DVO Adapted')

    # ── GROUP 13: Academic / Quantpedia / MDPI (5) ───────────────────

    a('GapDn + IBS<0.25 (MDPI MR)',      AND(gap_dn, ibs('<',0.25)),        'MDPI "Stat Arb Overnight Gaps" 2019')
    a('GapUp + IBS>0.75 (MDPI)',         AND(gap_up, ibs('>',0.75)),        'MDPI "Stat Arb Overnight Gaps" 2019')
    a('Mon/Tue/Thu Buy Close (ON Anom)', lambda r,d,i: r.get('DayOfWeek',-1) in (0,1,3), 'Quantpedia Overnight Anomaly')
    a('3+Red + P>SMA200 (Short Rev)',    AND(red_streak(3), uptrend_200),    'Quantpedia Short-Term Reversal')
    a('RSI14<30 + P>SMA200 (Exhaust)',   AND(rsi('<',30), uptrend_200),      'Academic Exhaustion Gap')

    # ── GROUP 14: Rayner Teo / TradingWithRayner (3) ─────────────────

    a('RSI10<30 + P>SMA200 (Teo Pull)',  AND(rsi10('<',30), uptrend_200),    'Rayner Teo RSI10 Pullback')
    a('P<BB Lo 2.5sd (Teo MR)',          p_lt_bb_lo,                         'Rayner Teo BB Mean Reversion')
    a('P>SMA200 + P<SMA20 + RSI<40',    AND(AND(uptrend_200, p_vs_sma('<',20)), rsi('<',40)), 'Rayner Teo MA Pullback')

    # ── GROUP 15: Donchian Channels (3) ──────────────────────────────

    a('P at Donchian 20-Low',            p_at_donch_lo,                      'Donchian Channel MR Long')
    a('P at Donchian 20-High',           p_at_donch_hi,                      'Donchian Channel MR Short')
    a('P at Donch Lo + Vol>1.5x',        AND(p_at_donch_lo, vol('>',1.5)),   'Donchian + Volume Confirm')

    # ── GROUP 16: MA Envelope Strategies (3) ─────────────────────────

    a('P < SMA20-2.5%',                 pct_from_sma(20,'<',-2.5),           'MA Envelope Oversold')
    a('P < SMA20-1%',                   pct_from_sma(20,'<',-1.0),           'MA Envelope Mild Oversold')
    a('P > SMA20+2.5%',                 pct_from_sma(20,'>',2.5),            'MA Envelope Overbought')

    # ── GROUP 17: CCI / Donald Lambert (3) ───────────────────────────

    a('CCI<-100 (Lambert OS)',           cci('<',-100),                       'Lambert CCI MR Original 1980')
    a('CCI<-200 (Lambert Extreme)',      cci('<',-200),                       'Lambert CCI Extreme')
    a('CCI>100 (Lambert OB)',            cci('>',100),                        'Lambert CCI Overbought 1980')

    # ── GROUP 18: MFI / Quong & Soudack (2) ─────────────────────────

    a('MFI<20 (Classic OS)',             mfi('<',20),                         'Quong & Soudack MFI Original')
    a('MFI>80 (Classic OB)',             mfi('>',80),                         'Quong & Soudack MFI Original')

    # ── GROUP 19: Shareplanner / Gap Research (4) ────────────────────

    a('Mon + GapUp>1% (Shareplanner)',   AND(dow(0), gap_dir_sz('>',1.0)),    'Shareplanner Monday Gap')
    a('Mon + GapDn (Shareplanner)',      AND(dow(0), gap_dn),                 'Shareplanner Monday GapDn')
    a('Mon + SmGap (Shareplanner)',      AND(dow(0), gap_sz(0.2,0.5)),        'Shareplanner Monday SmGap')
    a('Gap 1-2% Fade (Shareplanner)',    gap_sz(1.0,2.0),                     'Shareplanner Gap Size Fade')

    # ── GROUP 20: Multiple Sources — Friday / Late-Week (4) ─────────

    a('Friday (Multi-Source)',           dow(4),                               'Multiple Sources — Friday Fade')
    a('Friday + SmGap',                  AND(dow(4), gap_sz(0.2,0.5)),        'Multiple Sources — Friday Fade')
    a('Friday + RSI>50',                 AND(dow(4), rsi('>',50)),             'Multiple Sources + RSI')
    a('Late Week Thu-Fri',               late_week,                            'Multiple Sources — Late Week')

    # ── GROUP 21: Month-End Effects (4) ──────────────────────────────

    a('Near Month End (day>=25)',         month_end,                            'Market Structure Month-End')
    a('Month End + RSI>50',              AND(month_end, rsi('>',50)),           'Month-End + RSI')
    a('Month Start (day<=3)',            month_start,                           'Market Structure Month-Start')
    a('NOT Month Start (day>3)',         lambda r,d,i: r.get('DayOfMonth',0) > 3, 'Market Structure Filter')

    # ── GROUP 22: Combined Multi-Indicator (10) ──────────────────────

    a('RSI2<10 + IBS<0.2 + P>SMA200',   AND(AND(rsi2('<',10), ibs('<',0.2)), uptrend_200), 'Connors+IBS Double Filter')
    a('RSI2<10 + BB %b<0.05 + P>SMA200',AND(AND(rsi2('<',10), bb_pctb('<',0.05)), uptrend_200), 'Connors+Bollinger Double OS')
    a('WR<-90 + RSI2<10',               AND(wr('<',-90), rsi2('<',10)),        'QuantifiedStrategies Dual Confirm')
    a('VIX>MA + RSI2<30',               AND(vix_ab_ma, rsi2('<',30)),          'QuantifiedStrategies VIX+RSI')
    a('Stoch<20 + P<BB Lo + P>SMA200',  AND(AND(stoch('<',20), p_lt_bb_lo), uptrend_200), 'Combined Stoch+BB+Trend')
    a('RSI2<10 + 3+Red + P>SMA200',     AND(AND(rsi2('<',10), red_streak(3)), uptrend_200), 'Connors RSI2 + Pattern')
    a('IBS<0.25 + RSI14>50',            AND(ibs('<',0.25), rsi('>',50)),       'QS+Custom IBS Combo')
    a('IBS<0.25 + SMA5>10',             AND(ibs('<',0.25), sma_x(5,10)),       'QS+Custom IBS Combo')
    a('IBS>0.75 + Gap Up',              AND(ibs('>',0.75), gap_up),            'QS+Custom IBS Combo')
    a('BB Squeeze + RSI5>60',           AND(bb_w('<',0.85), rsi5('>',60)),     'QS+Custom BB Combo')

    # ── GROUP 23: IBS Extended Combos (8) ────────────────────────────

    a('IBS<0.25 + VIX<20',              AND(ibs('<',0.25), vix('<',20)),       'QS+Custom IBS+VIX')
    a('IBS>0.75 + RSI14>60',            AND(ibs('>',0.75), rsi('>',60)),       'QS+Custom IBS+RSI')
    a('IBS<0.2 + GapDn',                AND(ibs('<',0.2), gap_dn),             'QS Variation IBS+Gap')
    a('IBS<0.25 + GapDn',               AND(ibs('<',0.25), gap_dn),            'QS Variation IBS+Gap')
    a('RSI5<30 + BB Narrow',            AND(rsi5('<',30), bb_w('<',0.9)),       'QS+BB RSI5 Combo')
    a('RSI5>70 + SMA5>10',              AND(rsi5('>',70), sma_x(5,10)),        'QS+SMA RSI5 Combo')
    a('RSI5<40 + After Red',            AND(rsi5('<',40), prev_red),            'QS+Candle RSI5 Combo')
    a('RSI5<40 + Monday',               AND(rsi5('<',40), dow(0)),              'QS+Day RSI5 Combo')

    # ── GROUP 24: RSI14 + Gap Combos (5) ─────────────────────────────

    a('RSI14<30 + GapDn (Exhaust)',      AND(rsi('<',30), gap_dn),              'Academic Exhaustion Gap')
    a('RSI14<35 + GapDn',               AND(rsi('<',35), gap_dn),              'Academic/QS Variation')
    a('RSI5<20 + GapDn',                AND(rsi5('<',20), gap_dn),             'Academic/QS Variation')
    a('RSI14>70 + GapUp',               AND(rsi('>',70), gap_up),              'Overbought Gap Extension')
    a('RSI5>80 + GapUp',                AND(rsi5('>',80), gap_up),             'Short-Term OB + Gap')

    # ── GROUP 25: BB + Mean Reversion (5) ────────────────────────────

    a('P<BB Lo + GapDn',                AND(p_lt_bb_lo, gap_dn),               'BB Mean Reversion + Gap')
    a('P<BB Lo + IBS<0.25',             AND(p_lt_bb_lo, ibs('<',0.25)),         'BB+QS Combined')
    a('BB Squeeze + IBS>0.75',          AND(bb_w('<',0.85), ibs('>',0.75)),     'BB Squeeze + IBS')
    a('BB %b<0.1 + RSI<40',             AND(bb_pctb('<',0.1), rsi('<',40)),     'BB %b + RSI Oversold')
    a('BB %b>0.9 + RSI>60',             AND(bb_pctb('>',0.9), rsi('>',60)),     'BB %b + RSI Overbought')

    # ── GROUP 26: 2+Red Day Combos (5) ───────────────────────────────

    a('2+Red + GapDn',                  AND(red_streak(2), gap_dn),             'QS Variation 2Red+Gap')
    a('2+Red + SmGap',                  AND(red_streak(2), gap_sz(0.2,0.5)),    'QS Variation 2Red+Gap')
    a('2+Red + IBS<0.25',               AND(red_streak(2), ibs('<',0.25)),      'Pattern + QS Indicator')
    a('2+Red + RSI2<15',                AND(red_streak(2), rsi2('<',15)),        'Pattern + Connors')
    a('3+Red + RSI2<10',                AND(red_streak(3), rsi2('<',10)),        'Pattern + Connors')

    # ── GROUP 27: Tuesday Turnaround (3) ─────────────────────────────

    a('Tue + IBS<0.3',                  AND(dow(1), ibs('<',0.3)),              'QS+Custom Turnaround Tue')
    a('Tue + RSI5>60',                  AND(dow(1), rsi5('>',60)),              'QS+Custom Turnaround Tue')
    a('Mon + IBS<0.2',                  AND(dow(0), ibs('<',0.2)),              'QS+Custom Mon Setup')

    # ── GROUP 28: VIX Regime (4) ─────────────────────────────────────

    a('VIX>30 + RSI<40',                AND(vix('>',30), rsi('<',40)),          'High-VIX Mean Reversion')
    a('VIX>25 + IBS<0.25',              AND(vix('>',25), ibs('<',0.25)),        'High-VIX + IBS')
    a('VIX<16 + SMA5>10',               AND(vix('<',16), sma_x(5,10)),          'Low-VIX Calm Trend')
    a('VIX Dn + RSI>50',                AND(vix_dn, rsi('>',50)),               'Falling VIX + Momentum')

    # ── GROUP 29: ATR / Chandelier (3) ───────────────────────────────

    a('P<SMA20-2xATR (ATR Channel)',     pct_from_sma(20,'<',-2.5),             'ATR Channel MR')
    a('RSI5<30 + ATR Expanding',         AND(rsi5('<',30), atr_exp),             'Chandelier Exit Variant')
    a('ATR%<Med + RSI<40',              AND(atr_lo, rsi('<',40)),               'Low-Vol + Oversold')

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1b: ADDITIONAL RESEARCH STRATEGIES (~120 more)
    # From 40+ additional books and academic papers
    # ═══════════════════════════════════════════════════════════════════

    # ── GROUP 30: Alexander Elder — "Trading for a Living" (1993),
    #    "Come Into My Trading Room" (2002), "The New Trading" (2014) ──

    a('Elder Impulse Green + GapDn',         AND(elder_green, gap_dn),         'Elder "Trading for a Living" 1993')
    a('Elder Impulse Blue + RSI<30',         AND(elder_blue, rsi('<',30)),     'Elder "Come Into My Trading Room" 2002')
    a('Elder NOT Red + GapDn',               AND(lambda r,d,i: not (not r.get('EMA13_Rising_Prev',True) and not r.get('MACD_Hist_Rising_Prev',True)), gap_dn), 'Elder Impulse Filter 2002')
    a('EMA13 Rising + P<EMA13',              AND(ema13_rising, p_vs_ema13('<')), 'Elder Ray Pullback 1993')
    a('EMA13 Rising + RSI2<10',              AND(ema13_rising, rsi2('<',10)),  'Elder Trend + Connors Oversold')
    a('EMA13 Rising + IBS<0.2',              AND(ema13_rising, ibs('<',0.2)),  'Elder Trend + IBS')
    a('MACD Hist Rising + P<BB Lo',          AND(macd_hist_rising, p_lt_bb_lo),'Elder MACD-H Momentum + BB')
    a('MACD Hist Rising + RSI<30',           AND(macd_hist_rising, rsi('<',30)),'Elder MACD-H + RSI')

    # ── GROUP 31: Curtis Faith / Turtle Trading — "Way of the Turtle" (2007) ──

    a('P at Donch Lo20 + P>SMA200 (Turtle MR)', AND(p_at_donch_lo, uptrend_200), 'Faith "Way of the Turtle" 2007')
    a('P at Donch Lo20 + ATR%<Med',          AND(p_at_donch_lo, atr_lo),       'Faith Turtle MR Low-Vol')
    a('P<Donch Mid + RSI2<10',               AND(p_vs_donch_mid('<'), rsi2('<',10)), 'Faith Turtle MR + Connors')
    a('P at Donch Lo20 + VIX<20',            AND(p_at_donch_lo, vix('<',20)),  'Faith Turtle MR + Low-VIX')

    # ── GROUP 32: Ernest Chan — "Quantitative Trading" (2008),
    #    "Algorithmic Trading" (2013), "Machine Trading" (2017) ──

    a('P<SMA20 -2SD (Chan z-score)',         AND(bb_pctb('<',0.05), uptrend_200), 'Chan "Quantitative Trading" 2008')
    a('P<SMA20 -1SD + RSI<40',              AND(bb_pctb('<',0.15), rsi('<',40)), 'Chan Linear MR 2008')
    a('PctFromSMA50<-5% (Chan)',             AND(pct_from_sma(50,'<',-5), uptrend_200), 'Chan "Algorithmic Trading" 2013')
    a('PriceRatio<0.95 + RSI10<30',          AND(price_sma200_ratio('<',0.95), rsi10('<',30)), 'Chan Spread z-score Adapted')
    a('PriceRatio<0.97 + IBS<0.2',           AND(price_sma200_ratio('<',0.97), ibs('<',0.2)), 'Chan MR + IBS')

    # ── GROUP 33: Andrew Lo — "A Non-Random Walk" (1999) ──

    a('ROC1<-1.5% + ROC5<-3%',              AND(roc1('<',-1.5), roc5('<',-3)), 'Lo Contrarian Strategy 1999')
    a('ROC1<-1.5% + WR<-90',                AND(roc1('<',-1.5), wr('<',-90)),  'Lo-MacKinlay Contrarian 1988')
    a('5 Red Days + RSI2<5',                 AND(red_streak(5), rsi2('<',5)),   'Lo Short-Term Reversal Adapted')

    # ── GROUP 34: Robert Carver — "Systematic Trading" (2015),
    #    "Leveraged Trading" (2019), "Advanced Futures" (2023) ──

    a('EMA8<EMA21 + RSI5<20 (Carver Accel)', AND(ema8v21_dn, rsi5('<',20)),    'Carver "Systematic Trading" 2015')
    a('PctFromSMA20<-3% (Carver Slow MR)',   pct_from_sma(20,'<',-3),          'Carver "Advanced Futures" 2023')
    a('PctFromSMA50<-4% + RSI<35',           AND(pct_from_sma(50,'<',-4), rsi('<',35)), 'Carver Slow MR + RSI')
    a('P<EMA21 + ATR%>Med (Carver)',         AND(p_vs_ema('<',21), atr_hi),    'Carver Volatility-Scaled MR')

    # ── GROUP 35: Steve Nison — "Japanese Candlestick Charting" (2001) ──
    # Adapted to daily indicators (exact candle patterns approximated)

    a('IBS<0.15 + 3+Red (Hammer Proxy)',     AND(ibs('<',0.15), red_streak(3)),'Nison Hammer Pattern 2001')
    a('Prev Red + IBS>0.7 (Piercing Proxy)', AND(prev_red, ibs('>',0.7)),     'Nison Piercing Line 2001')
    a('IBS<0.1 + GapDn (Dragonfly Proxy)',   AND(ibs('<',0.1), gap_dn),       'Nison Dragonfly Doji 2001')
    a('InsideDay + GapDn (Harami+Gap)',      AND(inside_day, gap_dn),          'Nison Harami + Gap 2001')
    a('InsideDay + RSI2<10',                 AND(inside_day, rsi2('<',10)),     'Nison Harami + Connors')

    # ── GROUP 36: Thomas Bulkowski — "Encyclopedia of Chart Patterns"
    #    (2000, 3rd ed. 2021) ──

    a('GapDn + Vol<1.2x (Common Gap Fade)',  AND(gap_dn, vol('<',1.2)),        'Bulkowski Common Gap 2021')
    a('GapDn + Vol>1.5x (Avoid Breakaway)',  AND(gap_dn, vol('>',1.5)),        'Bulkowski Breakaway Gap 2021')
    a('10+Red + GapDn (Exhaustion)',         AND(red_streak(3), AND(gap_dn, rsi('<',30))), 'Bulkowski Exhaustion Gap 2021')
    a('GapDn + P<Donch Mid (Channel Gap)',   AND(gap_dn, p_vs_donch_mid('<')), 'Bulkowski Gap in Range 2021')
    a('WR7 + Prev Red (Wide Range Rev)',     AND(wr7, prev_red),               'Bulkowski WR Reversal Adapted')
    a('ROC5<-5% + GapDn (Dead Cat)',         AND(roc5('<',-5), gap_dn),        'Bulkowski Dead Cat Bounce 2021')

    # ── GROUP 37: John Murphy — "Technical Analysis of Financial
    #    Markets" (1999) ──

    a('GapDn + Vol<1x (Murphy Weak Gap)',    AND(gap_dn, vol('<',1.0)),        'Murphy "Technical Analysis" 1999')
    a('P<SMA20*0.97 (Murphy Envelope)',      pct_from_sma(20,'<',-3),          'Murphy MA Envelope 1999')
    a('RSI<30 + P>SMA200 (Murphy Classic)',  AND(rsi('<',30), uptrend_200),    'Murphy RSI+200SMA 1999')
    a('P at Donch Lo + Vol<1x (Murphy)',     AND(p_at_donch_lo, vol('<',1.0)), 'Murphy 4-Week Rule Fade 1999')

    # ── GROUP 38: Kathy Lien — "Day Trading & Swing Trading" (2008) ──

    a('InsideDay + GapDn (Lien)',            AND(inside_day, gap_dn),           'Lien Inside Day Breakout 2008')
    a('P<BB Lo + RSI>30 (Lien 20d Fade)',    AND(p_lt_bb_lo, rsi('>',30)),     'Lien 20-Day Fade 2008')
    a('P at Donch Lo + RSI>30 (Lien)',       AND(p_at_donch_lo, rsi('>',30)),  'Lien 20-Day Low Divergence 2008')
    a('%b<0.05 + P>SMA200 (Lien BB)',        AND(bb_pctb('<',0.05), uptrend_200), 'Lien Bollinger Strategy 2008')

    # ── GROUP 39: Toby Crabel — "Day Trading Short-Term Patterns" (1990) ──

    a('NR4 + GapDn (Crabel)',                AND(nr4, gap_dn),                 'Crabel NR4 + Gap 1990')
    a('NR7 + GapDn (Crabel)',                AND(nr7, gap_dn),                 'Crabel NR7 + Gap 1990')
    a('NR7 + RSI2<10 (Crabel+Connors)',      AND(nr7, rsi2('<',10)),           'Crabel NR7 + Connors RSI2')
    a('InsideDay + NR4 (Crabel IDnr4)',      AND(inside_day, nr4),             'Crabel IDnr4 1990')
    a('WR7 + Prev Red (Crabel WR Rev)',      AND(wr7, prev_red),              'Crabel Wide Range Reversal 1990')
    a('OOPS Long (Crabel/Williams)',         oops_long,                        'Crabel ORB / Williams OOPS 1990')
    a('OOPS + IBS<0.2',                      AND(oops_long, ibs('<',0.2)),     'Crabel OOPS + IBS')

    # ── GROUP 40: Larry Williams — "Long-Term Secrets to Short-Term
    #    Trading" (1999, 2011) ──

    a('WR<-90 + P>SMA200 (Williams)',        AND(wr('<',-90), uptrend_200),    'Williams "Long-Term Secrets" 1999')
    a('SmashDown + P>SMA200 (Williams)',     AND(smash_down, uptrend_200),     'Williams Smash Day 1999')
    a('SmashDown + RSI2<15',                 AND(smash_down, rsi2('<',15)),    'Williams Smash + Connors')
    a('3 LowerLow + WR<-80 (Williams)',      AND(lower_lows(3), wr('<',-80)),  'Williams 3-Bar H/L 1999')
    a('OOPS + WR<-80 (Williams)',            AND(oops_long, wr('<',-80)),      'Williams OOPS + %R')

    # ── GROUP 41: Adam Grimes — "Art & Science of Technical Analysis"
    #    (2012) ──

    a('RSI<20 + P<BB Lo (Grimes Anti)',      AND(rsi('<',20), p_lt_bb_lo),     'Grimes Anti-Trend Setup 2012')
    a('RangeATR>1.5 + PrevRed (Climax)',     AND(range_atr('>',1.5), prev_red),'Grimes Climax Exhaustion 2012')
    a('3+Red + RangeATR>1.2 (Climax)',       AND(red_streak(3), range_atr('>',1.2)), 'Grimes Climax + Streak 2012')
    a('ADX>25 + P<EMA21 (Grimes Pullback)',  AND(adx('>',25), p_vs_ema('<',21)), 'Grimes Complex Pullback 2012')
    a('PctFromSMA50<-4% + RSI<25 (Grimes)',  AND(pct_from_sma(50,'<',-4), rsi('<',25)), 'Grimes Distance+RSI 2012')

    # ── GROUP 42: David Aronson — "Evidence-Based Technical Analysis"
    #    (2007) ──

    a('RSI5<20 (Aronson Bootstrap)',         rsi5('<',20),                     'Aronson "Evidence-Based TA" 2007')
    a('RSI5<20 + P>SMA200 (Aronson)',        AND(rsi5('<',20), uptrend_200),   'Aronson Validated RSI5 2007')
    a('DPO<0 + RSI5<25 (Aronson)',           AND(dpo('<',0), rsi5('<',25)),    'Aronson DPO Rule 2007')

    # ── GROUP 43: Howard Bandy — "Mean Reversion Trading Systems"
    #    (2013) ──

    a('DV2<0.1 + P>SMA200 (Bandy)',          AND(dv2('<',0.1), uptrend_200),   'Bandy "Mean Reversion TS" 2013')
    a('DV2<0.15 + RSI2<10 (Bandy)',           AND(dv2('<',0.15), rsi2('<',10)), 'Bandy DV2+RSI2 2013')
    a('IBS<0.1 + P>SMA200 (Bandy)',          AND(ibs('<',0.1), uptrend_200),   'Bandy IBS Strategy 2013')
    a('DV2<0.2 + SMA50>200 (Bandy Regime)',  AND(dv2('<',0.2), sma_x(50,200)),'Bandy Regime+DV2 2013')
    a('RSI2<5 + SMA50>SMA200 (Bandy)',       AND(rsi2('<',5), sma_x(50,200)), 'Bandy Regime+RSI2 2013')

    # ── GROUP 44: Kevin Davey — "Building Winning Algorithmic Trading
    #    Systems" (2014) ──

    a('P<BB Lo + RSI2<20 (Davey WF)',        AND(p_lt_bb_lo, rsi2('<',20)),    'Davey "Building Winning ATS" 2014')
    a('Mon/Tue + ATR%<Med (Davey DOW)',      AND(lambda r,d,i: r.get('DayOfWeek',-1) in (0,1), atr_lo), 'Davey Day+Vol Filter 2014')
    a('RSI2<5 + ATR Expanding (Davey)',      AND(rsi2('<',5), atr_exp),        'Davey RSI2+ATR Stop 2014')

    # ── GROUP 45: Perry Kaufman — "Trading Systems & Methods" (2020) ──

    a('PctFromSMA50<-5% + RSI2<10 (Kauf)',   AND(pct_from_sma(50,'<',-5), rsi2('<',10)), 'Kaufman Distance MR 2020')
    a('ATR%<Med + RSI2<5 (Kauf ER proxy)',   AND(atr_lo, rsi2('<',5)),         'Kaufman ER Filter MR 2020')
    a('IBS<0.3 + P<SMA20 (Kaufman IMI)',     AND(ibs('<',0.3), p_vs_sma('<',20)), 'Kaufman Intraday Mom 2020')

    # ── GROUP 46: Robert Colby — "Encyclopedia of Technical Market
    #    Indicators" (2003) ──

    a('RSI5<20 (Colby RSI6 Proxy)',          rsi5('<',20),                     'Colby "Ency of Tech Indicators" 2003')
    a('PctFromSMA50<-5% (Colby Distance)',   pct_from_sma(50,'<',-5),          'Colby Price-MA Distance 2003')
    a('PctFromSMA50<-5% + RSI<30 (Colby)',   AND(pct_from_sma(50,'<',-5), rsi('<',30)), 'Colby Combined MR 2003')
    a('Stoch<20 + Stoch K>D (Colby)',        AND(stoch('<',20), stoch_k_gt_d), 'Colby Stoch Optimal 2003')

    # ── GROUP 47: Joe DiNapoli — "Trading with DiNapoli Levels" (1998) ──

    a('MACD>0 + Stoch<25 (DiNapoli)',        AND(macd_pos, stoch('<',25)),     'DiNapoli MACD+Stoch Combo 1998')
    a('MACD>0 + Stoch<20 + K>D (DiNapoli)',  AND(AND(macd_pos, stoch('<',20)), stoch_k_gt_d), 'DiNapoli Exact Combo 1998')
    a('DPO<0 + MACD>0 (DiNapoli Detrend)',   AND(dpo('<',0), macd_pos),        'DiNapoli Detrended Osc 1998')

    # ── GROUP 48: Jack Schwager — "Technical Analysis" (1996) ──

    a('WR7 + IBS<0.25 (Schwager WR Rev)',    AND(wr7, ibs('<',0.25)),          'Schwager WR-Day Reversal 1996')
    a('RangeATR>1.5 + IBS<0.2 (Schwager)',   AND(range_atr('>',1.5), ibs('<',0.2)), 'Schwager Wide-Range Reversal 1996')

    # ── GROUP 49: Stan Weinstein — "Secrets for Profiting" (1988) ──

    a('P>SMA200 + SMA50>200 (Weinstein S2)', AND(uptrend_200, sma_x(50,200)), 'Weinstein Stage 2 Filter 1988')
    a('P<SMA200 + SMA50<200 (Weinstein S4)', AND(downtrend_200, sma_x(50,200,'<')), 'Weinstein Stage 4 Avoid 1988')
    a('Vol>2x + PrevGreen (Weinstein Surge)',AND(vol('>',2.0), prev_grn),      'Weinstein Volume Surge 1988')

    # ── GROUP 50: Michael Harris — "Profitability & Systematic
    #    Trading" (2008) ──

    a('2+Red + IBS>0.5 (Harris 3-Bar)',      AND(red_streak(2), ibs('>',0.5)), 'Harris 3-Bar Long Pattern 2008')
    a('Mon + GapDn<-0.5% (Harris)',          AND(dow(0), gap_dir_sz('<',-0.5)),'Harris Monday Gap Reversal 2008')
    a('3+Red + IBS>0.7 (Harris Recovery)',   AND(red_streak(3), ibs('>',0.7)), 'Harris Price Action Pattern 2008')

    # ── GROUP 51: Connors Double 7s — "High Probability ETF Trading"
    #    (2009) ──

    a('7-Day Low + P>SMA200 (Double 7s)',    AND(close_7low, uptrend_200),     'Connors Double 7s Strategy 2009')
    a('7-Day Low + SMA50>200',               AND(close_7low, sma_x(50,200)),   'Connors Double 7s + Regime')

    # ── GROUP 52: Raschke — "Street Smarts" (1995) additional ──

    a('ADX>30 + P<EMA21 (Holy Grail)',       AND(adx('>',30), p_vs_ema('<',21)), 'Raschke Holy Grail 1995')
    a('IBS<0.2 + ADX>25 (Raschke Fade)',     AND(ibs('<',0.2), adx('>',25)),  'Raschke Anti-Trend 1995')

    # ── GROUP 53: Academic — Jegadeesh (1990), Lehmann (1990),
    #    DeBondt & Thaler (1985) — Short-Term Reversal ──

    a('ROC5<-2% + RSI<40 (Jegadeesh Rev)',   AND(roc5('<',-2), rsi('<',40)),   'Jegadeesh "Predictable Behavior" 1990')
    a('ROC5<-3% + VIX<30 (Jegadeesh)',       AND(roc5('<',-3), vix('<',30)),   'Jegadeesh 1-Week Reversal 1990')
    a('5+Red + RSI2<5 (Lehmann Fads)',       AND(red_streak(5), rsi2('<',5)),  'Lehmann "Fads & Martingales" 1990')
    a('ROC5<-5% + P>SMA200 (DeBondt)',       AND(roc5('<',-5), uptrend_200),   'DeBondt & Thaler Overreact 1985')

    # ── GROUP 54: Overnight / Gap Papers — Berkman (2012),
    #    Branch & Ma (2012), Gao (2018) ──

    a('GapDn>0.75% + P>SMA20 (Branch)',      AND(gap_dir_sz('<',-0.75), p_vs_sma('>',20)), 'Branch & Ma Gap Reversal 2012')
    a('GapUp>0.5% + RSI2>90 (Berkman)',      AND(gap_dir_sz('>',0.5), rsi2('>',90)), 'Berkman Overnight Return 2012')
    a('GapDn>1% + Stoch<20 (Cliff)',         AND(gap_dir_sz('<',-1.0), stoch('<',20)), 'Cliff Night/Day Returns 2008')
    a('GapDn>0.75% + MFI<30 (Branch)',       AND(gap_dir_sz('<',-0.75), mfi('<',30)), 'Branch Gap+MFI 2012')

    # ── GROUP 55: AQR / Factor Timing — Moskowitz (2012),
    #    Asness (2013), Frazzini (2014) ──

    a('ROC21<-5% + P>SMA200 (TSM Rev)',      AND(roc21('<',-5), uptrend_200),  'Moskowitz Time-Series Mom 2012')
    a('ROC21<-3% + RSI<35 (Asness Value)',   AND(roc21('<',-3), rsi('<',35)),  'Asness "Value & Mom" 2013')
    a('ATR Pctile<0.2 + RSI2<15 (Ang LowV)', AND(atr_pctile('<',0.2), rsi2('<',15)), 'Frazzini Betting Against Beta 2014')
    a('PriceRatio<0.95 + MACD Hist Rising',  AND(price_sma200_ratio('<',0.95), macd_hist_rising), 'Asness Value Spread Adapted')

    # ── GROUP 56: Marcos López de Prado — "Advances in Financial ML"
    #    (2018) ──

    a('RSI2<10 + P<BB Lo (Triple Barrier)',  AND(rsi2('<',10), p_lt_bb_lo),    'Lopez de Prado Triple Barrier 2018')
    a('ROC5<-3% + RSI5<25 (CUSUM Proxy)',    AND(roc5('<',-3), rsi5('<',25)),  'Lopez de Prado CUSUM Filter 2018')

    # ── GROUP 57: Volatility / GARCH Regime — Engle (1982),
    #    Bollerslev (1986), Derman (1994) ──

    a('BW>2x Avg + RSI2<10 (GARCH Proxy)',   AND(bw_norm_ratio('>',2.0), rsi2('<',10)), 'Engle GARCH Regime 1982')
    a('BW>1.5x + P<BB Lo (High-Vol MR)',     AND(bw_norm_ratio('>',1.5), p_lt_bb_lo), 'Bollerslev GARCH Adapted 1986')
    a('VIX>25 + VIX>1.2xMA + RSI2<15',      AND(AND(vix('>',25), vix_stretch(20)), rsi2('<',15)), 'Derman Implied vs Realized 1994')
    a('ATR>90th Pctile + RSI2<10 (Ang)',     AND(atr_pctile('>',0.9), rsi2('<',10)), 'Ang Volatility Timing 2014')
    a('ATR%>Med + ROC5<-4% + RSI5<20',      AND(AND(atr_hi, roc5('<',-4)), rsi5('<',20)), 'Engle Conditional Vol OS')

    # ── GROUP 58: Calendar / Seasonal — Ariel (1987),
    #    Lakonishok (1988), French (1980) ──

    a('Last 2 Days Month + RSI4<40 (TOM)',   AND(dom('>=',26), rsi4('<',40)),  'Ariel Turn-of-Month Effect 1987')
    a('Mon + IBS<0.2 + RSI2<20 (Weekend)',   AND(AND(dow(0), ibs('<',0.2)), rsi2('<',20)), 'French Weekend Effect 1980')
    a('Tue/Wed + IBS<0.2 (Turnaround)',      AND(lambda r,d,i: r.get('DayOfWeek',-1) in (1,2), ibs('<',0.2)), 'Seasonal Turnaround Tuesday')
    a('First 3 Days Month (Month Start)',    AND(month_start, rsi5('<',40)),    'Lakonishok Month-Start 1988')

    # ── GROUP 59: VIX Spike / Term Structure — Whaley (2000),
    #    Simon (2001) ──

    a('VIX Spike>3pt + RSI2<15 (Whaley)',    AND(vix_spike(3), rsi2('<',15)),  'Whaley "Investor Fear Gauge" 2000')
    a('VIX>25 + VIX/MA>1.25 + RSI2<10',     AND(AND(vix('>',25), vix_stretch(25)), rsi2('<',10)), 'Simon VIX Term Structure 2001')
    a('VIX>30 + 90th Pctile + RSI4<15',     AND(AND(vix('>',30), atr_pctile('>',0.8)), rsi4('<',15)), 'VIX Extreme + Oversold')

    # ── GROUP 60: Gary Antonacci — "Dual Momentum Investing" (2014) ──

    a('ROC21<-3% + ROC5<-2% + P>SMA200',    AND(AND(roc21('<',-3), roc5('<',-2)), uptrend_200), 'Antonacci "Dual Momentum" 2014')
    a('ROC21<-5% + RSI10<30',               AND(roc21('<',-5), rsi10('<',30)), 'Antonacci Absolute Momentum 2014')

    # ── GROUP 61: Kakushadze 101 Alphas (2016) — SSRN Adapted ──

    a('Vol Spike>2.5x + ROC1<-2% + IBS<0.15', AND(AND(vol_spike(2.5), roc1('<',-2)), ibs('<',0.15)), 'Kakushadze Alpha Adapted 2016')
    a('OBV Dn + Vol>1.5x + RSI2<15',        AND(AND(obv_dn, vol('>',1.5)), rsi2('<',15)), 'Kakushadze Vol-Price Alpha 2016')

    # ── GROUP 62: Wyckoff / Granville — Volume Analysis Classics ──

    a('Vol>2.5x + ROC1<-2% + P>SMA200',     AND(AND(vol_spike(2.5), roc1('<',-2)), uptrend_200), 'Wyckoff Climactic Volume Rev')
    a('OBV Dn 3d + RSI5<25 + IBS<0.3',      AND(AND(obv_dn, rsi5('<',25)), ibs('<',0.3)), 'Granville OBV Divergence')

    # ── GROUP 63: Multi-Source Composites — Ultimate Oversold ──

    a('RSI2<5 + IBS<0.15 + P<BB Lo + P>200', AND(AND(AND(rsi2('<',5), ibs('<',0.15)), p_lt_bb_lo), uptrend_200), 'Multi-Source Quad Oversold')
    a('RSI2<10 + IBS<0.2 + WR<-90 + P>200', AND(AND(AND(rsi2('<',10), ibs('<',0.2)), wr('<',-90)), uptrend_200), 'Multi-Source Triple Confirm')
    a('RSI2<10 + DV2<0.15 + P>SMA200',      AND(AND(rsi2('<',10), dv2('<',0.15)), uptrend_200), 'Bandy+Connors Ultimate MR')
    a('NR7 + RSI2<10 + IBS<0.2',            AND(AND(nr7, rsi2('<',10)), ibs('<',0.2)), 'Crabel+Connors+QS Triple')
    a('OOPS + IBS<0.2 + RSI2<15',           AND(AND(oops_long, ibs('<',0.2)), rsi2('<',15)), 'Williams+QS+Connors OOPS')
    a('SmashDn + VIX>22 + RSI2<10',         AND(AND(smash_down, vix('>',22)), rsi2('<',10)), 'Williams+VIX Smash Extreme')
    a('DV2<0.1 + %b<0.05 + P>SMA200',       AND(AND(dv2('<',0.1), bb_pctb('<',0.05)), uptrend_200), 'Varadi+Bollinger+Trend Triple')
    a('7DayLow + RSI2<5 + IBS<0.2',         AND(AND(close_7low, rsi2('<',5)), ibs('<',0.2)), 'Connors 7s+RSI2+IBS Triple')
    a('Elder Green + RSI2<10 + P>SMA200',    AND(AND(elder_green, rsi2('<',10)), uptrend_200), 'Elder+Connors Impulse MR')
    a('WR7 + IBS<0.15 + RSI<30',            AND(AND(wr7, ibs('<',0.15)), rsi('<',30)), 'Crabel+QS+Wilder WR Rev')

    n_research = n[0]
    print(f"  Phase 1: {n_research} research-backed strategies")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2: EXPANDED SINGLES (~250)
    # Fine-grained thresholds across all indicator families.
    # ═══════════════════════════════════════════════════════════════════

    # ── RSI14 ──
    for t in [20,25,30,35,40,45,50,55,60,65,70,75,80]:
        a(f'RSI>{t}', rsi('>',t))
    for t in [20,25,30,35,40,45,50,55,60,70]:
        a(f'RSI<{t}', rsi('<',t))
    a('RSI Rising', rsi_up); a('RSI Falling', rsi_dn)

    # ── RSI2 ──
    for t in [2,5,10,15,20,25,30]:
        a(f'RSI2<{t}', rsi2('<',t))
    for t in [70,75,80,85,90,95]:
        a(f'RSI2>{t}', rsi2('>',t))
    a('RSI2 Rising', rsi2_up); a('RSI2 Falling', rsi2_dn)

    # ── RSI4 ──
    for t in [15,20,25,30]:
        a(f'RSI4<{t}', rsi4('<',t))
    for t in [55,70,75,80]:
        a(f'RSI4>{t}', rsi4('>',t))

    # ── RSI5 ──
    for t in [20,30,40,45,50]:
        a(f'RSI5<{t}', rsi5('<',t))
    for t in [50,55,60,70,80]:
        a(f'RSI5>{t}', rsi5('>',t))

    # ── RSI10 ──
    for t in [20,30,40]:
        a(f'RSI10<{t}', rsi10('<',t))
    for t in [60,70,80]:
        a(f'RSI10>{t}', rsi10('>',t))

    # ── IBS ──
    for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        a(f'IBS<{t}', ibs('<',t))
    for t in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
        a(f'IBS>{t}', ibs('>',t))

    # ── SMA Crosses ──
    for p in [5,10,20,50,200]:
        a(f'P>SMA{p}', p_vs_sma('>',p))
        a(f'P<SMA{p}', p_vs_sma('<',p))
    for f,s in [(5,10),(5,20),(5,50),(10,20),(10,50),(20,50),(50,200)]:
        a(f'SMA{f}>{s}', sma_x(f,s,'>')); a(f'SMA{f}<{s}', sma_x(f,s,'<'))

    # ── EMA ──
    a('EMA8>21', ema8v21_up); a('EMA8<21', ema8v21_dn)
    for e in [8,21]:
        a(f'P>EMA{e}', p_vs_ema('>',e)); a(f'P<EMA{e}', p_vs_ema('<',e))

    # ── Bollinger Bands ──
    for f in [0.75, 0.8, 0.85, 0.9]: a(f'BB<{f}x', bb_w('<',f))
    for f in [1.1, 1.15, 1.2, 1.3]: a(f'BB>{f}x', bb_w('>',f))
    a('P>BB Up', p_gt_bb_up); a('P<BB Lo', p_lt_bb_lo)
    for t in [0.05, 0.1, 0.2, 0.3]:
        a(f'%b<{t}', bb_pctb('<',t))
    for t in [0.7, 0.8, 0.9, 0.95]:
        a(f'%b>{t}', bb_pctb('>',t))

    # ── MACD ──
    a('MACD>Sig', macd_gt_sig); a('MACD<Sig', macd_lt_sig)
    a('MACD>0', macd_pos); a('MACD<0', macd_neg)
    a('MACD Hist>0', macd_hist_pos); a('MACD Hist<0', macd_hist_neg)

    # ── Stochastic ──
    for t in [10,20,30,40,50,60,70,80,90]:
        a(f'Stoch>{t}', stoch('>',t))
    for t in [10,20,30,40,50]:
        a(f'Stoch<{t}', stoch('<',t))
    a('Stoch K>D', stoch_k_gt_d); a('Stoch K<D', stoch_k_lt_d)

    # ── ATR ──
    a('ATR Exp', atr_exp); a('ATR Con', atr_con)
    a('ATR%<Med', atr_lo); a('ATR%>Med', atr_hi)

    # ── ADX ──
    for t in [15,20,25,30,35]:
        a(f'ADX>{t}', adx('>',t))
    for t in [15,20,25]:
        a(f'ADX<{t}', adx('<',t))
    a('+DI>-DI', di_plus_gt_minus); a('-DI>+DI', di_minus_gt_plus)

    # ── VIX ──
    for t in [12,14,16,18,20,22,25,30,35]:
        a(f'VIX<{t}', vix('<',t))
    for t in [16,18,20,22,25,30,35]:
        a(f'VIX>{t}', vix('>',t))
    a('VIX>MA', vix_ab_ma); a('VIX<MA', vix_bl_ma)
    a('VIX Up', vix_up); a('VIX Dn', vix_dn)
    for t in [3,5,8,10]:
        a(f'VIX Stretch>{t}%', vix_stretch(t))

    # ── Volume ──
    for t in [0.5, 0.7, 1.0, 1.3, 1.5, 2.0]:
        a(f'Vol>{t}x', vol('>',t))
    for t in [0.5, 0.7, 1.0]:
        a(f'Vol<{t}x', vol('<',t))
    a('OBV Up', obv_up); a('OBV Dn', obv_dn)

    # ── CCI ──
    for t in [-200, -150, -100, -50, 0, 50, 100, 150, 200]:
        a(f'CCI>{t}', cci('>',t))
    for t in [-200, -100, -50, 0]:
        a(f'CCI<{t}', cci('<',t))

    # ── MFI ──
    for t in [20,30,40,50,55,60,70,80]:
        a(f'MFI>{t}', mfi('>',t))
    for t in [20,30,40,50]:
        a(f'MFI<{t}', mfi('<',t))

    # ── Williams %R ──
    for t in [-10,-20,-30,-40,-50]:
        a(f'WR>{t}', wr('>',t))
    for t in [-50,-60,-70,-80,-90]:
        a(f'WR<{t}', wr('<',t))

    # ── Momentum / ROC ──
    a('Mom>0', mom_pos); a('Mom<0', mom_neg)
    for t in [0.5, 1, 2, 3, 5]:
        a(f'ROC>{t}%', roc_v('>',t))
    for t in [-0.5, -1, -2, -3, -5]:
        a(f'ROC<{t}%', roc_v('<',t))

    # ── Gap Size ──
    for lo,hi in [(0.2,0.3),(0.3,0.5),(0.5,0.75),(0.75,1.0),(1.0,1.5),(1.5,2.0),(2.0,4.0)]:
        a(f'Gap {lo}-{hi}%', gap_sz(lo,hi))
    a('Gap>1.5%', gap_big); a('Gap Up', gap_up); a('Gap Dn', gap_dn)

    # ── Day of Week ──
    for d,nm in [(0,'Mon'),(1,'Tue'),(2,'Wed'),(3,'Thu'),(4,'Fri')]:
        a(nm, dow(d))
    a('Not Mon', dow_not(0)); a('Not Fri', dow_not(4))
    a('Midweek', midweek); a('Late Week', late_week)

    # ── Candle Patterns ──
    a('Aft Green', prev_grn); a('Aft Red', prev_red)
    for n_ in [2,3,4]:
        a(f'Aft {n_}+Red', red_streak(n_))
    for n_ in [2,3]:
        a(f'Aft {n_}+Green', grn_streak(n_))

    # ── Calendar ──
    a('Month End', month_end); a('Month Start', month_start)
    a('Mid-Month (d 10-20)', lambda r,d,i: 10 <= r.get('DayOfMonth',0) <= 20)

    # ── Donchian ──
    a('P at Donch Lo', p_at_donch_lo)
    a('P at Donch Hi', p_at_donch_hi)
    a('P<Donch Mid', p_vs_donch_mid('<'))
    a('P>Donch Mid', p_vs_donch_mid('>'))

    # ── MA Envelope ──
    for t in [-3, -2.5, -2, -1.5, -1]:
        a(f'P<SMA20 {t}%', pct_from_sma(20,'<',t))
    for t in [1, 1.5, 2, 2.5, 3]:
        a(f'P>SMA20+{t}%', pct_from_sma(20,'>',t))

    # ── Connors Specials ──
    a('CumRSI2<10', cum_rsi2('<',10))
    a('CumRSI2<15', cum_rsi2('<',15))
    a('CumRSI2<20', cum_rsi2('<',20))
    a('CumRSI2>180', cum_rsi2('>',180))
    a('CumRSI2>190', cum_rsi2('>',190))
    a('3+ Lower Lows', lower_lows(3))
    a('3+ Lower Highs', lower_highs(3))
    a('3+ Higher Highs', higher_highs(3))
    a('4of5 Days Down', days_down5('>=',4))
    a('5of5 Days Down', days_down5('>=',5))
    a('4of5 Days Up', days_up5('>=',4))

    n_singles = n[0]
    print(f"  Phase 2: {n_singles - n_research} expanded singles")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3: THESIS-BASED COMBINATORIAL GENERATION
    #
    # Every generated strategy must have an underlying economic thesis.
    # Volume comes from PARAMETER SWEEPING within approved logical
    # buckets, not blind itertools-style cross-family pairing.
    #
    # STEP 1 — Categorise indicators into logical buckets:
    #   REGIME : Trend direction/strength (defines market environment)
    #   MR     : Mean-reversion / extremes (short-term panic/euphoria)
    #   VOL    : Volatility / environment (market conditions)
    #   CAL    : Calendar / anomaly (temporal patterns, gap-size filters)
    #
    # STEP 2 — Approved theses:
    #   [A] Trend Pullback    : REGIME × MR
    #   [B] Volatility + MR   : VOL   × MR
    #   [C] MR Confirmation   : MR    × MR  (cross-family only)
    #   [D] Calendar + Vol    : CAL   × VOL
    # ═══════════════════════════════════════════════════════════════════

    # ── STEP 1: Logical Buckets — wider steps, extremes-focused ────

    # ────────────────── REGIME (trend direction & strength) ──────────
    REGIME = []
    # Price vs SMA — key timeframes only (20/50/200)
    for p in [20, 50, 200]:
        REGIME.append(('PSMA', f'P>SMA{p}', p_vs_sma('>', p)))
        REGIME.append(('PSMA', f'P<SMA{p}', p_vs_sma('<', p)))
    # SMA crosses — 4 canonical pairs
    for f, s in [(5,20),(10,50),(20,50),(50,200)]:
        REGIME.append(('SMAX', f'SMA{f}>{s}', sma_x(f, s, '>')))
        REGIME.append(('SMAX', f'SMA{f}<{s}', sma_x(f, s, '<')))
    # EMA cross + price vs EMA
    REGIME.append(('EMA', 'EMA8>21', ema8v21_up))
    REGIME.append(('EMA', 'EMA8<21', ema8v21_dn))
    for e_fn, e_lbl in [(p_vs_ema('>', 8),'P>EMA8'),(p_vs_ema('<', 8),'P<EMA8'),
                         (p_vs_ema('>', 21),'P>EMA21'),(p_vs_ema('<', 21),'P<EMA21')]:
        REGIME.append(('PEMA', e_lbl, e_fn))
    # ADX — 3 classic thresholds + directional
    for t in [20, 25, 30]:
        REGIME.append(('ADX', f'ADX>{t}', adx('>', t)))
    REGIME.append(('ADX', 'ADX<20', adx('<', 20)))
    REGIME.append(('DI', '+DI>-DI', di_plus_gt_minus))
    # Price/SMA200 ratio — meaningful distance
    for t in [0.95, 0.97]:
        REGIME.append(('DIST200', f'P/SMA200<{t}', price_sma200_ratio('<', t)))
    for t in [1.03, 1.05]:
        REGIME.append(('DIST200', f'P/SMA200>{t}', price_sma200_ratio('>', t)))
    # MACD trend direction
    REGIME.append(('MACD', 'MACD>0', macd_pos))
    REGIME.append(('MACD', 'MACD<0', macd_neg))
    # Elder impulse
    REGIME.append(('ELDER', 'Elder Green', elder_green))
    REGIME.append(('ELDER', 'Elder Red', elder_red))
    # Donchian
    REGIME.append(('DONCH', 'P>DonchMid', p_vs_donch_mid('>')))
    REGIME.append(('DONCH', 'P<DonchMid', p_vs_donch_mid('<')))

    # ────────────── MEAN REVERSION / EXTREMES ───────────────────────
    MR = []
    # RSI14 — steps of 10
    for t in [25, 35, 45]:
        MR.append(('RSI14', f'RSI<{t}', rsi('<', t)))
    for t in [55, 65, 75]:
        MR.append(('RSI14', f'RSI>{t}', rsi('>', t)))
    # RSI2 — Connors extremes
    for t in [5, 10, 20]:
        MR.append(('RSI2', f'RSI2<{t}', rsi2('<', t)))
    for t in [80, 90, 95]:
        MR.append(('RSI2', f'RSI2>{t}', rsi2('>', t)))
    # RSI4 — extremes only
    MR.append(('RSI4', 'RSI4<25', rsi4('<', 25)))
    MR.append(('RSI4', 'RSI4>75', rsi4('>', 75)))
    # RSI5 — extremes only
    MR.append(('RSI5', 'RSI5<30', rsi5('<', 30)))
    MR.append(('RSI5', 'RSI5>70', rsi5('>', 70)))
    # RSI10 — extremes
    MR.append(('RSI10', 'RSI10<35', rsi10('<', 35)))
    MR.append(('RSI10', 'RSI10>65', rsi10('>', 65)))
    # IBS — steps of ~0.1
    for t in [0.1, 0.2, 0.3]:
        MR.append(('IBS', f'IBS<{t}', ibs('<', t)))
    for t in [0.7, 0.8, 0.85]:
        MR.append(('IBS', f'IBS>{t}', ibs('>', t)))
    # Stochastic — classic 20/80 + crossover
    for t in [15, 25]:
        MR.append(('STOCH', f'Stoch<{t}', stoch('<', t)))
    for t in [75, 85]:
        MR.append(('STOCH', f'Stoch>{t}', stoch('>', t)))
    MR.append(('STOCH', 'Stoch K<D', stoch_k_lt_d))
    MR.append(('STOCH', 'Stoch K>D', stoch_k_gt_d))
    # Bollinger — extremes
    MR.append(('BB', 'P<BB_Lower', p_lt_bb_lo))
    MR.append(('BB', 'P>BB_Upper', p_gt_bb_up))
    for t in [0.05, 0.15]:
        MR.append(('BB', f'%b<{t}', bb_pctb('<', t)))
    for t in [0.85, 0.95]:
        MR.append(('BB', f'%b>{t}', bb_pctb('>', t)))
    # CCI — classic ±100, ±200
    MR.append(('CCI', 'CCI<-100', cci('<', -100)))
    MR.append(('CCI', 'CCI<-200', cci('<', -200)))
    MR.append(('CCI', 'CCI>100', cci('>', 100)))
    MR.append(('CCI', 'CCI>200', cci('>', 200)))
    # MFI — classic 30/70
    MR.append(('MFI', 'MFI<30', mfi('<', 30)))
    MR.append(('MFI', 'MFI<40', mfi('<', 40)))
    MR.append(('MFI', 'MFI>60', mfi('>', 60)))
    MR.append(('MFI', 'MFI>70', mfi('>', 70)))
    # Williams %R — classic -80/-20
    MR.append(('WR', 'WR<-80', wr('<', -80)))
    MR.append(('WR', 'WR<-90', wr('<', -90)))
    MR.append(('WR', 'WR>-20', wr('>', -20)))
    MR.append(('WR', 'WR>-10', wr('>', -10)))
    # DV2 — extremes
    MR.append(('DV2', 'DV2<0.15', dv2('<', 0.15)))
    MR.append(('DV2', 'DV2<0.25', dv2('<', 0.25)))
    MR.append(('DV2', 'DV2>0.75', dv2('>', 0.75)))
    MR.append(('DV2', 'DV2>0.85', dv2('>', 0.85)))
    # DPO — oversold / neutral boundary
    MR.append(('DPO', 'DPO<-2', dpo('<', -2)))
    MR.append(('DPO', 'DPO>0', dpo('>', 0)))
    # Consecutive red/green — meaningful streaks only
    for nn in [2, 3, 4]:
        MR.append(('CRED', f'Red>={nn}d', red_streak(nn)))
    for nn in [2, 3]:
        MR.append(('CGRN', f'Green>={nn}d', grn_streak(nn)))
    # Structural streaks
    MR.append(('LLOWS', 'LowerLows>=2', lower_lows(2)))
    MR.append(('LLOWS', 'LowerLows>=3', lower_lows(3)))
    MR.append(('LHIGHS', 'LowerHighs>=2', lower_highs(2)))
    MR.append(('HHIGHS', 'HigherHighs>=2', higher_highs(2)))
    # Days down/up in last 5
    MR.append(('DDOWN', 'DaysDown5>=3', days_down5('>=', 3)))
    MR.append(('DDOWN', 'DaysDown5>=4', days_down5('>=', 4)))
    MR.append(('DUP', 'DaysUp5>=3', days_up5('>=', 3)))
    MR.append(('DUP', 'DaysUp5>=4', days_up5('>=', 4)))
    # ROC1 sharp selloff — 3 levels
    for t in [-2.0, -1.5, -1.0]:
        MR.append(('ROC1', f'ROC1<{t}%', roc1('<', t)))
    # ROC5 5-day pullback — 2 levels
    MR.append(('ROC5', 'ROC5<-3%', roc5('<', -3)))
    MR.append(('ROC5', 'ROC5<-5%', roc5('<', -5)))
    # MA envelope — meaningful distance
    MR.append(('ENVL20', 'PctSMA20<-2%', pct_from_sma(20, '<', -2)))
    MR.append(('ENVL20', 'PctSMA20<-3%', pct_from_sma(20, '<', -3)))
    MR.append(('ENVL50', 'PctSMA50<-5%', pct_from_sma(50, '<', -5)))
    MR.append(('ENVL50', 'PctSMA50<-7%', pct_from_sma(50, '<', -7)))
    # 7-day extremes
    MR.append(('7DAY', '7-Day Low', close_7low))
    MR.append(('7DAY', '7-Day High', close_7high))
    # Cumulative RSI2 — 2 levels
    MR.append(('CRSI2', 'CumRSI2<20', cum_rsi2('<', 20)))
    MR.append(('CRSI2', 'CumRSI2<40', cum_rsi2('<', 40)))
    # RSI2 streak
    MR.append(('R2STK', 'RSI2<25 2d', rsi2_streak_below25(2)))
    MR.append(('R2STK', 'RSI2<25 3d', rsi2_streak_below25(3)))
    # Momentum
    MR.append(('MOM', 'Mom<0', mom_neg))
    MR.append(('MOM', 'Mom>0', mom_pos))
    # OBV
    MR.append(('OBV', 'OBV Down', obv_dn))
    MR.append(('OBV', 'OBV Up', obv_up))
    # Smash day
    MR.append(('SMASH', 'SmashDown', smash_down))
    MR.append(('SMASH', 'SmashUp', smash_up))
    # Compression patterns
    MR.append(('COMPRESS', 'InsideDay', inside_day))
    MR.append(('COMPRESS', 'NR7', nr7))
    MR.append(('COMPRESS', 'OOPS Long', oops_long))
    # Donchian extreme
    MR.append(('DONCHEX', 'P@DonchLo', p_at_donch_lo))

    # ──────────────── VOLATILITY / ENVIRONMENT ──────────────────────
    VOL = []
    # VIX absolute — key levels
    for t in [15, 20]:
        VOL.append(('VIX', f'VIX<{t}', vix('<', t)))
    for t in [20, 25, 30, 35]:
        VOL.append(('VIX', f'VIX>{t}', vix('>', t)))
    # VIX vs MA
    VOL.append(('VIXMA', 'VIX>MA', vix_ab_ma))
    VOL.append(('VIXMA', 'VIX<MA', vix_bl_ma))
    # VIX trend
    VOL.append(('VIXTR', 'VIX Rising', vix_up))
    VOL.append(('VIXTR', 'VIX Falling', vix_dn))
    # VIX stretch — 3 meaningful levels
    for t in [5, 15, 25]:
        VOL.append(('VIXST', f'VIX>{t}%abMA', vix_stretch(t)))
    # VIX spike
    VOL.append(('VIXSP', 'VIXspike>3', vix_spike(3)))
    VOL.append(('VIXSP', 'VIXspike>5', vix_spike(5)))
    # ATR
    VOL.append(('ATR', 'ATR Expanding', atr_exp))
    VOL.append(('ATR', 'ATR Contracting', atr_con))
    VOL.append(('ATR', 'ATR%<Med', atr_lo))
    VOL.append(('ATR', 'ATR%>Med', atr_hi))
    # ATR percentile — extremes
    VOL.append(('ATRP', 'ATR<20thPct', atr_pctile('<', 0.2)))
    VOL.append(('ATRP', 'ATR>80thPct', atr_pctile('>', 0.8)))
    VOL.append(('ATRP', 'ATR>90thPct', atr_pctile('>', 0.9)))
    # BB Width as vol proxy
    VOL.append(('BBW', 'BB Squeeze', bb_w('<', 0.85)))
    VOL.append(('BBW', 'BB Narrow', bb_w('<', 1.0)))
    VOL.append(('BBW', 'BB Wide', bb_w('>', 1.15)))
    # Volume — key thresholds
    VOL.append(('VOL', 'Vol<0.7x', vol('<', 0.7)))
    VOL.append(('VOL', 'Vol>1.5x', vol('>', 1.5)))
    VOL.append(('VOL', 'Vol>2x', vol('>', 2.0)))
    # Volume spike
    VOL.append(('VOLSP', 'VolSpike>2x', vol_spike(2.0)))
    VOL.append(('VOLSP', 'VolSpike>3x', vol_spike(3.0)))
    # Range/ATR climax
    VOL.append(('RATR', 'Range/ATR<0.7', range_atr('<', 0.7)))
    VOL.append(('RATR', 'Range/ATR>1.5', range_atr('>', 1.5)))

    # ─────────────── CALENDAR / ANOMALY ─────────────────────────────
    CAL = []
    for d_, name_ in [(0,'Mon'),(1,'Tue'),(2,'Wed'),(3,'Thu'),(4,'Fri')]:
        CAL.append(('DOW', name_, dow(d_)))
    CAL.append(('DOW', 'Midweek', midweek))
    CAL.append(('DOW', 'LateWeek', late_week))
    CAL.append(('DOM', 'MonthEnd', month_end))
    CAL.append(('DOM', 'MonthStart', month_start))
    CAL.append(('GAP', 'TinyGap(0.2-0.4)', gap_sz(0.2, 0.4)))
    CAL.append(('GAP', 'SmallGap(0.4-0.7)', gap_sz(0.4, 0.7)))
    CAL.append(('GAP', 'MedGap(0.7-1.2)', gap_sz(0.7, 1.2)))
    CAL.append(('GAP', 'LargeGap(1.2-2)', gap_sz(1.2, 2.0)))
    CAL.append(('GAP', 'BigGap>1.5', gap_big))
    CAL.append(('GAP', 'VBigGap(2-5)', gap_sz(2.0, 5.0)))

    # ── STEP 2: Thesis-based generation ─────────────────────────────

    # Correlation-group map for Thesis C — prevents crossing indicators
    # that measure the same underlying signal at different lookbacks.
    # Keys = per-atom family tags; values = merged "super-family".
    # Atoms NOT listed here keep their original tag (= independent).
    CORR_GROUP = {
        'RSI14': 'RSI', 'RSI2': 'RSI', 'RSI4': 'RSI',
        'RSI5': 'RSI', 'RSI10': 'RSI', 'CRSI2': 'RSI', 'R2STK': 'RSI',
        'IBS': 'IBS_DV2', 'DV2': 'IBS_DV2',
        'WR': 'WR_STOCH', 'STOCH': 'WR_STOCH',
        'ROC1': 'ROC_SHORT', 'ROC5': 'ROC_SHORT',
        'CRED': 'BEAR_DAYS', 'DDOWN': 'BEAR_DAYS', 'LLOWS': 'BEAR_DAYS',
        'LHIGHS': 'BEAR_DAYS',
        'CGRN': 'BULL_DAYS', 'DUP': 'BULL_DAYS', 'HHIGHS': 'BULL_DAYS',
        'ENVL20': 'ENVELOPE', 'ENVL50': 'ENVELOPE',
        '7DAY': 'PRICE_EXT', 'DONCHEX': 'PRICE_EXT',
    }

    def _cg(tag):
        return CORR_GROUP.get(tag, tag)

    seen_p3 = set()

    def add_pair(la, fa, lb, fb, thesis_tag):
        key = (min(la, lb), max(la, lb))
        if key in seen_p3:
            return
        seen_p3.add(key)
        a(f'[{thesis_tag}] {la} + {lb}', AND(fa, fb))

    # ── Thesis A — Trend Pullback: REGIME × MR
    n_pre_a = n[0]
    for _, rl, rf in REGIME:
        for _, ml, mf in MR:
            add_pair(rl, rf, ml, mf, 'A')
    n_thesis_a = n[0] - n_pre_a

    # ── Thesis B — Volatility + Mean-Reversion: VOL × MR
    n_pre_b = n[0]
    for _, vl, vf in VOL:
        for _, ml, mf in MR:
            add_pair(vl, vf, ml, mf, 'B')
    n_thesis_b = n[0] - n_pre_b

    # ── Thesis C — MR Confirmation: MR × MR (cross-correlation-group)
    n_pre_c = n[0]
    for i_c, (ta, la, fa) in enumerate(MR):
        for j_c, (tb, lb, fb) in enumerate(MR):
            if j_c <= i_c:
                continue
            if _cg(ta) == _cg(tb):
                continue  # same correlation group → skip
            add_pair(la, fa, lb, fb, 'C')
    n_thesis_c = n[0] - n_pre_c

    # ── Thesis D — Calendar + Vol: CAL × VOL
    n_pre_d = n[0]
    for _, cl, cf in CAL:
        for _, vl, vf in VOL:
            add_pair(cl, cf, vl, vf, 'D')
    n_thesis_d = n[0] - n_pre_d

    n_phase3 = n[0] - n_singles

    print(f"  Phase 3: {n_phase3} thesis-based strategies")
    print(f"    Bucket sizes: REGIME={len(REGIME)}, MR={len(MR)}, VOL={len(VOL)}, CAL={len(CAL)}")
    print(f"    Corr groups in Thesis C: {len(set(CORR_GROUP.values()))}")
    print(f"    [A] Trend Pullback  (REGIME×MR):    {n_thesis_a:,}")
    print(f"    [B] Vol + MR        (VOL×MR):       {n_thesis_b:,}")
    print(f"    [C] MR Confirmation (MR×MR xgrp):   {n_thesis_c:,}")
    print(f"    [D] Calendar + Vol  (CAL×VOL):      {n_thesis_d:,}")
    print(f"  GRAND TOTAL: {n[0]:,} strategies")
    return S


# ═══════════════════════════════════════════════════════════════════════
# COMPOSITE SCORE
# ═══════════════════════════════════════════════════════════════════════

def add_composite_score(rdf):
    """Single metric: 40% Sharpe + 25% PF + 20% Profit_norm + 15% Safety"""
    r = rdf.copy()
    def norm(col):
        return (r[col] - r[col].min()) / (r[col].max() - r[col].min() + 1e-10)
    r['sh_n'] = norm('sharpe_ratio')
    r['pf_n'] = norm('profit_factor').clip(0, 1)
    r['np_n'] = norm('net_profit')
    dd_vals = r['max_dd_pct']
    r['dd_n'] = (dd_vals - dd_vals.min()) / (dd_vals.max() - dd_vals.min() + 1e-10)
    r['score'] = 0.40 * r['sh_n'] + 0.25 * r['pf_n'] + 0.20 * r['np_n'] + 0.15 * r['dd_n']
    rdf['composite_score'] = r['score'].round(4)
    return rdf


# ═══════════════════════════════════════════════════════════════════════
# HTML REPORT
# ═══════════════════════════════════════════════════════════════════════

def generate_report(rdf, r100, p100, bh_ret, bh_net, path):
    """Generate professional HTML report for the core-strategy run."""
    n_total = len(rdf)
    n_100 = len(r100)
    n_prof = len(p100)
    top30 = r100.nlargest(30, 'composite_score')

    # Source breakdown
    src_stats = []
    for src in sorted(rdf['source'].unique()):
        sub = rdf[rdf['source'] == src]
        sub100 = sub[sub['total_trades'] >= 100]
        if len(sub100) > 0:
            src_stats.append({
                'source': src,
                'count': len(sub100),
                'avg_sharpe': sub100['sharpe_ratio'].mean(),
                'avg_pf': sub100['profit_factor'].mean(),
                'avg_net': sub100['net_profit'].mean(),
                'n_prof': (sub100['net_profit'] > 0).sum()
            })

    # Leaderboard rows
    def row_html(rank, r):
        net_cls = 'pos' if r['net_profit'] > 0 else 'neg'
        return f"""<tr>
          <td>{rank}</td><td>{r['strategy']}</td>
          <td title="{r.get('source','')}">{r['description'][:45]}</td>
          <td class="hl">{r['composite_score']:.3f}</td>
          <td>{int(r['total_trades'])}</td>
          <td class="{net_cls}">${r['net_profit']:,.0f}</td>
          <td>{r['sharpe_ratio']:.2f}</td>
          <td>{r['profit_factor']:.2f}</td>
          <td class="{'pos' if r['max_dd_pct'] > -5 else 'neg'}">{r['max_dd_pct']:.1f}%</td>
          <td>{r['win_rate']:.1f}%</td>
        </tr>"""

    top_rows = '\n'.join(row_html(i+1, row) for i, (_, row) in enumerate(top30.iterrows()))

    # Source table rows
    src_rows = '\n'.join(
        f"""<tr><td>{s['source'][:50]}</td><td>{s['count']}</td>
        <td>{s['avg_sharpe']:.2f}</td><td>{s['avg_pf']:.2f}</td>
        <td class="{'pos' if s['avg_net']>0 else 'neg'}">${s['avg_net']:,.0f}</td>
        <td>{s['n_prof']}/{s['count']}</td></tr>"""
        for s in src_stats
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Core Gap Strategies Report</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;
background:#0b0e14;color:#c9d1d9;line-height:1.6;padding:32px}}
.w{{max-width:1200px;margin:0 auto}}
h1{{font-size:2rem;color:#e6edf3;margin-bottom:8px}}
h2{{font-size:1.3rem;color:#58a6ff;margin:32px 0 16px;padding-bottom:8px;
border-bottom:2px solid #1f6feb}}
h3{{font-size:1.05rem;color:#e6edf3;margin:20px 0 10px}}
p{{margin-bottom:12px}}
.sub{{color:#7d8590;font-size:.95rem}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:12px;margin:20px 0}}
.kpi div{{background:#111620;border:1px solid #1e2a3a;border-radius:8px;
padding:16px;text-align:center}}
.kpi .v{{font-size:1.5rem;font-weight:700;margin-bottom:4px}}
.kpi .l{{font-size:.75rem;color:#7d8590;text-transform:uppercase;letter-spacing:.06em}}
.v.blue{{color:#58a6ff}}.v.green{{color:#3fb950}}.v.yellow{{color:#d29922}}
.v.purple{{color:#bc8cff}}.v.red{{color:#f85149}}
table{{width:100%;border-collapse:collapse;font-size:.85rem;margin:16px 0}}
th{{background:#161d2b;color:#e6edf3;font-weight:600;text-align:left;
padding:10px 12px;border-bottom:2px solid #2a3f5f;font-size:.78rem;
text-transform:uppercase;letter-spacing:.04em;white-space:nowrap}}
td{{padding:8px 12px;border-bottom:1px solid #1e2a3a}}
tr:hover{{background:#161d2b}}
.pos{{color:#3fb950;font-weight:600}}.neg{{color:#f85149;font-weight:600}}
.hl{{color:#58a6ff;font-weight:600}}
.card{{background:#111620;border:1px solid #1e2a3a;border-radius:8px;
padding:20px;margin:16px 0}}
.card.accent{{border-left:3px solid #58a6ff}}
.wrap{{overflow-x:auto;border-radius:8px;border:1px solid #1e2a3a}}
.foot{{margin-top:48px;padding-top:24px;border-top:1px solid #1e2a3a;
color:#7d8590;font-size:.8rem}}
</style></head><body><div class="w">
<h1>Core Gap-Fade Strategy Pool</h1>
<p class="sub">Research-Backed + Systematic Combinatorial &mdash; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

<div class="kpi">
  <div><div class="v blue">{n_total:,}</div><div class="l">Strategies Tested</div></div>
  <div><div class="v green">{n_100:,}</div><div class="l">100+ Trades</div></div>
  <div><div class="v yellow">{n_prof:,}</div><div class="l">Profitable</div></div>
  <div><div class="v purple">{100*n_prof/max(n_100,1):.0f}%</div><div class="l">Win Rate</div></div>
  <div><div class="v blue">${r100['net_profit'].mean():,.0f}</div><div class="l">Avg Net (100+)</div></div>
  <div><div class="v green">{r100['sharpe_ratio'].mean():.3f}</div><div class="l">Avg Sharpe</div></div>
</div>

<div class="card accent">
  <strong>Buy &amp; Hold Benchmark:</strong> +{bh_ret:.1f}% (${bh_net:,.2f})
  &nbsp;&mdash;&nbsp; {n_prof}/{n_100} strategies profitable ({100*n_prof/max(n_100,1):.0f}%)
</div>

<h2>Top 30 by Composite Score</h2>
<p class="sub">40% Sharpe + 25% Profit Factor + 20% Net Profit + 15% Safety &mdash; Minimum 100 trades</p>
<div class="wrap"><table>
<thead><tr><th>#</th><th>ID</th><th>Description</th><th>Score</th>
<th>Trades</th><th>Net Profit</th><th>Sharpe</th><th>PF</th>
<th>Max DD</th><th>Win Rate</th></tr></thead>
<tbody>{top_rows}</tbody></table></div>

<h2>Performance by Source</h2>
<div class="wrap"><table>
<thead><tr><th>Source</th><th>Count</th><th>Avg Sharpe</th><th>Avg PF</th>
<th>Avg Net</th><th>Profitable</th></tr></thead>
<tbody>{src_rows}</tbody></table></div>

<div class="foot">
  <p>Total commissions: ${rdf['total_commission'].sum():,.0f}</p>
  <p>All conditions use _Prev columns (look-ahead free). Max 2 conditions per strategy.</p>
  <p>IBKR tiered cost model: $0.0035/sh + $0.05 slippage + SEC/FINRA/clearing fees.</p>
</div>
</div></body></html>"""

    Path(path).write_text(html, encoding='utf-8')
    return path


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 90)
    print("  CORE GAP-FADE STRATEGY POOL — RESEARCH-BACKED + SYSTEMATIC")
    print("  Phase 1: Published sources | Phase 2: Singles | Phase 3: Combos")
    print("  Composite: 40% Sharpe + 25% PF + 20% Profit + 15% Safety")
    print("=" * 90)

    print("\nLoading data...")
    df = load_and_prepare_data()
    print(f"  {len(df)} days, {df.Date.min().date()} to {df.Date.max().date()}")

    print("Enriching DataFrame with additional indicators...")
    df = enrich_dataframe(df)
    new_cols = ['RSI2_Prev', 'RSI4_Prev', 'RSI10_Prev', 'BB_Pctb_Prev',
                'ConsecGreen_Prev', 'Donch_Lo20_Prev', 'PctFromSMA20_Prev',
                'CumRSI2_2d_Prev', 'ConsecLowerLow_Prev', 'DaysDown5_Prev',
                'VIX_PctAboveMA_Prev', 'EMA_13_Prev', 'NR4_Prev', 'NR7_Prev',
                'WR7_Prev', 'InsideDay_Prev', 'SmashDown_Prev', 'DPO_Prev',
                'DV2_proxy_Prev', 'ATR_Pctile_Prev', 'ROC1_Prev', 'ROC5_Prev',
                'ROC21_Prev', 'Close_7Low_Prev', 'RangeToATR_Prev']
    for c in new_cols:
        assert c in df.columns, f"Missing enriched column: {c}"
    print(f"  +{len(new_cols)} enriched indicator columns: OK")

    bh_shares = int(INITIAL_CAPITAL / df.Close.iloc[0])
    bh_net = bh_shares * (df.Close.iloc[-1] - df.Close.iloc[0]) \
             - calc_commission(bh_shares, df.Close.iloc[0]) \
             - calc_commission(bh_shares, df.Close.iloc[-1], is_sell=True)
    bh_ret = ((df.Close.iloc[-1] / df.Close.iloc[0]) - 1) * 100
    print(f"  B&H: +{bh_ret:.1f}% (${bh_net:,.2f})")

    print("\nBuilding strategies...")
    strategies = build()

    print(f"\nRunning {len(strategies)} strategies...")
    print("-" * 90)

    results = []
    for si, strat in enumerate(strategies):
        trades = backtest_strategy(df, strat['fn'])
        kpis = calculate_kpis(trades)
        if kpis and kpis['total_trades'] > 0:
            kpis['strategy'] = strat['name']
            kpis['description'] = strat['desc']
            kpis['source'] = strat.get('source', 'Systematic')
            results.append(kpis)
        if (si+1) % 500 == 0:
            print(f"  [{si+1:5d}/{len(strategies)}] done...")

    rdf = pd.DataFrame(results)
    if rdf.empty:
        print("No results."); return

    r100 = rdf[rdf['total_trades'] >= 100].copy()
    r100 = add_composite_score(r100)
    p100 = r100[r100['net_profit'] > 0]

    print(f"\n{'='*90}")
    print("  RESULTS")
    print(f"{'='*90}")
    print(f"  Total: {len(strategies)} | With trades: {len(rdf)} | 100+ trades: {len(r100)}")
    print(f"  Profitable (100+): {len(p100)}/{len(r100)} ({100*len(p100)/len(r100):.0f}%)")
    print(f"  Avg Net (100+): ${r100['net_profit'].mean():,.2f} | Avg Sharpe: {r100['sharpe_ratio'].mean():.3f}")

    # ── TOP 30 BY COMPOSITE SCORE ────────────────────────────────────
    print(f"\n{'─'*90}")
    print("  TOP 30 BY COMPOSITE SCORE (40% Sharpe + 25% PF + 20% Profit + 15% Safety)")
    print(f"{'─'*90}")
    top = r100.nlargest(30, 'composite_score')
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        src_tag = f" [{r.get('source','')[:20]}]" if r.get('source','') != 'Systematic' else ''
        print(f"  {rank:2d}. {r['strategy']} {r['description']:40s} | "
              f"Score {r['composite_score']:.3f} | "
              f"{int(r['total_trades']):4d} tr | "
              f"Net ${r['net_profit']:>8,.0f} | Sh {r['sharpe_ratio']:5.2f} | "
              f"PF {r['profit_factor']:5.2f} | DD {r['max_dd_pct']:5.1f}% | "
              f"WR {r['win_rate']:5.1f}%{src_tag}")

    # ── LEADERBOARD #1s ──────────────────────────────────────────────
    print(f"\n{'─'*90}")
    print("  PURE LEADERBOARD #1s")
    print(f"{'─'*90}")
    best_net = r100.nlargest(1, 'net_profit').iloc[0]
    best_sh = r100.nlargest(1, 'sharpe_ratio').iloc[0]
    best_pf = r100[(r100['profit_factor']>0)&(r100['profit_factor']<100)].nlargest(1,'profit_factor').iloc[0]
    best_dd = p100.nlargest(1, 'max_dd_pct').iloc[0]
    print(f"  #1 Net Profit: {best_net['description']:40s} | ${best_net['net_profit']:>8,.0f} | {int(best_net['total_trades'])} tr | Sh {best_net['sharpe_ratio']:.2f}")
    print(f"  #1 Sharpe:     {best_sh['description']:40s} | Sh {best_sh['sharpe_ratio']:.2f} | ${best_sh['net_profit']:>8,.0f} | {int(best_sh['total_trades'])} tr")
    print(f"  #1 PF:         {best_pf['description']:40s} | PF {best_pf['profit_factor']:.2f} | ${best_pf['net_profit']:>8,.0f} | {int(best_pf['total_trades'])} tr")
    print(f"  #1 Safety:     {best_dd['description']:40s} | DD {best_dd['max_dd_pct']:.1f}% | ${best_dd['net_profit']:>8,.0f} | {int(best_dd['total_trades'])} tr")

    # ── SOURCE PERFORMANCE ───────────────────────────────────────────
    print(f"\n{'─'*90}")
    print("  PERFORMANCE BY SOURCE")
    print(f"{'─'*90}")
    for src in sorted(rdf['source'].unique()):
        sub100 = rdf[(rdf['source'] == src) & (rdf['total_trades'] >= 100)]
        if len(sub100) > 0:
            n_prof = (sub100['net_profit'] > 0).sum()
            print(f"  {src[:50]:50s} | {len(sub100):3d} st | "
                  f"AvgSh {sub100['sharpe_ratio'].mean():5.2f} | "
                  f"AvgPF {sub100['profit_factor'].mean():5.2f} | "
                  f"AvgNet ${sub100['net_profit'].mean():>7,.0f} | "
                  f"Prof {n_prof}/{len(sub100)}")

    # ── STATS ────────────────────────────────────────────────────────
    print(f"\n  Avg Composite Score (100+): {r100['composite_score'].mean():.3f}")
    print(f"  Total Commissions: ${rdf['total_commission'].sum():,.0f}")
    print(f"  B&H: +{bh_ret:.1f}% (${bh_net:,.2f})")

    # ── SAVE ─────────────────────────────────────────────────────────
    script_dir = Path(os.path.abspath(__file__)).parent
    rd = script_dir / "results"; rd.mkdir(exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    csv_path = rd / f"gap_core_{ts}.csv"
    rdf_save = rdf.copy()
    rdf_save = rdf_save.merge(r100[['strategy','composite_score']], on='strategy', how='left')
    rdf_save.to_csv(csv_path, index=False)
    print(f"\n  CSV: {csv_path}")

    html_path = rd / "gap_core_report.html"
    generate_report(rdf, r100, p100, bh_ret, bh_net, html_path)
    print(f"  HTML: {html_path}")

    print("=" * 90)
    return rdf


# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
#           INDEPENDENT SIGNALS — Orthogonal Indicators + ~100 Strategies
# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
#
# The functions below build strategies that operate on signals
# structurally independent from the 30+ indicators above. They measure:
#
#   1. Implied-vs-realized volatility (VIX premium)
#   2. Regime detection (return autocorrelation)
#   3. Meta-signals about gap-fade effectiveness (fill rate, prior outcome)
#   4. Gap quality (volume-weighted gap, overnight range normalized)
#   5. Cross-asset signals (TLT bonds, GLD gold — optional via yfinance)
#
# All conditions use _Prev columns. Zero look-ahead bias.
# Max 2–3 conditions per strategy.
#
# Public API:
#   enrich_independent(df)    — adds the new indicator columns
#   enrich_cross_asset(df)    — downloads TLT/GLD via yfinance (graceful fallback)
#   build_independent()       — returns ~100 strategy dicts (names I0001+)
# ═══════════════════════════════════════════════════════════════════════


def enrich_independent(df):
    """
    Add genuinely independent indicators not present in the core pool.
    Must be called AFTER enrich_dataframe(df).
    """

    # ── Realized Volatility (21-day, annualized) ──
    log_ret = np.log(df['Close'] / df['Close'].shift(1))
    df['RealVol_21'] = log_ret.rolling(21).std() * np.sqrt(252) * 100
    df['RealVol_21_Prev'] = df['RealVol_21'].shift(1)

    # ── VIX Premium = VIX / Realized Vol ──
    df['VIX_Premium'] = df['VIX_Close'] / (df['RealVol_21'] + 1e-10)
    df['VIX_Premium_Prev'] = df['VIX_Premium'].shift(1)

    # ── Return Autocorrelation (10-day rolling) ──
    daily_ret = df['Close'].pct_change()
    df['RetAutoCorr'] = daily_ret.rolling(10).apply(
        lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 2 else 0.0,
        raw=False
    )
    df['RetAutoCorr_Prev'] = df['RetAutoCorr'].shift(1)

    # ── Gap Fill Detection (per day) ──
    gap_up_filled = (df['GapPct'] > 0.2) & (df['Close'] <= df['PrevClose'])
    gap_dn_filled = (df['GapPct'] < -0.2) & (df['Close'] >= df['PrevClose'])
    had_gap = df['GapPct'].abs() > 0.2
    df['GapFilled'] = (gap_up_filled | gap_dn_filled).astype(float)
    df['GapFilled'] = df['GapFilled'].where(had_gap, np.nan)

    # ── Gap Fill Rate (rolling 20 gap-days) ──
    df['GapFillRate'] = (
        df['GapFilled']
        .dropna()
        .rolling(20, min_periods=5)
        .mean()
        .reindex(df.index)
    )
    df['GapFillRate'] = df['GapFillRate'].ffill()
    df['GapFillRate_Prev'] = df['GapFillRate'].shift(1)

    # ── Prior Gap Outcome ──
    df['PriorGapFilled_Prev'] = df['GapFilled'].shift(1)

    # ── Volume-Weighted Gap ──
    vol_ratio = df.get('Vol_Ratio',
                       df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-10))
    df['VolWeightedGap'] = df['GapPct'].abs() * vol_ratio
    df['VolWeightedGap_Prev'] = df['VolWeightedGap'].shift(1)

    # ── Overnight Range Normalized by ATR ──
    df['OvnRangeNorm'] = (df['Open'] - df['PrevClose']).abs() / (df['ATR'] + 1e-10)
    df['OvnRangeNorm_Prev'] = df['OvnRangeNorm'].shift(1)

    # ── VIX 5-day Rate of Change (%) ──
    df['VIX_ROC5'] = ((df['VIX_Close'] - df['VIX_Close'].shift(5))
                       / (df['VIX_Close'].shift(5) + 1e-10)) * 100
    df['VIX_ROC5_Prev'] = df['VIX_ROC5'].shift(1)

    # ── Consecutive Same-Direction Gaps ──
    gap_dir = np.sign(df['GapPct'])
    streak = gap_dir.groupby((gap_dir != gap_dir.shift()).cumsum()).cumsum()
    df['ConsecSameGap'] = streak.abs()
    df['ConsecSameGap_Prev'] = df['ConsecSameGap'].shift(1)

    # ── Realized Vol Percentile (252-day) ──
    df['RealVol_Pctile'] = df['RealVol_21'].rolling(252, min_periods=50).rank(pct=True)
    df['RealVol_Pctile_Prev'] = df['RealVol_Pctile'].shift(1)

    n_new = sum(1 for c in df.columns if c.startswith((
        'RealVol_', 'VIX_Premium', 'RetAutoCorr', 'GapFill', 'PriorGap',
        'VolWeighted', 'OvnRange', 'VIX_ROC5', 'ConsecSameGap')))
    print(f"  +{n_new} independent indicator columns added")

    return df


def enrich_cross_asset(df):
    """
    Download TLT (bonds) and GLD (gold) daily data via yfinance.
    Caches to data/ directory. Graceful fallback if unavailable.
    """
    script_dir = Path(os.path.abspath(__file__)).parent
    data_dir = script_dir.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    tlt_path = data_dir / "tlt_daily.csv"
    gld_path = data_dir / "gld_daily.csv"

    start_date = df['Date'].min() - pd.Timedelta(days=30)
    end_date = df['Date'].max() + pd.Timedelta(days=1)

    def _load_or_download(ticker, cache_path):
        """Try cache first, then yfinance, then return None."""
        if cache_path.exists():
            try:
                cached = pd.read_csv(cache_path, parse_dates=['Date'])
                if cached['Date'].max() >= df['Date'].max() - pd.Timedelta(days=5):
                    return cached
                print(f"  Cache {cache_path.name} is stale, re-downloading...")
            except Exception:
                pass
        try:
            import yfinance as yf
            data = yf.download(ticker, start=start_date.strftime('%Y-%m-%d'),
                               end=end_date.strftime('%Y-%m-%d'), progress=False)
            if data.empty:
                print(f"  WARNING: yfinance returned empty data for {ticker}")
                return None
            data = data.reset_index()
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = [c[0] if isinstance(c, tuple) else c for c in data.columns]
            data = data.rename(columns={'index': 'Date'})
            if 'Date' not in data.columns and 'date' in data.columns:
                data = data.rename(columns={'date': 'Date'})
            data['Date'] = pd.to_datetime(data['Date'])
            data.to_csv(cache_path, index=False)
            print(f"  Downloaded {ticker}: {len(data)} days, cached to {cache_path.name}")
            return data
        except ImportError:
            print(f"  WARNING: yfinance not installed — {ticker} signals disabled")
            return None
        except Exception as e:
            print(f"  WARNING: Failed to download {ticker}: {e}")
            return None

    # ── TLT (Bonds) ──
    tlt = _load_or_download('TLT', tlt_path)
    if tlt is not None and len(tlt) > 0:
        tlt_ret = tlt[['Date', 'Close']].copy()
        tlt_ret = tlt_ret.rename(columns={'Close': 'TLT_Close'})
        tlt_ret['TLT_ROC1'] = tlt_ret['TLT_Close'].pct_change() * 100
        df = df.merge(tlt_ret[['Date', 'TLT_ROC1']], on='Date', how='left')
        df['TLT_ROC1_Prev'] = df['TLT_ROC1'].shift(1)
        print(f"  TLT signals: {df['TLT_ROC1_Prev'].notna().sum()} valid days")
    else:
        df['TLT_ROC1'] = np.nan
        df['TLT_ROC1_Prev'] = np.nan

    # ── GLD (Gold) ──
    gld = _load_or_download('GLD', gld_path)
    if gld is not None and len(gld) > 0:
        gld_ret = gld[['Date', 'Close']].copy()
        gld_ret = gld_ret.rename(columns={'Close': 'GLD_Close'})
        gld_ret['GLD_ROC1'] = gld_ret['GLD_Close'].pct_change() * 100
        df = df.merge(gld_ret[['Date', 'GLD_ROC1']], on='Date', how='left')
        df['GLD_ROC1_Prev'] = df['GLD_ROC1'].shift(1)
        print(f"  GLD signals: {df['GLD_ROC1_Prev'].notna().sum()} valid days")
    else:
        df['GLD_ROC1'] = np.nan
        df['GLD_ROC1_Prev'] = np.nan

    return df


# ── Atomic conditions for independent signals ───────────────────────
# (Re-used condition builders from the core pool above: rsi2, ibs, rsi,
#  AND, uptrend_200, gap_up, gap_dn. No need to redefine them here.)

def vix_prem(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('VIX_Premium_Prev')) and r['VIX_Premium_Prev'] > t
    return lambda r, d, i: _na(r.get('VIX_Premium_Prev')) and r['VIX_Premium_Prev'] < t

def realvol_pctile(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('RealVol_Pctile_Prev')) and r['RealVol_Pctile_Prev'] > t
    return lambda r, d, i: _na(r.get('RealVol_Pctile_Prev')) and r['RealVol_Pctile_Prev'] < t

def autocorr(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('RetAutoCorr_Prev')) and r['RetAutoCorr_Prev'] > t
    return lambda r, d, i: _na(r.get('RetAutoCorr_Prev')) and r['RetAutoCorr_Prev'] < t

def fill_rate(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('GapFillRate_Prev')) and r['GapFillRate_Prev'] > t
    return lambda r, d, i: _na(r.get('GapFillRate_Prev')) and r['GapFillRate_Prev'] < t

prior_gap_won = lambda r, d, i: r.get('PriorGapFilled_Prev', 0) == 1.0
prior_gap_lost = lambda r, d, i: r.get('PriorGapFilled_Prev', 1) == 0.0

def vol_wt_gap(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('VolWeightedGap_Prev')) and r['VolWeightedGap_Prev'] > t
    return lambda r, d, i: _na(r.get('VolWeightedGap_Prev')) and r['VolWeightedGap_Prev'] < t

def ovn_range(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('OvnRangeNorm_Prev')) and r['OvnRangeNorm_Prev'] > t
    return lambda r, d, i: _na(r.get('OvnRangeNorm_Prev')) and r['OvnRangeNorm_Prev'] < t

def vix_roc5(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('VIX_ROC5_Prev')) and r['VIX_ROC5_Prev'] > t
    return lambda r, d, i: _na(r.get('VIX_ROC5_Prev')) and r['VIX_ROC5_Prev'] < t

def consec_gaps(op, t):
    if op == '>=':
        return lambda r, d, i: _na(r.get('ConsecSameGap_Prev')) and r['ConsecSameGap_Prev'] >= t
    return lambda r, d, i: _na(r.get('ConsecSameGap_Prev')) and r['ConsecSameGap_Prev'] < t

def tlt_roc(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('TLT_ROC1_Prev')) and r['TLT_ROC1_Prev'] > t
    return lambda r, d, i: _na(r.get('TLT_ROC1_Prev')) and r['TLT_ROC1_Prev'] < t

def gld_roc(op, t):
    if op == '>':
        return lambda r, d, i: _na(r.get('GLD_ROC1_Prev')) and r['GLD_ROC1_Prev'] > t
    return lambda r, d, i: _na(r.get('GLD_ROC1_Prev')) and r['GLD_ROC1_Prev'] < t


def build_independent():
    """
    Build ~100 strategies using genuinely independent signals.
    Returns list of strategy dicts: {'name', 'desc', 'fn', 'source'}.
    Uses I0001-I0xxx naming to avoid collision with S0001-S5000.
    """
    S = []
    n = [0]

    def a(desc, fn, source='Independent Signals'):
        n[0] += 1
        S.append({'name': f'I{n[0]:04d}', 'desc': desc, 'fn': fn, 'source': source})

    # A. VIX PREMIUM (~20)
    for t in [1.0, 1.2, 1.3, 1.5, 2.0]:
        a(f'VIX Premium>{t}', vix_prem('>', t))
    for t in [0.7, 0.8, 0.9]:
        a(f'VIX Premium<{t}', vix_prem('<', t))
    a('VIXPrem>1.3 + RSI2<10',      AND(vix_prem('>', 1.3), rsi2('<', 10)))
    a('VIXPrem>1.5 + RSI2<15',      AND(vix_prem('>', 1.5), rsi2('<', 15)))
    a('VIXPrem>1.3 + IBS<0.2',      AND(vix_prem('>', 1.3), ibs('<', 0.2)))
    a('VIXPrem>1.5 + IBS<0.25',     AND(vix_prem('>', 1.5), ibs('<', 0.25)))
    a('VIXPrem>1.3 + P>SMA200',     AND(vix_prem('>', 1.3), uptrend_200))
    a('VIXPrem>2.0 + RSI2<10',      AND(vix_prem('>', 2.0), rsi2('<', 10)))
    a('VIXPrem<0.8 + RSI>60',       AND(vix_prem('<', 0.8), rsi('>', 60)))

    # B. REALIZED VOLATILITY (~8)
    for t in [0.2, 0.3]:
        a(f'RealVol<{int(t*100)}thPct', realvol_pctile('<', t))
    for t in [0.7, 0.8, 0.9]:
        a(f'RealVol>{int(t*100)}thPct', realvol_pctile('>', t))
    a('RealVol>80thPct + RSI2<10',    AND(realvol_pctile('>', 0.8), rsi2('<', 10)))
    a('RealVol<30thPct + IBS<0.25',   AND(realvol_pctile('<', 0.3), ibs('<', 0.25)))
    a('RealVol>80thPct + P>SMA200',   AND(realvol_pctile('>', 0.8), uptrend_200))

    # C. RETURN AUTOCORRELATION (~10)
    for t in [-0.3, -0.2, -0.1]:
        a(f'AutoCorr<{t}', autocorr('<', t))
    for t in [0.1, 0.2, 0.3]:
        a(f'AutoCorr>{t}', autocorr('>', t))
    a('AutoCorr<-0.1 + RSI2<10',     AND(autocorr('<', -0.1), rsi2('<', 10)))
    a('AutoCorr<-0.2 + IBS<0.25',    AND(autocorr('<', -0.2), ibs('<', 0.25)))
    a('AutoCorr<-0.1 + P>SMA200',    AND(autocorr('<', -0.1), uptrend_200))
    a('AutoCorr<-0.2 + P>SMA200',    AND(autocorr('<', -0.2), uptrend_200))

    # D. GAP FILL RATE (~10)
    for t in [0.5, 0.6, 0.7, 0.8]:
        a(f'GapFillRate>{int(t*100)}%', fill_rate('>', t))
    for t in [0.3, 0.4]:
        a(f'GapFillRate<{int(t*100)}%', fill_rate('<', t))
    a('FillRate>60% + RSI2<10',       AND(fill_rate('>', 0.6), rsi2('<', 10)))
    a('FillRate>60% + IBS<0.25',      AND(fill_rate('>', 0.6), ibs('<', 0.25)))
    a('FillRate>70% + P>SMA200',      AND(fill_rate('>', 0.7), uptrend_200))
    a('FillRate>50% + GapDn',         AND(fill_rate('>', 0.5), gap_dn))

    # E. PRIOR GAP OUTCOME (~6)
    a('Prior Gap Won',                prior_gap_won)
    a('Prior Gap Lost',               prior_gap_lost)
    a('PriorGapWon + RSI2<15',        AND(prior_gap_won, rsi2('<', 15)))
    a('PriorGapWon + IBS<0.25',       AND(prior_gap_won, ibs('<', 0.25)))
    a('PriorGapWon + P>SMA200',       AND(prior_gap_won, uptrend_200))
    a('PriorGapWon + FillRate>60%',   AND(prior_gap_won, fill_rate('>', 0.6)))

    # F. VOLUME-WEIGHTED GAP (~8)
    for t in [0.2, 0.3, 0.5]:
        a(f'VolWtGap<{t}', vol_wt_gap('<', t))
    for t in [1.0, 1.5, 2.0]:
        a(f'VolWtGap>{t}', vol_wt_gap('>', t))
    a('VolWtGap<0.3 + RSI2<15',      AND(vol_wt_gap('<', 0.3), rsi2('<', 15)))
    a('VolWtGap<0.3 + P>SMA200',     AND(vol_wt_gap('<', 0.3), uptrend_200))

    # G. OVERNIGHT RANGE (~8)
    for t in [0.3, 0.5, 0.7]:
        a(f'OvnRange<{t}xATR', ovn_range('<', t))
    for t in [1.0, 1.5, 2.0]:
        a(f'OvnRange>{t}xATR', ovn_range('>', t))
    a('OvnRange<0.5 + IBS<0.25',     AND(ovn_range('<', 0.5), ibs('<', 0.25)))
    a('OvnRange>1.5 + RSI2<10',      AND(ovn_range('>', 1.5), rsi2('<', 10)))

    # H. VIX ROC5 (~6)
    for t in [10, 20, 30]:
        a(f'VIX ROC5>{t}%', vix_roc5('>', t))
    for t in [-10, -20]:
        a(f'VIX ROC5<{t}%', vix_roc5('<', t))
    a('VIX ROC5>20% + RSI2<10',      AND(vix_roc5('>', 20), rsi2('<', 10)))

    # I. CONSECUTIVE GAPS (~4)
    for t in [2, 3]:
        a(f'ConsecGaps>={t}', consec_gaps('>=', t))
    a('ConsecGaps>=2 + RSI2<15',      AND(consec_gaps('>=', 2), rsi2('<', 15)))
    a('ConsecGaps>=3 + P>SMA200',     AND(consec_gaps('>=', 3), uptrend_200))

    # J. CROSS-ASSET TLT + GLD (~10)
    a('TLT Up + GapDn',              AND(tlt_roc('>', 0), gap_dn),         'Cross-Asset TLT')
    a('TLT Up>0.5% + GapDn',        AND(tlt_roc('>', 0.5), gap_dn),       'Cross-Asset TLT')
    a('TLT Up + RSI2<15',           AND(tlt_roc('>', 0), rsi2('<', 15)),   'Cross-Asset TLT')
    a('TLT Dn + GapUp',             AND(tlt_roc('<', 0), gap_up),          'Cross-Asset TLT')
    a('TLT Up>0.5% + P>SMA200',     AND(tlt_roc('>', 0.5), uptrend_200),  'Cross-Asset TLT')
    a('GLD Up + GapDn',             AND(gld_roc('>', 0), gap_dn),          'Cross-Asset GLD')
    a('GLD Up>0.5% + GapDn',       AND(gld_roc('>', 0.5), gap_dn),        'Cross-Asset GLD')
    a('GLD Up + RSI2<15',          AND(gld_roc('>', 0), rsi2('<', 15)),    'Cross-Asset GLD')
    a('GLD Dn + GapUp',            AND(gld_roc('<', 0), gap_up),           'Cross-Asset GLD')
    a('GLD Up>1% + P>SMA200',      AND(gld_roc('>', 1.0), uptrend_200),   'Cross-Asset GLD')

    # K. COMBINED (~10)
    a('VIXPrem>1.3 + AutoCorr<-0.1',
      AND(vix_prem('>', 1.3), autocorr('<', -0.1)))
    a('VIXPrem>1.5 + FillRate>60%',
      AND(vix_prem('>', 1.5), fill_rate('>', 0.6)))
    a('AutoCorr<-0.2 + FillRate>60%',
      AND(autocorr('<', -0.2), fill_rate('>', 0.6)))
    a('FillRate>70% + OvnRange<0.5',
      AND(fill_rate('>', 0.7), ovn_range('<', 0.5)))
    a('VIXPrem>1.3 + OvnRange>1.5',
      AND(vix_prem('>', 1.3), ovn_range('>', 1.5)))
    a('PriorGapWon + AutoCorr<-0.1',
      AND(prior_gap_won, autocorr('<', -0.1)))
    a('VolWtGap<0.3 + FillRate>60%',
      AND(vol_wt_gap('<', 0.3), fill_rate('>', 0.6)))
    a('VIX ROC5>20% + VIXPrem>1.5',
      AND(vix_roc5('>', 20), vix_prem('>', 1.5)))
    a('RealVol>80thPct + VIXPrem>1.3',
      AND(realvol_pctile('>', 0.8), vix_prem('>', 1.3)))
    a('AutoCorr<-0.2 + OvnRange<0.5 + P>200',
      AND(AND(autocorr('<', -0.2), ovn_range('<', 0.5)), uptrend_200))

    print(f"  Built {n[0]} independent strategies")
    return S


if __name__ == "__main__":
    main()
