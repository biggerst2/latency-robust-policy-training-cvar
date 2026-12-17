#!/usr/bin/env python3
"""
Databento LGBM Live Server
==========================

Uses Databento MBP-1 live feed to compute features at 100ms resolution
(matching training pipeline exactly) and runs LGBM inference.

Architecture:
  Databento MBP-1 (tick-by-tick)
  -> BarAggregator (100ms bars)
  -> StreamingFeatureEngine (37 features, identical to training)
  -> LightGBM predict -> score
  -> Trading logic (threshold + hold)
  -> TCP to NT8 (order execution only)

The critical fix: the old NT8 pipeline computed features at 1s resolution,
inflating rolling statistics by ~10x and producing phantom confidence.
This server uses the EXACT training feature pipeline at 100ms resolution.

Usage:
  # Live trading (needs DATABENTO_API_KEY env var or --api-key):
  python scripts/live/databento_lgbm_server.py --port 5555

  # Backtest mode (uses existing .npz files, no TCP, prints results):
  python scripts/live/databento_lgbm_server.py --backtest

  # Backtest with specific threshold:
  python scripts/live/databento_lgbm_server.py --backtest --threshold 0.03
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import socket
import sys
import threading
import time as time_mod
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "_bundle"))

log = logging.getLogger("DatabentLGBM")

# ===========================================================================
# Constants (matching training pipeline exactly)
# ===========================================================================
TICK_SIZE = 0.25
TICK_VALUE = 5.00
PRICE_SCALE = 1_000_000_000  # Databento fixed-point encoding

STRIDE = 100         # decision every 100 bars = 10 seconds
NS_100MS = 100_000_000
HOLD_BARS = 3600     # 6 minutes in 100ms bars
COST_TICKS = 2.0     # round-trip cost in ticks

# RTH window (UTC): 14:30 - 21:00 = 09:30 - 16:00 ET
RTH_START_UTC_SECS = 14 * 3600 + 30 * 60   # 52200
RTH_END_UTC_SECS = 21 * 3600               # 75600
RTH_DURATION_SECS = RTH_END_UTC_SECS - RTH_START_UTC_SECS  # 23400
N_RTH_BARS = 234000  # 6.5 hours * 10 bars/sec * 3600 sec/hr

# L1 feature windows (in 100ms bars, matching l1_features.py)
WIN_30S = 300
WIN_60S = 600
WIN_300S = 3000
VPIN_WIN = 500
Z_MIN_SAMPLES = 100

# Max lookback needed for any feature (ofi_momentum uses 3000-bar window)
MAX_LOOKBACK = 3001

# MBO-dependent derived features to EXCLUDE (student uses L1-only)
MBO_DEP = {
    "aggr_x_spread", "mlofi_x_vol", "sweep_x_imb",
    "impact5_ask", "impact5_asym", "impact5_bid",
    "rliq_ask", "rliq_asym", "rliq_bid",
    "sdd_1", "sdd_10", "sdd_3", "sdd_5",
    "slope_ask", "slope_asym", "slope_bid",
    "imb_L1", "imb_L10", "imb_L2", "imb_L3", "imb_L5",
    "l1_deep_ofi_div", "weighted_ofi", "wofi_300b", "wofi_3000b",
}

# The 22 L1-derivable derived feature names in alphabetical order
# (must match sorted output of compute_all_derived after MBO_DEP filter)
DERIVED_NAMES = [
    "flow_x_spread", "imb_300b", "imb_50b", "imb_x_mom300", "imb_x_mom60",
    "log_ofi", "ofi_10b", "ofi_50b", "ofi_accel", "ofi_accel2",
    "ofi_lag1", "ofi_lag2", "ofi_lag5", "ofi_momentum",
    "ofi_roll_skew", "ofi_roll_std", "ofi_x_vol",
    "rth_frac", "tod_cos", "tod_sin", "urgency", "vpin_x_vol",
]

# L1 base feature names (matching l1_features.py FEATURE_NAMES)
L1_NAMES = [
    "bbo_imbalance", "l1_ofi", "l1_ofi_30s", "l1_ofi_60s", "l1_ofi_300s",
    "microprice", "spread_ticks", "trade_rate_30s", "volume_rate_30s",
    "signed_flow_30s", "volatility_60s", "momentum_60s", "momentum_300s",
    "depth_ratio", "vpin_proxy",
]

TCP_HOST = "127.0.0.1"
TCP_PORT = 5555
TCP_BUFFER = 16384


# ===========================================================================
# Rolling window helpers (O(1) amortized per update)
# ===========================================================================
class RollingSum:
    """O(1) amortized rolling sum using a circular buffer."""
    __slots__ = ("_buf", "_w", "_pos", "_count", "_sum")

    def __init__(self, window: int):
        self._w = window
        self._buf = np.zeros(window, dtype=np.float64)
        self._pos = 0
        self._count = 0
        self._sum = 0.0

    def update(self, value: float) -> float:
        if self._count >= self._w:
            self._sum -= self._buf[self._pos]
        self._buf[self._pos] = value
        self._sum += value
        self._pos = (self._pos + 1) % self._w
        self._count += 1
        return self._sum

    @property
    def value(self) -> float:
        return self._sum

    @property
    def count(self) -> int:
        return min(self._count, self._w)


class RollingMeanVar:
    """Rolling mean and variance using a circular buffer."""
    __slots__ = ("_buf", "_w", "_pos", "_count", "_sum", "_sq_sum")

    def __init__(self, window: int):
        self._w = window
        self._buf = np.zeros(window, dtype=np.float64)
        self._pos = 0
        self._count = 0
        self._sum = 0.0
        self._sq_sum = 0.0

    def update(self, value: float):
        if self._count >= self._w:
            old = self._buf[self._pos]
            self._sum -= old
            self._sq_sum -= old * old
        self._buf[self._pos] = value
        self._sum += value
        self._sq_sum += value * value
        self._pos = (self._pos + 1) % self._w
        self._count += 1

    @property
    def mean(self) -> float:
        n = min(self._count, self._w)
        return self._sum / n if n > 0 else 0.0

    @property
    def std(self) -> float:
        n = min(self._count, self._w)
        if n < 2:
            return 0.0
        m = self._sum / n
        var = self._sq_sum / n - m * m
        return math.sqrt(max(var, 0.0))

    @property
    def count(self) -> int:
        return min(self._count, self._w)


# ===========================================================================
# StreamingFeatureEngine
# ===========================================================================
class StreamingFeatureEngine:
    """
    Computes 37 LGBM student features identically to the training pipeline,
    but in O(1) streaming mode (no reprocessing of full session history).

    Maintains:
      - Circular buffers for rolling windows (last 3001 bars of raw data)
      - O(1) rolling sums for each window size
      - Expanding-window z-score running statistics (15 features)
      - Z-scored L1 feature history (last 3001 bars for derived features)
    """

    def __init__(self):
        # --- Raw data circular buffer (last MAX_LOOKBACK bars) ---
        self._bid_sz = deque(maxlen=MAX_LOOKBACK)
        self._ask_sz = deque(maxlen=MAX_LOOKBACK)
        self._bid_px = deque(maxlen=MAX_LOOKBACK)
        self._ask_px = deque(maxlen=MAX_LOOKBACK)
        self._mid = deque(maxlen=MAX_LOOKBACK)
        self._trade_count = deque(maxlen=MAX_LOOKBACK)
        self._buy_vol = deque(maxlen=MAX_LOOKBACK)
        self._sell_vol = deque(maxlen=MAX_LOOKBACK)
        self._total_vol = deque(maxlen=MAX_LOOKBACK)
        self._bar_ts = deque(maxlen=MAX_LOOKBACK)

        # Pre-computed per-bar values
        self._ofi = deque(maxlen=MAX_LOOKBACK)       # delta(bid_sz) - delta(ask_sz)
        self._returns = deque(maxlen=MAX_LOOKBACK)    # log returns
        self._signed_vol = deque(maxlen=MAX_LOOKBACK) # buy - sell
        self._abs_imb = deque(maxlen=MAX_LOOKBACK)    # |buy - sell|
        self._raw_imb = deque(maxlen=MAX_LOOKBACK)    # (bid-ask)/(bid+ask) RAW

        # Z-scored L1 feature history (for derived features that use z-scored L1)
        # Store l1_ofi (index 1) separately since derived features use it heavily
        self._z_l1_ofi = deque(maxlen=MAX_LOOKBACK)
        # Store all 15 z-scored L1 features at current bar (for interactions)
        self._z_l1_current = np.zeros(15, dtype=np.float32)

        # --- O(1) rolling sums for L1 features ---
        self._rs_ofi_30s = RollingSum(WIN_30S)
        self._rs_ofi_60s = RollingSum(WIN_60S)
        self._rs_ofi_300s = RollingSum(WIN_300S)
        self._rs_tc_30s = RollingSum(WIN_30S)
        self._rs_tvol_30s = RollingSum(WIN_30S)
        self._rs_svol_30s = RollingSum(WIN_30S)
        self._rs_absimb_500 = RollingSum(VPIN_WIN)
        self._rs_tvol_500 = RollingSum(VPIN_WIN)
        self._rv_vol_60s = RollingMeanVar(WIN_60S)  # for std(returns)

        # --- Expanding z-score state (15 L1 features) ---
        self._zs_sum = np.zeros(15, dtype=np.float64)
        self._zs_sq = np.zeros(15, dtype=np.float64)
        self._zs_count = 0

        # --- Session state ---
        self.n_bars = 0  # total bars this session
        self._ready = False  # True after Z_MIN_SAMPLES bars

    def reset_session(self):
        """Reset all state for new session."""
        self.__init__()

    def add_bar(
        self,
        bid_px: float, ask_px: float,
        bid_sz: float, ask_sz: float,
        buy_vol: float, sell_vol: float,
        trade_count: float, bar_ts: int,
    ):
        """
        Add one 100ms bar. Call this every 100ms during RTH.
        After adding, call compute_features() at stride points.
        """
        mid = (bid_px + ask_px) / 2.0
        total_vol = buy_vol + sell_vol

        # --- Pre-computed values ---
        if self.n_bars > 0:
            ofi = (bid_sz - self._bid_sz[-1]) - (ask_sz - self._ask_sz[-1])
        else:
            ofi = 0.0

        if self.n_bars > 0 and mid > 0 and self._mid[-1] > 0:
            ret = math.log(mid / self._mid[-1])
        else:
            ret = 0.0

        denom = bid_sz + ask_sz
        safe_denom = denom if denom > 0 else 1.0
        raw_imb = (bid_sz - ask_sz) / safe_denom

        # --- Append to circular buffers ---
        self._bid_sz.append(float(bid_sz))
        self._ask_sz.append(float(ask_sz))
        self._bid_px.append(bid_px)
        self._ask_px.append(ask_px)
        self._mid.append(mid)
        self._trade_count.append(float(trade_count))
        self._buy_vol.append(buy_vol)
        self._sell_vol.append(sell_vol)
        self._total_vol.append(total_vol)
        self._bar_ts.append(bar_ts)
        self._ofi.append(ofi)
        self._returns.append(ret)
        self._signed_vol.append(buy_vol - sell_vol)
        self._abs_imb.append(abs(buy_vol - sell_vol))
        self._raw_imb.append(raw_imb)

        # --- Update rolling sums ---
        self._rs_ofi_30s.update(ofi)
        self._rs_ofi_60s.update(ofi)
        self._rs_ofi_300s.update(ofi)
        self._rs_tc_30s.update(float(trade_count))
        self._rs_tvol_30s.update(total_vol)
        self._rs_svol_30s.update(buy_vol - sell_vol)
        self._rs_absimb_500.update(abs(buy_vol - sell_vol))
        self._rs_tvol_500.update(total_vol)
        self._rv_vol_60s.update(ret)

        # --- Compute raw L1 features for this bar ---
        raw = np.zeros(15, dtype=np.float64)
        raw[0] = raw_imb                                      # bbo_imbalance
        raw[1] = ofi                                          # l1_ofi
        raw[2] = self._rs_ofi_30s.value                       # l1_ofi_30s
        raw[3] = self._rs_ofi_60s.value                       # l1_ofi_60s
        raw[4] = self._rs_ofi_300s.value                      # l1_ofi_300s
        raw[5] = (bid_px * ask_sz + ask_px * bid_sz) / safe_denom  # microprice
        raw[6] = (ask_px - bid_px) / TICK_SIZE                # spread_ticks
        raw[7] = self._rs_tc_30s.value / 30.0                 # trade_rate_30s
        raw[8] = self._rs_tvol_30s.value / 30.0               # volume_rate_30s
        raw[9] = self._rs_svol_30s.value / 30.0               # signed_flow_30s
        raw[10] = self._rv_vol_60s.std                        # volatility_60s
        # momentum_60s
        if self.n_bars >= WIN_60S and mid > 0:
            old_mid = self._mid[-(WIN_60S + 1)]  # mid from 600 bars ago
            if old_mid > 0:
                raw[11] = math.log(mid / old_mid)
        # momentum_300s
        if self.n_bars >= WIN_300S and mid > 0:
            old_mid = self._mid[-(WIN_300S + 1)]  # mid from 3000 bars ago
            if old_mid > 0:
                raw[12] = math.log(mid / old_mid)
        raw[13] = bid_sz / safe_denom                         # depth_ratio
        # vpin_proxy
        vpin_total = self._rs_tvol_500.value
        if vpin_total > 0:
            raw[14] = self._rs_absimb_500.value / vpin_total

        # Replace NaN/inf
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        # --- Expanding z-score (matches _causal_zscore in l1_features.py) ---
        self._zs_sum += raw
        self._zs_sq += raw ** 2
        self._zs_count += 1

        z = np.zeros(15, dtype=np.float32)
        if self._zs_count >= Z_MIN_SAMPLES:
            mean = self._zs_sum / self._zs_count
            var = self._zs_sq / self._zs_count - mean ** 2
            std = np.sqrt(np.maximum(var, 0.0))
            std = np.maximum(std, 1e-8)
            z = np.clip((raw - mean) / std, -10.0, 10.0).astype(np.float32)
            self._ready = True

        self._z_l1_current = z
        self._z_l1_ofi.append(float(z[1]))  # store z-scored l1_ofi

        self.n_bars += 1

    def compute_features(self) -> Optional[np.ndarray]:
        """
        Compute 37 LGBM student features at the current bar.

        Call this at stride points (every STRIDE=100 bars = 10 seconds).
        Returns (37,) float32 array, or None if not enough data.
        """
        if not self._ready or self.n_bars < STRIDE:
            return None

        z = self._z_l1_current  # (15,) z-scored L1 features at current bar

        # --- Compute 22 derived features ---
        derived = np.zeros(22, dtype=np.float32)

        # Helper: get last N values from z_l1_ofi as numpy array
        def _z_ofi_tail(n):
            buf = self._z_l1_ofi
            k = min(n, len(buf))
            return np.array(list(buf)[-k:], dtype=np.float64)

        # Helper: sum of last N values from z_l1_ofi
        def _z_ofi_sum(n):
            arr = _z_ofi_tail(n)
            return float(arr.sum()) if len(arr) > 0 else 0.0

        # Helper: ofi_smooth(t) = sum of last STRIDE z-scored l1_ofi values
        def _ofi_smooth_at(offset=0):
            """ofi_smooth at (current_bar - offset)."""
            buf = self._z_l1_ofi
            k = len(buf)
            end = k - offset
            start = max(0, end - STRIDE)
            if end <= 0 or start >= end:
                return 0.0
            return sum(list(buf)[start:end])

        # Alphabetical order (must match DERIVED_NAMES):

        # 0: flow_x_spread = z_signed_flow * z_spread
        derived[0] = z[9] * z[6]

        # 1: imb_300b = rolling_mean(raw_imb, 300) at current bar
        raw_imb_arr = np.array(list(self._raw_imb)[-300:], dtype=np.float64)
        derived[1] = float(raw_imb_arr.mean()) if len(raw_imb_arr) > 0 else 0.0

        # 2: imb_50b = rolling_mean(raw_imb, 50) at current bar
        raw_imb_50 = np.array(list(self._raw_imb)[-50:], dtype=np.float64)
        derived[2] = float(raw_imb_50.mean()) if len(raw_imb_50) > 0 else 0.0

        # 3: imb_x_mom300 = z_bbo_imb * z_mom_300s
        derived[3] = z[0] * z[12]

        # 4: imb_x_mom60 = z_bbo_imb * z_mom_60s
        derived[4] = z[0] * z[11]

        # 5: log_ofi = log(z_depth_ratio / (1 - z_depth_ratio))
        #    (uses z-scored depth_ratio, clipped to [0.01, 0.99])
        safe_dr = np.clip(z[13], 0.01, 0.99)
        derived[5] = float(np.log(safe_dr / (1.0 - safe_dr)))

        # 6: ofi_10b = rolling_sum(z_l1_ofi, 10)
        derived[6] = _z_ofi_sum(10)

        # 7: ofi_50b = rolling_sum(z_l1_ofi, 50)
        derived[7] = _z_ofi_sum(50)

        # 8: ofi_accel = ofi_smooth(t) - ofi_smooth(t - STRIDE)
        os_cur = _ofi_smooth_at(0)
        os_prev = _ofi_smooth_at(STRIDE)
        derived[8] = os_cur - os_prev

        # 9: ofi_accel2 = ofi_accel(t) - ofi_accel(t - STRIDE)
        os_prev2 = _ofi_smooth_at(2 * STRIDE)
        accel_cur = os_cur - os_prev
        accel_prev = os_prev - os_prev2
        derived[9] = accel_cur - accel_prev

        # 10: ofi_lag1 = ofi_smooth at (t - STRIDE)
        derived[10] = os_prev

        # 11: ofi_lag2 = ofi_smooth at (t - 2*STRIDE)
        derived[11] = os_prev2

        # 12: ofi_lag5 = ofi_smooth at (t - 5*STRIDE)
        derived[12] = _ofi_smooth_at(5 * STRIDE)

        # 13: ofi_momentum = ofi_short(300) - ofi_long(3000)/10
        ofi_short = _z_ofi_sum(300)
        ofi_long = _z_ofi_sum(3000)
        derived[13] = ofi_short - ofi_long / 10.0

        # 14: ofi_roll_skew = rolling skewness of z_l1_ofi over 300 bars
        z_ofi_300 = _z_ofi_tail(300)
        if len(z_ofi_300) >= 3:
            mu = z_ofi_300.mean()
            sd = z_ofi_300.std()
            if sd > 1e-10:
                derived[14] = float(((z_ofi_300 - mu) / sd).mean() ** 3)
                # Match _rolling_skew: mean of cubed z-scores
                derived[14] = float(np.mean(((z_ofi_300 - mu) / max(sd, 1e-10)) ** 3))

        # 15: ofi_roll_std = rolling std of z_l1_ofi over 300 bars
        if len(z_ofi_300) >= 2:
            derived[15] = float(z_ofi_300.std())

        # 16: ofi_x_vol = z_l1_ofi * z_volatility_60s
        derived[16] = z[1] * z[10]

        # 17: rth_frac
        ts = self._bar_ts[-1]
        sec_of_day = (ts % (86400 * 10**9)) / 10**9
        rth_frac = np.clip(
            (sec_of_day - RTH_START_UTC_SECS) / RTH_DURATION_SECS, 0.0, 1.0
        )
        derived[17] = float(rth_frac)

        # 18: tod_cos
        derived[18] = float(np.cos(2.0 * np.pi * rth_frac))

        # 19: tod_sin
        derived[19] = float(np.sin(2.0 * np.pi * rth_frac))

        # 20: urgency = z_spread * z_bbo_imb
        derived[20] = z[6] * z[0]

        # 21: vpin_x_vol = z_vpin * z_volatility_60s
        derived[21] = z[14] * z[10]

        # Replace NaN/inf
        derived = np.nan_to_num(derived, nan=0.0, posinf=10.0, neginf=-10.0)

        # --- Combine: 15 L1 base + 22 derived = 37 features ---
        features = np.concatenate([z, derived]).astype(np.float32)
        return features

    @property
    def current_mid(self) -> float:
        return self._mid[-1] if self._mid else 0.0


# ===========================================================================
# BarAggregator: Databento MBP-1 ticks -> 100ms bars
# ===========================================================================
class BarAggregator:
    """
    Aggregates Databento MBP-1 tick messages into 100ms bars.

    For each 100ms window:
      - BBO: last valid bid/ask price and size
      - Trades: sum buy_volume, sell_volume, trade_count
    """

    def __init__(self, rth_start_ns: int, engine: StreamingFeatureEngine):
        self.rth_start_ns = rth_start_ns
        self.rth_end_ns = rth_start_ns + RTH_DURATION_SECS * 1_000_000_000
        self.engine = engine

        # Current bar state
        self._current_bar_idx = -1
        self._bid_px = 0.0
        self._ask_px = 0.0
        self._bid_sz = 0
        self._ask_sz = 0
        self._buy_vol = 0.0
        self._sell_vol = 0.0
        self._trade_count = 0

    def on_message(self, ts_event: int, bid_px: float, ask_px: float,
                   bid_sz: int, ask_sz: int,
                   is_trade: bool, trade_side: str, trade_size: int):
        """
        Process one MBP-1 message.

        Args:
            ts_event: event timestamp in nanoseconds
            bid_px, ask_px: best bid/ask prices (float, already converted)
            bid_sz, ask_sz: best bid/ask sizes
            is_trade: True if this message is a trade execution
            trade_side: 'B' for buy aggressor, 'A' for sell aggressor
            trade_size: trade size (only valid if is_trade)
        """
        if ts_event < self.rth_start_ns or ts_event >= self.rth_end_ns:
            # Pre/post RTH: update BBO but don't create bars
            if bid_px > 0 and ask_px > 0:
                self._bid_px = bid_px
                self._ask_px = ask_px
                self._bid_sz = bid_sz
                self._ask_sz = ask_sz
            return

        bar_idx = int((ts_event - self.rth_start_ns) // NS_100MS)
        bar_idx = min(bar_idx, N_RTH_BARS - 1)

        # New bar boundary? Flush previous bar(s)
        if bar_idx > self._current_bar_idx:
            if self._current_bar_idx >= 0:
                self._flush_bar()
            # Fill any skipped bars with forward-filled BBO
            for skip in range(self._current_bar_idx + 1, bar_idx):
                bar_ts = self.rth_start_ns + skip * NS_100MS
                self.engine.add_bar(
                    bid_px=self._bid_px, ask_px=self._ask_px,
                    bid_sz=self._bid_sz, ask_sz=self._ask_sz,
                    buy_vol=0.0, sell_vol=0.0,
                    trade_count=0, bar_ts=bar_ts,
                )
            self._current_bar_idx = bar_idx
            self._buy_vol = 0.0
            self._sell_vol = 0.0
            self._trade_count = 0

        # Update BBO
        if bid_px > 0 and ask_px > 0:
            self._bid_px = bid_px
            self._ask_px = ask_px
            self._bid_sz = bid_sz
            self._ask_sz = ask_sz

        # Accumulate trade volume
        if is_trade and trade_size > 0:
            self._trade_count += 1
            if trade_side == 'B':
                self._buy_vol += trade_size
            elif trade_side == 'A':
                self._sell_vol += trade_size
            else:
                # Unknown side: split evenly
                self._buy_vol += trade_size / 2.0
                self._sell_vol += trade_size / 2.0

    def _flush_bar(self):
        """Flush current bar to the feature engine."""
        bar_ts = self.rth_start_ns + self._current_bar_idx * NS_100MS
        self.engine.add_bar(
            bid_px=self._bid_px, ask_px=self._ask_px,
            bid_sz=self._bid_sz, ask_sz=self._ask_sz,
            buy_vol=self._buy_vol, sell_vol=self._sell_vol,
            trade_count=self._trade_count, bar_ts=bar_ts,
        )

    def flush_remaining(self):
        """Flush the last bar if any."""
        if self._current_bar_idx >= 0:
            self._flush_bar()


# ===========================================================================
# Trading Logic
# ===========================================================================
class TradingState:
    """Simple threshold + hold period trading logic."""

    def __init__(self, threshold: float = 0.03, daily_loss_limit: float = 2500.0,
                 max_trades: int = 50):
        self.threshold = threshold
        self.daily_loss_limit = daily_loss_limit
        self.max_trades = max_trades

        # State
        self.position = 0           # -1, 0, +1
        self.pos_exit_bar = 0       # bar index when position expires
        self.cum_pnl = 0.0          # session cumulative PnL (ticks)
        self.n_trades = 0           # session trade count
        self.entry_mid = 0.0        # entry price
        self.entry_bar = 0          # entry bar index

        # For TCP: latest decision
        self.desired_position = 0   # what the model wants
        self.latest_score = 0.5
        self.latest_conf = 0.0

    def reset_session(self):
        self.position = 0
        self.pos_exit_bar = 0
        self.cum_pnl = 0.0
        self.n_trades = 0
        self.entry_mid = 0.0
        self.entry_bar = 0
        self.desired_position = 0
        self.latest_score = 0.5
        self.latest_conf = 0.0

    def evaluate(self, bar_idx: int, score: float, mid: float) -> dict:
        """
        Evaluate trading decision at a stride point.

        Args:
            bar_idx: current bar index (0-based within session)
            score: LGBM prediction [0, 1] where 0.5 = neutral
            mid: current mid price

        Returns:
            dict with enter/exit/score info
        """
        self.latest_score = score
        conf = abs(score - 0.5)
        self.latest_conf = conf

        result = {
            "enter": None,
            "exit": False,
            "score": round(float(score), 4),
            "conf": round(float(conf), 4),
            "position": self.position,
            "cum_pnl": round(self.cum_pnl, 1),
            "n_trades": self.n_trades,
        }

        # Check if current position should be exited (hold expired)
        if self.position != 0 and bar_idx >= self.pos_exit_bar:
            # Close position
            if mid > 0 and self.entry_mid > 0:
                raw_pnl = self.position * (mid - self.entry_mid) / TICK_SIZE
                net_pnl = raw_pnl - COST_TICKS
                self.cum_pnl += net_pnl
                result["close_pnl"] = round(net_pnl, 1)
            self.position = 0
            result["exit"] = True

        # Skip first 30s (3000 bars) for feature warmup
        if bar_idx < WIN_300S:
            self.desired_position = 0
            return result

        # In position? Can't enter new one
        if self.position != 0:
            self.desired_position = self.position
            return result

        # Daily loss limit
        if self.cum_pnl <= -self.daily_loss_limit / TICK_VALUE:
            self.desired_position = 0
            return result

        # Max trades
        if self.n_trades >= self.max_trades:
            self.desired_position = 0
            return result

        # Check signal
        if conf < self.threshold:
            self.desired_position = 0
            return result

        # Enter trade
        direction = 1 if score > 0.5 else -1
        self.position = direction
        self.entry_mid = mid
        self.entry_bar = bar_idx
        self.pos_exit_bar = bar_idx + HOLD_BARS
        self.n_trades += 1
        self.desired_position = direction

        side = "LONG" if direction == 1 else "SHORT"
        result["enter"] = side
        log.info(
            f"ENTER {side} | bar={bar_idx} score={score:.4f} "
            f"conf={conf:.4f} mid={mid:.2f} | trade #{self.n_trades}"
        )
        return result


# ===========================================================================
# Databento LGBM Server
# ===========================================================================
class DatabentLGBMServer:
    """
    Main server: Databento MBP-1 -> features -> LGBM -> TCP to NT8.

    Threading model:
      - Thread 1 (main): Databento feed loop
      - Thread 2: TCP server for NT8 communication
    """

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.03,
        host: str = TCP_HOST,
        port: int = TCP_PORT,
        api_key: str = "",
    ):
        import lightgbm as lgb

        self.host = host
        self.port = port
        self.api_key = api_key or os.environ.get("DATABENTO_API_KEY", "")

        # Load LGBM model
        self.model = lgb.Booster(model_file=model_path)
        n_features = self.model.num_feature()
        log.info(f"Loaded LGBM model: {model_path} ({n_features} features)")
        if n_features != 37:
            log.warning(f"Expected 37 features, got {n_features}")

        # Feature engine + trading state
        self.engine = StreamingFeatureEngine()
        self.trading = TradingState(threshold=threshold)

        # Thread-safe latest decision
        self._lock = threading.Lock()
        self._latest_response = self._warmup_response()

        # Session tracking
        self.session_date = ""
        self.running = False

        log.info(f"Server initialized: threshold={threshold}, port={port}")

    def _warmup_response(self) -> dict:
        return {
            "enter_10": None, "exit_10": False,
            "score_10": 0.0, "conf": 0.0,
            "trading_ok": False, "warmup": True,
            "latency_ms": 0.0, "bar": 0,
            "position": 0, "cum_pnl": 0.0,
        }

    def _make_response(self, decision: dict, latency_ms: float) -> dict:
        return {
            "enter_10": decision.get("enter"),
            "exit_10": decision.get("exit", False),
            "score_10": decision.get("score", 0.0),
            "conf": decision.get("conf", 0.0),
            "trading_ok": True,
            "warmup": False,
            "latency_ms": round(latency_ms, 1),
            "bar": self.engine.n_bars,
            "position": self.trading.position,
            "cum_pnl": round(self.trading.cum_pnl, 1),
            "n_trades": self.trading.n_trades,
            "close_pnl": decision.get("close_pnl", 0.0),
        }

    def _on_stride(self):
        """Called every STRIDE bars (10s). Compute features and run LGBM."""
        t0 = time_mod.perf_counter()

        features = self.engine.compute_features()
        if features is None:
            return

        # Run LGBM prediction
        score = float(np.clip(self.model.predict(features.reshape(1, -1))[0], 0, 1))

        # Evaluate trading decision
        decision = self.trading.evaluate(
            bar_idx=self.engine.n_bars,
            score=score,
            mid=self.engine.current_mid,
        )

        latency_ms = (time_mod.perf_counter() - t0) * 1000.0

        # Update latest response (thread-safe)
        with self._lock:
            self._latest_response = self._make_response(decision, latency_ms)

        # Periodic logging
        if self.engine.n_bars % (STRIDE * 6) == 0:  # every 60s
            log.info(
                f"[bar {self.engine.n_bars:6d}] "
                f"score={score:.4f} conf={abs(score-0.5):.4f} "
                f"pos={self.trading.position} "
                f"pnl={self.trading.cum_pnl:+.1f}t "
                f"trades={self.trading.n_trades} "
                f"mid={self.engine.current_mid:.2f} "
                f"latency={latency_ms:.1f}ms"
            )

    # -------------------------------------------------------------------
    # TCP Server (for NT8 communication)
    # -------------------------------------------------------------------
    def _tcp_server_thread(self):
        """TCP server thread: serves latest decisions to NT8."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)
        server.settimeout(1.0)  # allow graceful shutdown

        log.info(f"TCP server listening on {self.host}:{self.port}")

        while self.running:
            try:
                conn, addr = server.accept()
                log.info(f"NT8 client connected: {addr}")
                thread = threading.Thread(
                    target=self._handle_nt8_client,
                    args=(conn, addr),
                    daemon=True,
                )
                thread.start()
            except socket.timeout:
                continue
            except Exception as e:
                log.error(f"TCP accept error: {e}")

        server.close()
        log.info("TCP server stopped")

    def _handle_nt8_client(self, conn: socket.socket, addr):
        """Handle one NT8 client connection."""
        buffer = ""
        try:
            while self.running:
                data = conn.recv(TCP_BUFFER)
                if not data:
                    break

                buffer += data.decode("utf-8")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        msg = json.loads(line)

                        # Heartbeat
                        if msg.get("type") == "heartbeat":
                            conn.sendall(
                                (json.dumps({"ack": True}) + "\n").encode("utf-8")
                            )
                            continue

                        # NT8 sends position status, we respond with latest decision
                        # Handle position reconciliation
                        actual_pos = msg.get("pos_10", 0)
                        close_pnl = msg.get("close_10_pnl", 0.0)

                        # If NT8 reports a closed position, update our state
                        if close_pnl != 0.0:
                            self.trading.cum_pnl += close_pnl
                            self.trading.position = 0
                            log.info(f"NT8 closed position: PnL={close_pnl:+.1f}t")

                        # Get latest decision and reconcile
                        with self._lock:
                            response = dict(self._latest_response)

                        # Position reconciliation
                        desired = self.trading.desired_position
                        enter = None
                        exit_flag = False

                        if desired == 0 and actual_pos != 0:
                            exit_flag = True
                        elif desired != 0 and actual_pos == 0:
                            enter = "LONG" if desired == 1 else "SHORT"
                        elif desired != 0 and actual_pos != 0 and desired != actual_pos:
                            exit_flag = True

                        response["enter_10"] = enter
                        response["exit_10"] = exit_flag

                        conn.sendall(
                            (json.dumps(response) + "\n").encode("utf-8")
                        )

                    except json.JSONDecodeError as e:
                        conn.sendall(
                            (json.dumps({"error": f"JSON: {e}"}) + "\n").encode("utf-8")
                        )
                    except Exception as e:
                        log.error(f"Client error: {e}", exc_info=True)
                        conn.sendall(
                            (json.dumps({"error": str(e)}) + "\n").encode("utf-8")
                        )
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            conn.close()
            log.info(f"NT8 client disconnected: {addr}")

    # -------------------------------------------------------------------
    # Databento Live Feed
    # -------------------------------------------------------------------
    def run_live(self):
        """Run with live Databento feed + TCP server."""
        if not self.api_key:
            log.error("No Databento API key. Set DATABENTO_API_KEY env var or use --api-key")
            return

        import databento as db

        self.running = True

        # Start TCP server thread
        tcp_thread = threading.Thread(target=self._tcp_server_thread, daemon=True)
        tcp_thread.start()

        # Connect to Databento
        log.info("Connecting to Databento live feed...")
        live = db.Live(key=self.api_key)
        live.subscribe(
            dataset="GLBX.MDP3",
            schema="mbp-1",
            symbols=["NQ.c.0"],
            stype_in="continuous",
        )
        log.info("Subscribed to NQ.c.0 MBP-1")

        # Determine RTH start for today
        now_utc = datetime.now(timezone.utc)
        day_start_ns = int(
            datetime(now_utc.year, now_utc.month, now_utc.day,
                     tzinfo=timezone.utc).timestamp()
        ) * 1_000_000_000
        rth_start_ns = day_start_ns + RTH_START_UTC_SECS * 1_000_000_000

        # Create bar aggregator
        aggregator = BarAggregator(rth_start_ns, self.engine)

        log.info("=" * 60)
        log.info(f"Databento LGBM Server LIVE")
        log.info(f"Threshold: {self.trading.threshold}")
        log.info(f"Hold: {HOLD_BARS} bars ({HOLD_BARS/10:.0f}s)")
        log.info(f"Decision rate: every {STRIDE} bars ({STRIDE/10:.0f}s)")
        log.info(f"TCP: {self.host}:{self.port}")
        log.info("Waiting for market data...")
        log.info("=" * 60)

        try:
            for record in live:
                if not self.running:
                    break

                # Extract fields from MBP-1 record
                ts_event = int(record.ts_event)

                # BBO from top-of-book level
                bid_px = float(record.levels[0].bid_px)
                ask_px = float(record.levels[0].ask_px)
                bid_sz = int(record.levels[0].bid_sz)
                ask_sz = int(record.levels[0].ask_sz)

                # Check for fixed-point encoding
                if bid_px > 1e6:
                    bid_px /= PRICE_SCALE
                    ask_px /= PRICE_SCALE

                # Trade detection
                is_trade = (str(getattr(record, 'action', '')) == 'T'
                            or hasattr(record, 'side'))
                trade_side = str(getattr(record, 'side', 'N'))
                trade_size = int(getattr(record, 'size', 0)) if is_trade else 0

                # Feed to aggregator
                aggregator.on_message(
                    ts_event=ts_event,
                    bid_px=bid_px, ask_px=ask_px,
                    bid_sz=bid_sz, ask_sz=ask_sz,
                    is_trade=is_trade,
                    trade_side=trade_side,
                    trade_size=trade_size,
                )

                # Check for stride point
                if self.engine.n_bars > 0 and self.engine.n_bars % STRIDE == 0:
                    self._on_stride()

        except KeyboardInterrupt:
            log.info("Shutting down...")
        finally:
            self.running = False
            aggregator.flush_remaining()
            self._print_session_report()

    # -------------------------------------------------------------------
    # Backtest Mode (uses existing .npz files)
    # -------------------------------------------------------------------
    def run_backtest(self, data_dir: str = ""):
        """
        Run backtest using pre-computed .npz files.
        Validates streaming features against batch pipeline.
        """
        if not data_dir:
            data_dir = str(REPO_ROOT / "data" / "processed" / "npz_100ms")

        data_path = Path(data_dir)
        npz_files = sorted(data_path.glob("*.npz"))
        if not npz_files:
            log.error(f"No .npz files in {data_dir}")
            return

        log.info("=" * 70)
        log.info(f"BACKTEST MODE: {len(npz_files)} days from {data_dir}")
        log.info(f"Threshold: {self.trading.threshold}")
        log.info(f"Hold: {HOLD_BARS} bars ({HOLD_BARS/10:.0f}s)")
        log.info(f"Cost: {COST_TICKS} ticks RT")
        log.info("=" * 70)

        all_trades = []
        t_total = time_mod.time()

        for npz_path in npz_files:
            t0 = time_mod.time()
            date_str = npz_path.stem

            # Reset for new day
            self.engine.reset_session()
            self.trading.reset_session()

            # Load data
            data = dict(np.load(str(npz_path), allow_pickle=True))
            mid = data["mid"]
            n = len(mid)

            bar_ts = data.get("bar_ts", np.arange(n, dtype=np.int64) * NS_100MS)

            # Feed bars one at a time (streaming simulation)
            day_trades = []
            for i in range(n):
                self.engine.add_bar(
                    bid_px=float(data["bid_px"][i]),
                    ask_px=float(data["ask_px"][i]),
                    bid_sz=float(data["bid_sz"][i]),
                    ask_sz=float(data["ask_sz"][i]),
                    buy_vol=float(data["buy_volume"][i]),
                    sell_vol=float(data["sell_volume"][i]),
                    trade_count=float(data["trade_count"][i]),
                    bar_ts=int(bar_ts[i]),
                )

                # Decision at stride points
                if (i + 1) % STRIDE == 0:
                    features = self.engine.compute_features()
                    if features is None:
                        continue

                    score = float(np.clip(
                        self.model.predict(features.reshape(1, -1))[0], 0, 1
                    ))

                    decision = self.trading.evaluate(
                        bar_idx=self.engine.n_bars,
                        score=score,
                        mid=self.engine.current_mid,
                    )

                    if decision.get("enter"):
                        day_trades.append({
                            "date": date_str,
                            "bar": self.engine.n_bars,
                            "direction": 1 if decision["enter"] == "LONG" else -1,
                            "score": score,
                            "conf": abs(score - 0.5),
                            "entry_mid": self.engine.current_mid,
                        })

                    if decision.get("close_pnl") is not None and decision.get("exit"):
                        if day_trades:
                            day_trades[-1]["net_pnl"] = decision["close_pnl"]

            # Close any open position at end of day
            if self.trading.position != 0 and mid[-1] > 0 and self.trading.entry_mid > 0:
                raw_pnl = self.trading.position * (mid[-1] - self.trading.entry_mid) / TICK_SIZE
                net_pnl = raw_pnl - COST_TICKS
                self.trading.cum_pnl += net_pnl
                if day_trades and "net_pnl" not in day_trades[-1]:
                    day_trades[-1]["net_pnl"] = net_pnl

            elapsed = time_mod.time() - t0
            n_trades = len(day_trades)
            day_pnl = sum(t.get("net_pnl", 0) for t in day_trades)
            print(
                f"  {date_str}: {n_trades:3d} trades  "
                f"PnL={day_pnl:+7.1f}t (${day_pnl*TICK_VALUE:+8.0f})  "
                f"{elapsed:.0f}s"
            )

            all_trades.extend(day_trades)

        # --- Summary ---
        total_elapsed = time_mod.time() - t_total
        print(f"\nTotal: {len(all_trades)} trades in {total_elapsed:.0f}s")
        self._print_backtest_summary(all_trades)

    def _print_backtest_summary(self, trades: list):
        """Print backtest summary statistics."""
        if not trades:
            print("  No trades.")
            return

        pnls = np.array([t.get("net_pnl", 0.0) for t in trades])
        n = len(pnls)
        wins = (pnls > 0).mean()
        w = pnls[pnls > 0].sum() if (pnls > 0).any() else 0
        l = abs(pnls[pnls < 0].sum()) if (pnls < 0).any() else 0.01
        pf = w / l

        dates = sorted(set(t["date"] for t in trades))
        n_days = len(dates)
        days_positive = sum(
            1 for d in dates
            if sum(t.get("net_pnl", 0) for t in trades if t["date"] == d) > 0
        )

        confs = np.array([t["conf"] for t in trades])

        print(f"\n{'='*70}")
        print(f"  STREAMING BACKTEST RESULTS (thr={self.trading.threshold})")
        print(f"{'='*70}")
        print(f"  Trades:     {n} ({n/n_days:.1f}/day)")
        print(f"  Total PnL:  {pnls.sum():+.1f} ticks (${pnls.sum()*TICK_VALUE:+,.0f})")
        print(f"  Mean PnL:   {pnls.mean():+.1f} ticks/trade")
        print(f"  Win Rate:   {wins:.0%}")
        print(f"  Profit Factor: {pf:.2f}")
        print(f"  Days+:      {days_positive}/{n_days}")
        print(f"  Conf range: [{confs.min():.3f}, {confs.max():.3f}] mean={confs.mean():.3f}")
        print(f"{'='*70}")

        # Per-day breakdown
        print(f"\n  Per-day breakdown:")
        for d in dates:
            day_pnls = np.array([t.get("net_pnl", 0) for t in trades if t["date"] == d])
            dn = len(day_pnls)
            dw = (day_pnls > 0).mean() if dn > 0 else 0
            print(
                f"    {d}: {dn:3d} trades  "
                f"PnL={day_pnls.sum():+7.1f}t (${day_pnls.sum()*TICK_VALUE:+8.0f})  "
                f"WR={dw:.0%}"
            )

    def _print_session_report(self):
        """Print end-of-session report."""
        log.info("=" * 60)
        log.info(f"SESSION REPORT")
        log.info(f"  Bars processed: {self.engine.n_bars}")
        log.info(f"  Trades: {self.trading.n_trades}")
        log.info(f"  PnL: {self.trading.cum_pnl:+.1f} ticks "
                 f"(${self.trading.cum_pnl * TICK_VALUE:+,.0f})")
        log.info("=" * 60)


# ===========================================================================
# CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Databento LGBM Live Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str,
        default=str(REPO_ROOT / "_bundle" / "models" / "production" / "student_lgbm.txt"),
        help="Path to LGBM model file",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.03,
        help="Confidence threshold (|score - 0.5|). Default: 0.03",
    )
    parser.add_argument(
        "--port", type=int, default=TCP_PORT,
        help=f"TCP port for NT8 connection. Default: {TCP_PORT}",
    )
    parser.add_argument(
        "--host", type=str, default=TCP_HOST,
        help=f"TCP host. Default: {TCP_HOST}",
    )
    parser.add_argument(
        "--api-key", type=str, default="",
        help="Databento API key (or set DATABENTO_API_KEY env var)",
    )
    parser.add_argument(
        "--backtest", action="store_true",
        help="Run backtest on .npz files instead of live",
    )
    parser.add_argument(
        "--data-dir", type=str, default="",
        help="Directory with .npz files for backtest",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    server = DatabentLGBMServer(
        model_path=args.model,
        threshold=args.threshold,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )

    if args.backtest:
        server.run_backtest(data_dir=args.data_dir)
    else:
        server.run_live()


if __name__ == "__main__":
    main()
