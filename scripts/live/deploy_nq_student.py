#!/usr/bin/env python3
"""
Phase 5: NQ Student Live Execution Harness
============================================
Paper then live NQ trading with L1 student model + SafetyBrakeManager.

Architecture:
  1. Data feed: Databento Live -> NQ MBP-1 (BBO + trades)
  2. Feature calc: Real-time 50-dim L1 features at 1s bars
  3. Inference: StudentModelLRPT CPU (<100ms/bar)
  4. Gate: Confidence threshold, min 5min between trades, RTH only, no first/last 5min
  5. Execution: IB market orders (ib_insync)
  6. Position: 1 contract max, bracket TP/SL from FillModule cost estimate
  7. Risk: -$500 daily loss limit, force-flat 15:55 ET
  8. Logging: Every decision + features + scores + fills

Safety Brakes (lesson E from ES scalper):
  1. DD Brake: Session PnL < -$500 -> halt
  2. Volatility Spike Brake: 15s vol > 3x 1h mean -> raise threshold
  3. Feature Drift Brake: >3 features outside p1/p99 by >5x for >10s -> pause 60s
  4. IC Degradation Brake: rolling 100-trade IC < -0.02 -> pause
  5. Latency Brake: inference > 200ms for 5 consecutive bars -> pause

Usage:
    # Paper trading (default)
    python scripts/live/deploy_nq_student.py --checkpoint checkpoints/student_l1_5min/student_l1_best_ic.pt

    # Live trading
    python scripts/live/deploy_nq_student.py --checkpoint ... --live --ib-port 7497

    # With custom threshold
    python scripts/live/deploy_nq_student.py --checkpoint ... --threshold 0.7
"""

import argparse
import gc
import json
import logging
import math
import os
import signal
import sys
import time as time_mod
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule, Perturbation

logger = logging.getLogger("NQ_STUDENT")


# ===========================================================================
# Constants
# ===========================================================================
TICK_SIZE = 0.25
TICK_VALUE = 5.00
POINT_VALUE = 20.00
COMMISSION_PER_SIDE = 1.24
COMMISSION_RT_TICKS = (COMMISSION_PER_SIDE * 2) / TICK_VALUE  # 0.496
PRICE_SCALE = 1_000_000_000  # Databento fixed-point encoding

# RTH window (UTC): 14:30 - 21:00
RTH_START_H, RTH_START_M = 14, 30
RTH_END_H, RTH_END_M = 21, 0
BUFFER_MINUTES = 5  # skip first/last 5 min of session

# Risk parameters
DAILY_LOSS_LIMIT_USD = 500.0
MAX_POSITION = 1  # contracts
FORCE_FLAT_MINUTES_BEFORE_CLOSE = 5  # force flat 5 min before RTH close
MIN_TRADE_INTERVAL_S = 300  # 5 minutes between trades

# Feature contract
FEATURE_MANIFEST_PATH = REPO_ROOT / "scripts" / "distillation" / "feature_manifest.json"
N_FEATURES = 50
NORM_CLIP = 10.0


# ===========================================================================
# Safety Brake Manager (Lesson E from ES scalper)
# ===========================================================================
@dataclass
class BrakeState:
    """State of all safety brakes."""
    dd_halted: bool = False
    dd_reason: str = ""
    vol_threshold_boost: float = 0.0
    vol_boost_decay_until_bar: int = 0       # bar-count-based (was time.time())
    feature_drift_pause_until_bar: int = 0   # bar-count-based (was time.time())
    feature_drift_consecutive: int = 0
    ic_paused: bool = False
    ic_reason: str = ""
    latency_consecutive_fails: int = 0
    latency_paused: bool = False


class SafetyBrakeManager:
    """
    Automated circuit breakers that HALT trading (not just log).

    5 brakes:
      1. DD Brake: session PnL < -$500 -> halt all trading
      2. Vol Spike: 15s realized vol > 3x rolling 1h mean -> raise threshold
      3. Feature Drift: >3 features outside contract for >10s -> pause 60s
      4. IC Degradation: rolling 100-trade IC < -0.02 -> pause
      5. Latency: inference > 200ms for 5 consecutive bars -> pause
    """

    def __init__(
        self,
        daily_loss_limit: float = DAILY_LOSS_LIMIT_USD,
        vol_spike_multiplier: float = 3.0,
        vol_threshold_boost: float = 0.5,
        vol_boost_decay_s: float = 300.0,
        drift_consecutive_threshold: int = 100,  # 10s at 100ms bars or 10 at 1s
        drift_pause_s: float = 60.0,
        ic_window: int = 100,
        ic_negative_threshold: float = -0.02,
        ic_weak_threshold: float = 0.01,
        ic_weak_trade_count: int = 200,
        latency_threshold_ms: float = 200.0,
        latency_consecutive_limit: int = 5,
        feature_manifest_path: Optional[Path] = None,
    ):
        self.daily_loss_limit = daily_loss_limit
        self.vol_spike_mult = vol_spike_multiplier
        self.vol_boost_amount = vol_threshold_boost
        self.vol_boost_decay_s = vol_boost_decay_s
        self.drift_consecutive_threshold = drift_consecutive_threshold
        self.drift_pause_s = drift_pause_s
        self.ic_window = ic_window
        self.ic_negative_threshold = ic_negative_threshold
        self.ic_weak_threshold = ic_weak_threshold
        self.ic_weak_trade_count = ic_weak_trade_count
        self.latency_threshold_ms = latency_threshold_ms
        self.latency_consecutive_limit = latency_consecutive_limit

        self.state = BrakeState()

        # Buffers for vol computation
        self.vol_15s_buffer: deque = deque(maxlen=150)   # 15s at 100ms = 150 bars
        self.vol_1h_buffer: deque = deque(maxlen=36000)  # 1h at 100ms = 36000 bars

        # For IC tracking
        self.trade_directions: deque = deque(maxlen=ic_window)  # predicted direction score
        self.trade_returns: deque = deque(maxlen=ic_window)     # realized return

        # Cumulative trade counter for weak IC check
        self.total_trades_since_reset = 0

        # Drift events log
        self.drift_events: List[Dict] = []

        # Feature contract (loaded lazily)
        self._manifest = None
        self._manifest_path = feature_manifest_path or FEATURE_MANIFEST_PATH

    def _load_manifest(self):
        """Load feature manifest for drift checking."""
        if self._manifest is not None:
            return
        if self._manifest_path.exists():
            with open(self._manifest_path) as f:
                self._manifest = json.load(f)
            logger.info(f"Loaded feature manifest: {self._manifest['total_features']} features")
        else:
            logger.warning(f"Feature manifest not found: {self._manifest_path}")
            self._manifest = {"features": []}

    # -------------------------------------------------------------------
    # Brake 1: DD Brake
    # -------------------------------------------------------------------
    def check_dd(self, session_pnl_usd: float) -> Tuple[bool, str]:
        """Check daily drawdown limit. Returns (halted, reason)."""
        if session_pnl_usd < -self.daily_loss_limit:
            self.state.dd_halted = True
            self.state.dd_reason = (
                f"DD brake: session PnL ${session_pnl_usd:.2f} < "
                f"-${self.daily_loss_limit:.2f} limit"
            )
            logger.critical(self.state.dd_reason)
            return True, self.state.dd_reason
        return False, ""

    # -------------------------------------------------------------------
    # Brake 2: Volatility Spike Brake
    # -------------------------------------------------------------------
    def update_vol(self, mid_return: float) -> None:
        """Update volatility buffers with new return observation."""
        self.vol_15s_buffer.append(mid_return)
        self.vol_1h_buffer.append(mid_return)

    def check_vol_spike(self, bar_idx: int = 0) -> Tuple[bool, float]:
        """
        Check for volatility spike.
        Returns (spike_detected, threshold_boost).

        Uses bar_idx for decay timing so it works at any replay speed.
        """
        # Decay existing boost (bar-count-based)
        if self.state.vol_threshold_boost > 0 and bar_idx > self.state.vol_boost_decay_until_bar:
            self.state.vol_threshold_boost = 0.0

        if len(self.vol_15s_buffer) < 15 or len(self.vol_1h_buffer) < 60:
            return False, 0.0

        vol_15s = np.std(list(self.vol_15s_buffer))
        vol_1h = np.std(list(self.vol_1h_buffer))

        if vol_1h < 1e-10:
            return False, 0.0

        ratio = vol_15s / vol_1h
        if ratio > self.vol_spike_mult:
            self.state.vol_threshold_boost = self.vol_boost_amount
            # Decay after vol_boost_decay_s bars (1 bar = 1 second)
            self.state.vol_boost_decay_until_bar = bar_idx + int(self.vol_boost_decay_s)
            reason = (
                f"Vol spike: 15s_vol={vol_15s:.6f} / 1h_vol={vol_1h:.6f} "
                f"= {ratio:.1f}x > {self.vol_spike_mult}x. "
                f"Threshold boosted by +{self.vol_boost_amount}"
            )
            logger.warning(reason)
            return True, self.state.vol_threshold_boost

        return False, self.state.vol_threshold_boost

    # -------------------------------------------------------------------
    # Brake 3: Feature Drift Brake
    # -------------------------------------------------------------------
    def check_feature_drift(self, features: np.ndarray, bar_idx: int = 0) -> Tuple[bool, str]:
        """
        Check features against contract ranges.

        If >3 features outside p1/p99 by >5x for >10 consecutive seconds,
        pause trading for 60 seconds (60 bars at 1s interval).

        If any feature is NaN, signal to skip bar entirely.

        Uses bar_idx for pause timing so it works at any replay speed.
        """
        self._load_manifest()

        # Check if currently paused (bar-count-based)
        if bar_idx < self.state.feature_drift_pause_until_bar:
            remaining = self.state.feature_drift_pause_until_bar - bar_idx
            return True, f"Feature drift pause: {remaining} bars remaining"

        # NaN check — skip bar entirely
        if np.any(np.isnan(features)):
            nan_count = np.sum(np.isnan(features))
            logger.warning(f"NaN in {nan_count} features — skipping bar")
            return True, f"NaN in {nan_count} features"

        # Outlier check against manifest
        n_outlier = 0
        outlier_names = []
        for spec in self._manifest.get("features", []):
            idx = spec["index"]
            if idx >= len(features):
                continue
            p1 = spec["expected_range_p1"]
            p99 = spec["expected_range_p99"]
            range_width = max(abs(p99 - p1), 1e-6)
            low_bound = p1 - 5.0 * range_width
            high_bound = p99 + 5.0 * range_width

            val = features[idx]
            if val < low_bound or val > high_bound:
                n_outlier += 1
                outlier_names.append(spec["name"])

        if n_outlier > 3:
            self.state.feature_drift_consecutive += 1
        else:
            self.state.feature_drift_consecutive = 0

        # 10 consecutive 1s bars with >3 outlier features -> pause
        if self.state.feature_drift_consecutive >= self.drift_consecutive_threshold:
            self.state.feature_drift_pause_until_bar = bar_idx + int(self.drift_pause_s)
            self.state.feature_drift_consecutive = 0
            event = {
                "time": datetime.now(timezone.utc).isoformat(),
                "type": "feature_drift_pause",
                "n_outlier": n_outlier,
                "features": outlier_names[:10],
                "pause_s": self.drift_pause_s,
            }
            self.drift_events.append(event)
            reason = (
                f"Feature drift: {n_outlier} features outside contract for "
                f"{self.drift_consecutive_threshold}s. Pausing {self.drift_pause_s}s. "
                f"Features: {outlier_names[:5]}"
            )
            logger.warning(reason)
            return True, reason

        return False, ""

    # -------------------------------------------------------------------
    # Brake 4: IC Degradation Brake
    # -------------------------------------------------------------------
    def record_trade_for_ic(self, direction_score: float, realized_ret: float) -> None:
        """Record a trade for rolling IC computation."""
        self.trade_directions.append(direction_score)
        self.trade_returns.append(realized_ret)
        self.total_trades_since_reset += 1

    def check_ic_degradation(self) -> Tuple[bool, str, float]:
        """
        Check rolling IC degradation.
        Returns (paused, reason, threshold_boost).
        """
        if len(self.trade_directions) < 30:
            return False, "", 0.0

        from scipy.stats import spearmanr
        dirs = np.array(list(self.trade_directions))
        rets = np.array(list(self.trade_returns))
        valid = ~np.isnan(dirs) & ~np.isnan(rets)
        if valid.sum() < 20:
            return False, "", 0.0

        ic, _ = spearmanr(dirs[valid], rets[valid])
        if np.isnan(ic):
            return False, "", 0.0

        # Negative edge -> pause trading, alert
        if ic < self.ic_negative_threshold:
            self.state.ic_paused = True
            self.state.ic_reason = (
                f"IC brake: rolling {len(dirs)}-trade IC = {ic:.4f} "
                f"< {self.ic_negative_threshold} (negative edge)"
            )
            logger.critical(self.state.ic_reason)
            return True, self.state.ic_reason, 0.0

        # Weak edge for extended period -> raise threshold
        threshold_boost = 0.0
        if ic < self.ic_weak_threshold and self.total_trades_since_reset > self.ic_weak_trade_count:
            threshold_boost = 0.3
            reason = (
                f"IC weak: rolling IC = {ic:.4f} < {self.ic_weak_threshold} "
                f"after {self.total_trades_since_reset} trades. "
                f"Raising threshold by +0.3"
            )
            logger.warning(reason)
            return False, reason, threshold_boost

        # IC recovered -> unpause
        if self.state.ic_paused and ic > 0.0:
            self.state.ic_paused = False
            self.state.ic_reason = ""
            logger.info(f"IC recovered: rolling IC = {ic:.4f}")

        return self.state.ic_paused, self.state.ic_reason, threshold_boost

    # -------------------------------------------------------------------
    # Brake 5: Latency Brake
    # -------------------------------------------------------------------
    def check_latency(self, latency_ms: float) -> Tuple[bool, str]:
        """Check inference latency. Pause if >200ms for 5 consecutive bars."""
        if latency_ms > self.latency_threshold_ms:
            self.state.latency_consecutive_fails += 1
        else:
            self.state.latency_consecutive_fails = 0
            self.state.latency_paused = False

        if self.state.latency_consecutive_fails >= self.latency_consecutive_limit:
            self.state.latency_paused = True
            reason = (
                f"Latency brake: {latency_ms:.1f}ms > {self.latency_threshold_ms}ms "
                f"for {self.state.latency_consecutive_fails} consecutive bars"
            )
            logger.warning(reason)
            return True, reason

        return False, ""

    # -------------------------------------------------------------------
    # Master check
    # -------------------------------------------------------------------
    def should_trade(
        self,
        session_pnl_usd: float,
        features: np.ndarray,
        latency_ms: float,
        bar_idx: int = 0,
    ) -> Tuple[bool, str, float]:
        """
        Run all 5 brake checks.

        Args:
            bar_idx: Current bar count (used for timing instead of wall-clock,
                     so brakes work correctly at any replay/backtest speed).

        Returns:
            (allow_trade, reason_if_blocked, threshold_boost)
        """
        total_boost = 0.0

        # Brake 1: DD
        halted, reason = self.check_dd(session_pnl_usd)
        if halted:
            return False, reason, 0.0

        # Brake 2: Vol spike (just adjusts threshold, doesn't block)
        _, vol_boost = self.check_vol_spike(bar_idx=bar_idx)
        total_boost += vol_boost

        # Brake 3: Feature drift
        drift_blocked, drift_reason = self.check_feature_drift(features, bar_idx=bar_idx)
        if drift_blocked:
            return False, drift_reason, 0.0

        # Brake 4: IC degradation
        ic_blocked, ic_reason, ic_boost = self.check_ic_degradation()
        if ic_blocked:
            return False, ic_reason, 0.0
        total_boost += ic_boost

        # Brake 5: Latency
        lat_blocked, lat_reason = self.check_latency(latency_ms)
        if lat_blocked:
            return False, lat_reason, 0.0

        return True, "", total_boost

    def reset_session(self) -> None:
        """Reset for new trading day."""
        self.state = BrakeState()
        self.vol_15s_buffer.clear()
        self.vol_1h_buffer.clear()
        self.trade_directions.clear()
        self.trade_returns.clear()
        self.total_trades_since_reset = 0
        self.drift_events.clear()
        logger.info("SafetyBrakeManager: session reset")


# ===========================================================================
# Real-time L1 Feature Calculator
# ===========================================================================
class L1FeatureCalculator:
    """
    Real-time 50-dim L1 feature calculator from Databento MBP-1 messages.

    Maintains rolling buffers for trade-based and quote-based features.
    Produces one feature vector per 1-second bar.
    """

    def __init__(
        self,
        norm_mean: Optional[np.ndarray] = None,
        norm_std: Optional[np.ndarray] = None,
    ):
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        # BBO state
        self.bid_price = 0.0
        self.ask_price = 0.0
        self.bid_size = 0
        self.ask_size = 0
        self.mid_price = 0.0
        self.spread_ticks = 0.0

        # Rolling buffers (1s resolution)
        self.max_window = 300  # 300s = 5 min (longest window)

        # Trade accumulators (per 1s bar)
        self.bar_buy_volume = 0.0
        self.bar_sell_volume = 0.0
        self.bar_trade_count = 0
        self.bar_signed_volume = 0.0
        self.bar_quote_updates = 0

        # Rolling history (1s bars)
        self.mid_history: deque = deque(maxlen=self.max_window + 1)
        self.buy_vol_history: deque = deque(maxlen=self.max_window)
        self.sell_vol_history: deque = deque(maxlen=self.max_window)
        self.trade_count_history: deque = deque(maxlen=self.max_window)
        self.signed_vol_history: deque = deque(maxlen=self.max_window)
        self.bid_size_history: deque = deque(maxlen=self.max_window)
        self.ask_size_history: deque = deque(maxlen=self.max_window)
        self.l1_imb_history: deque = deque(maxlen=self.max_window)
        self.spread_history: deque = deque(maxlen=self.max_window)
        self.quote_update_history: deque = deque(maxlen=self.max_window)

        # Session accumulators
        self.session_cum_buy_vol = 0.0
        self.session_cum_sell_vol = 0.0
        self.session_volume_weighted_price = 0.0
        self.session_total_volume = 0.0
        self.session_start_time_ns = 0

        # Last bar timestamp
        self.last_bar_ts = 0

    def on_trade(self, price: float, size: int, side: str) -> None:
        """Process a trade message. side='A' = BUY aggressor, side='B' = SELL."""
        if side == 'A':  # resting ask lifted = buy aggressor
            self.bar_buy_volume += size
            self.bar_signed_volume += size
        else:
            self.bar_sell_volume += size
            self.bar_signed_volume -= size
        self.bar_trade_count += 1

        # VWAP accumulator
        self.session_volume_weighted_price += price * size
        self.session_total_volume += size

    def on_quote(self, bid: float, ask: float, bid_sz: int, ask_sz: int) -> None:
        """Process a BBO quote update."""
        self.bid_price = bid
        self.ask_price = ask
        self.bid_size = bid_sz
        self.ask_size = ask_sz
        if bid > 0 and ask > 0:
            self.mid_price = (bid + ask) / 2.0
            self.spread_ticks = (ask - bid) / TICK_SIZE
        self.bar_quote_updates += 1

    def flush_bar(self) -> Optional[np.ndarray]:
        """
        Flush accumulated 1s bar data and compute features.
        Returns (50,) feature vector or None if not enough history.
        """
        # Store bar data in history
        self.mid_history.append(self.mid_price)
        self.buy_vol_history.append(self.bar_buy_volume)
        self.sell_vol_history.append(self.bar_sell_volume)
        self.trade_count_history.append(self.bar_trade_count)
        self.signed_vol_history.append(self.bar_signed_volume)
        self.bid_size_history.append(self.bid_size)
        self.ask_size_history.append(self.ask_size)

        total = self.bid_size + self.ask_size
        imb = (self.bid_size - self.ask_size) / max(total, 1)
        self.l1_imb_history.append(imb)
        self.spread_history.append(self.spread_ticks)
        self.quote_update_history.append(self.bar_quote_updates)

        # Update session accumulators
        self.session_cum_buy_vol += self.bar_buy_volume
        self.session_cum_sell_vol += self.bar_sell_volume

        # Reset bar accumulators
        self.bar_buy_volume = 0.0
        self.bar_sell_volume = 0.0
        self.bar_trade_count = 0
        self.bar_signed_volume = 0.0
        self.bar_quote_updates = 0

        # Need minimum history for feature computation
        if len(self.mid_history) < 60:  # need at least 60s
            return None

        # Compute features
        features = self._compute_features()

        # Normalize
        if self.norm_mean is not None and self.norm_std is not None:
            features = (features - self.norm_mean) / (self.norm_std + 1e-6)
            features = np.clip(features, -NORM_CLIP, NORM_CLIP)

        features = np.nan_to_num(features, 0.0).astype(np.float32)
        return features

    def _rolling_sum(self, buf: deque, n: int) -> float:
        """Sum of last n elements from deque."""
        arr = list(buf)
        if len(arr) < n:
            n = len(arr)
        return float(np.sum(arr[-n:]))

    def _rolling_mean(self, buf: deque, n: int) -> float:
        """Mean of last n elements from deque."""
        arr = list(buf)
        if len(arr) < n:
            n = len(arr)
        return float(np.mean(arr[-n:])) if n > 0 else 0.0

    def _rolling_std(self, buf: deque, n: int) -> float:
        """Std of last n elements from deque."""
        arr = list(buf)
        if len(arr) < n:
            n = len(arr)
        return float(np.std(arr[-n:])) if n > 1 else 0.0

    def _compute_features(self) -> np.ndarray:
        """Compute 50-dim L1 feature vector from rolling buffers."""
        features = np.zeros(N_FEATURES, dtype=np.float64)
        mid_arr = np.array(list(self.mid_history))
        buy_arr = np.array(list(self.buy_vol_history))
        sell_arr = np.array(list(self.sell_vol_history))

        # --- GROUP A: Trade-based (19 features, indices 0-18) ---

        # trade_imb at 6 windows [5, 15, 30, 60, 150, 300]s
        windows_imb = [5, 15, 30, 60, 150, 300]
        for i, w in enumerate(windows_imb):
            bv = self._rolling_sum(self.buy_vol_history, w)
            sv = self._rolling_sum(self.sell_vol_history, w)
            total = bv + sv
            features[i] = (bv - sv) / max(total, 1.0)

        # VPIN at 4 windows [30, 60, 150, 300]s
        windows_vpin = [30, 60, 150, 300]
        for i, w in enumerate(windows_vpin):
            n = min(w, len(buy_arr))
            bv = float(np.sum(buy_arr[-n:]))
            sv = float(np.sum(sell_arr[-n:]))
            total = bv + sv
            features[6 + i] = abs(bv - sv) / max(total, 1.0)

        # realized_vol at 4 windows [15, 30, 60, 150]s
        windows_rvol = [15, 30, 60, 150]
        for i, w in enumerate(windows_rvol):
            n = min(w + 1, len(mid_arr))
            if n > 2:
                rets = np.diff(mid_arr[-n:]) / (mid_arr[-n:-1] + 1e-12)
                features[10 + i] = float(np.std(rets)) if len(rets) > 1 else 0.0
            else:
                features[10 + i] = 0.0

        # returns at 4 windows [5, 15, 30, 60]s
        windows_ret = [5, 15, 30, 60]
        for i, w in enumerate(windows_ret):
            if len(mid_arr) > w and mid_arr[-(w + 1)] > 0:
                features[14 + i] = (mid_arr[-1] - mid_arr[-(w + 1)]) / (TICK_SIZE * 100)
            else:
                features[14 + i] = 0.0

        # vol_acceleration (index 18)
        vol_short = self._rolling_std(self.mid_history, 15)
        vol_long = self._rolling_std(self.mid_history, 60)
        features[18] = (vol_short / max(vol_long, 1e-10)) - 1.0

        # --- GROUP B: BBO book features (12 features, indices 19-30) ---

        features[19] = float(self.bid_size)
        features[20] = float(self.ask_size)
        total_sz = self.bid_size + self.ask_size
        features[21] = (self.bid_size - self.ask_size) / max(total_sz, 1)  # l1_imbalance
        features[22] = self.spread_ticks  # spread_ticks

        # micro_price_deviation (index 23)
        if total_sz > 0:
            micro = (self.bid_price * self.ask_size + self.ask_price * self.bid_size) / total_sz
            features[23] = (micro - self.mid_price) / TICK_SIZE
        else:
            features[23] = 0.0

        # l1_imbalance EMA at 3 windows [1, 5, 15]s -> simple rolling mean (indices 24-26)
        features[24] = self._rolling_mean(self.l1_imb_history, 1)
        features[25] = self._rolling_mean(self.l1_imb_history, 5)
        features[26] = self._rolling_mean(self.l1_imb_history, 15)

        # spread_z (index 27): z-score of spread over 300s
        spread_mean = self._rolling_mean(self.spread_history, 300)
        spread_std = self._rolling_std(self.spread_history, 300)
        features[27] = (self.spread_ticks - spread_mean) / max(spread_std, 1e-6)

        # quote_update_rate (index 28): BBO updates per second (rolling 15s)
        features[28] = self._rolling_mean(self.quote_update_history, 15)

        # bid_size_change_rate (index 29): rolling 5s
        if len(self.bid_size_history) >= 5:
            bids = list(self.bid_size_history)
            features[29] = float(np.mean(np.diff(bids[-5:])))
        else:
            features[29] = 0.0

        # ask_size_change_rate (index 30): rolling 5s
        if len(self.ask_size_history) >= 5:
            asks = list(self.ask_size_history)
            features[30] = float(np.mean(np.diff(asks[-5:])))
        else:
            features[30] = 0.0

        # --- GROUP C: Derived (19 features, indices 31-49) ---

        # mid_price returns at 4 additional windows [2, 10, 120, 300]s (indices 31-34)
        windows_mid_ret = [2, 10, 120, 300]
        for i, w in enumerate(windows_mid_ret):
            if len(mid_arr) > w and mid_arr[-(w + 1)] > 0:
                features[31 + i] = (mid_arr[-1] - mid_arr[-(w + 1)]) / (TICK_SIZE * 100)
            else:
                features[31 + i] = 0.0

        # volatility ratio at 2 pairs (15s/60s, 30s/150s) (indices 35-36)
        vol_60 = self._rolling_std(self.mid_history, 60)
        vol_150 = self._rolling_std(self.mid_history, 150)
        features[35] = vol_short / max(vol_60, 1e-10) if vol_60 > 0 else 1.0
        vol_30 = self._rolling_std(self.mid_history, 30)
        features[36] = vol_30 / max(vol_150, 1e-10) if vol_150 > 0 else 1.0

        # trade_count_rate at 3 windows [5, 15, 60]s (indices 37-39)
        features[37] = self._rolling_mean(self.trade_count_history, 5)
        features[38] = self._rolling_mean(self.trade_count_history, 15)
        features[39] = self._rolling_mean(self.trade_count_history, 60)

        # signed_volume_rate at 3 windows [5, 15, 60]s (indices 40-42)
        features[40] = self._rolling_mean(self.signed_vol_history, 5)
        features[41] = self._rolling_mean(self.signed_vol_history, 15)
        features[42] = self._rolling_mean(self.signed_vol_history, 60)

        # price_range / ATR ratio at 2 windows [30, 60]s (indices 43-44)
        for i, w in enumerate([30, 60]):
            n = min(w, len(mid_arr))
            if n > 1:
                window = mid_arr[-n:]
                price_range = float(np.max(window) - np.min(window))
                diffs = np.abs(np.diff(window))
                atr = float(np.mean(diffs)) if len(diffs) > 0 else 1e-10
                features[43 + i] = price_range / max(atr, 1e-10)
            else:
                features[43 + i] = 1.0

        # time_of_day_sin, time_of_day_cos (indices 45-46)
        now_utc = datetime.now(timezone.utc)
        minutes_since_midnight = now_utc.hour * 60 + now_utc.minute + now_utc.second / 60.0
        rth_minutes = (RTH_END_H * 60 + RTH_END_M) - (RTH_START_H * 60 + RTH_START_M)
        minutes_in_session = minutes_since_midnight - (RTH_START_H * 60 + RTH_START_M)
        session_frac = minutes_in_session / rth_minutes if rth_minutes > 0 else 0.5
        session_frac = np.clip(session_frac, 0.0, 1.0)
        features[45] = np.sin(2 * np.pi * session_frac)
        features[46] = np.cos(2 * np.pi * session_frac)

        # session_vwap_distance in ticks (index 47)
        if self.session_total_volume > 0 and self.mid_price > 0:
            vwap = self.session_volume_weighted_price / self.session_total_volume
            features[47] = (self.mid_price - vwap) / TICK_SIZE
        else:
            features[47] = 0.0

        # cumulative_trade_imbalance (index 48)
        cum_total = self.session_cum_buy_vol + self.session_cum_sell_vol
        features[48] = (self.session_cum_buy_vol - self.session_cum_sell_vol) / max(cum_total, 1.0)

        # realized_skew_15s (index 49)
        if len(mid_arr) > 15:
            rets_15 = np.diff(mid_arr[-16:]) / (mid_arr[-16:-1] + 1e-12)
            if len(rets_15) > 2:
                m = np.mean(rets_15)
                s = np.std(rets_15)
                if s > 1e-12:
                    features[49] = float(np.mean(((rets_15 - m) / s) ** 3))
                else:
                    features[49] = 0.0
            else:
                features[49] = 0.0
        else:
            features[49] = 0.0

        return features

    def reset_session(self) -> None:
        """Reset for new trading day."""
        self.mid_history.clear()
        self.buy_vol_history.clear()
        self.sell_vol_history.clear()
        self.trade_count_history.clear()
        self.signed_vol_history.clear()
        self.bid_size_history.clear()
        self.ask_size_history.clear()
        self.l1_imb_history.clear()
        self.spread_history.clear()
        self.quote_update_history.clear()
        self.session_cum_buy_vol = 0.0
        self.session_cum_sell_vol = 0.0
        self.session_volume_weighted_price = 0.0
        self.session_total_volume = 0.0
        self.bar_buy_volume = 0.0
        self.bar_sell_volume = 0.0
        self.bar_trade_count = 0
        self.bar_signed_volume = 0.0
        self.bar_quote_updates = 0
        logger.info("L1FeatureCalculator: session reset")


# ===========================================================================
# V3 Feature Calculator (49-dim, trade-only, no BBO-size dependence)
# ===========================================================================
N_FEATURES_V3 = 49

# V3 feature name list (for manifests/logging)
V3_FEATURE_NAMES = [
    # Group A: Core trade (19)
    'trade_imb_5s', 'trade_imb_15s', 'trade_imb_30s',
    'trade_imb_60s', 'trade_imb_150s', 'trade_imb_300s',
    'vpin_30s', 'vpin_60s', 'vpin_150s', 'vpin_300s',
    'realized_vol_15s', 'realized_vol_30s', 'realized_vol_60s', 'realized_vol_150s',
    'return_5s', 'return_15s', 'return_30s', 'return_60s',
    'vol_acceleration',
    # Group B: Derived trade (16)
    'return_2s', 'return_10s', 'return_120s', 'return_300s',
    'vol_ratio_15s_60s', 'vol_ratio_30s_150s',
    'trade_count_rate_5s', 'trade_count_rate_15s', 'trade_count_rate_60s',
    'signed_vol_rate_5s', 'signed_vol_rate_15s', 'signed_vol_rate_60s',
    'range_atr_ratio_30s', 'range_atr_ratio_60s',
    'time_of_day_sin', 'time_of_day_cos',
    # Group C: New features (14)
    'price_impact_15s', 'price_impact_60s',
    'imb_momentum_10s', 'imb_momentum_30s', 'imb_momentum_60s',
    'vpin_acceleration', 'signed_vol_acceleration',
    'imb_divergence', 'return_acceleration',
    'flow_price_agreement', 'imb_alignment', 'flow_exhaustion',
    # Group D: Session context (2)
    'session_vwap_distance', 'realized_skew_15s',
]
assert len(V3_FEATURE_NAMES) == N_FEATURES_V3


class L1FeatureCalculatorV3(L1FeatureCalculator):
    """
    V3 49-dim feature calculator. All features work identically in live + replay.

    Drops: 12 BBO-size features (f19-30), cumulative_trade_imbalance (f48)
    Adds:  14 new trade-only features (price_impact, momentum, exhaustion, etc.)

    No --replay flag needed. No dead feature masking.
    """

    def __init__(
        self,
        norm_mean: Optional[np.ndarray] = None,
        norm_std: Optional[np.ndarray] = None,
    ):
        super().__init__(norm_mean=norm_mean, norm_std=norm_std)

        # Additional history buffers for lagged features
        self._trade_imb_5s_hist: deque = deque(maxlen=65)
        self._trade_imb_15s_hist: deque = deque(maxlen=65)
        self._trade_imb_30s_hist: deque = deque(maxlen=65)
        self._vpin_30s_hist: deque = deque(maxlen=65)
        self._svr_5s_hist: deque = deque(maxlen=65)

    def flush_bar(self) -> Optional[np.ndarray]:
        """Flush accumulated 1s bar and compute 49-dim V3 features."""
        # Store bar data in history (same as parent)
        self.mid_history.append(self.mid_price)
        self.buy_vol_history.append(self.bar_buy_volume)
        self.sell_vol_history.append(self.bar_sell_volume)
        self.trade_count_history.append(self.bar_trade_count)
        self.signed_vol_history.append(self.bar_signed_volume)
        self.bid_size_history.append(self.bid_size)
        self.ask_size_history.append(self.ask_size)

        total = self.bid_size + self.ask_size
        imb = (self.bid_size - self.ask_size) / max(total, 1)
        self.l1_imb_history.append(imb)
        self.spread_history.append(self.spread_ticks)
        self.quote_update_history.append(self.bar_quote_updates)

        # Update session accumulators
        self.session_cum_buy_vol += self.bar_buy_volume
        self.session_cum_sell_vol += self.bar_sell_volume

        # Reset bar accumulators
        self.bar_buy_volume = 0.0
        self.bar_sell_volume = 0.0
        self.bar_trade_count = 0
        self.bar_signed_volume = 0.0
        self.bar_quote_updates = 0

        # Need minimum history for feature computation
        if len(self.mid_history) < 60:
            return None

        # Compute features
        features = self._compute_features_v3()

        # Normalize
        if self.norm_mean is not None and self.norm_std is not None:
            features = (features - self.norm_mean) / (self.norm_std + 1e-6)
            features = np.clip(features, -NORM_CLIP, NORM_CLIP)

        features = np.nan_to_num(features, 0.0).astype(np.float32)
        return features

    def _compute_features_v3(self) -> np.ndarray:
        """Compute 49-dim V3 feature vector. Trade-only + mid-price. No BBO sizes."""
        features = np.zeros(N_FEATURES_V3, dtype=np.float64)
        mid_arr = np.array(list(self.mid_history))
        buy_arr = np.array(list(self.buy_vol_history))
        sell_arr = np.array(list(self.sell_vol_history))

        # ===== GROUP A: Core trade (19 features, idx 0-18) =====

        # trade_imb at 6 windows [5, 15, 30, 60, 150, 300]s
        windows_imb = [5, 15, 30, 60, 150, 300]
        trade_imb_vals = {}
        for i, w in enumerate(windows_imb):
            bv = self._rolling_sum(self.buy_vol_history, w)
            sv = self._rolling_sum(self.sell_vol_history, w)
            total = bv + sv
            val = (bv - sv) / max(total, 1.0)
            features[i] = val
            trade_imb_vals[w] = val

        # VPIN at 4 windows [30, 60, 150, 300]s
        windows_vpin = [30, 60, 150, 300]
        vpin_vals = {}
        for i, w in enumerate(windows_vpin):
            n = min(w, len(buy_arr))
            bv = float(np.sum(buy_arr[-n:]))
            sv = float(np.sum(sell_arr[-n:]))
            total = bv + sv
            val = abs(bv - sv) / max(total, 1.0)
            features[6 + i] = val
            vpin_vals[w] = val

        # realized_vol at 4 windows [15, 30, 60, 150]s
        windows_rvol = [15, 30, 60, 150]
        rvol_vals = {}
        for i, w in enumerate(windows_rvol):
            n = min(w + 1, len(mid_arr))
            if n > 2:
                rets = np.diff(mid_arr[-n:]) / (mid_arr[-n:-1] + 1e-12)
                val = float(np.std(rets)) if len(rets) > 1 else 0.0
            else:
                val = 0.0
            features[10 + i] = val
            rvol_vals[w] = val

        # returns at 4 windows [5, 15, 30, 60]s
        windows_ret = [5, 15, 30, 60]
        ret_vals = {}
        for i, w in enumerate(windows_ret):
            if len(mid_arr) > w and mid_arr[-(w + 1)] > 0:
                val = (mid_arr[-1] - mid_arr[-(w + 1)]) / (TICK_SIZE * 100)
            else:
                val = 0.0
            features[14 + i] = val
            ret_vals[w] = val

        # vol_acceleration (index 18)
        vol_short = self._rolling_std(self.mid_history, 15)
        vol_long = self._rolling_std(self.mid_history, 60)
        features[18] = (vol_short / max(vol_long, 1e-10)) - 1.0

        # ===== GROUP B: Derived trade (16 features, idx 19-34) =====

        # returns at 4 additional windows [2, 10, 120, 300]s (indices 19-22)
        windows_mid_ret = [2, 10, 120, 300]
        for i, w in enumerate(windows_mid_ret):
            if len(mid_arr) > w and mid_arr[-(w + 1)] > 0:
                features[19 + i] = (mid_arr[-1] - mid_arr[-(w + 1)]) / (TICK_SIZE * 100)
            else:
                features[19 + i] = 0.0

        # volatility ratio at 2 pairs (indices 23-24)
        vol_60 = self._rolling_std(self.mid_history, 60)
        vol_150 = self._rolling_std(self.mid_history, 150)
        features[23] = vol_short / max(vol_60, 1e-10) if vol_60 > 0 else 1.0
        vol_30 = self._rolling_std(self.mid_history, 30)
        features[24] = vol_30 / max(vol_150, 1e-10) if vol_150 > 0 else 1.0

        # trade_count_rate at 3 windows [5, 15, 60]s (indices 25-27)
        tcr_5 = self._rolling_mean(self.trade_count_history, 5)
        tcr_15 = self._rolling_mean(self.trade_count_history, 15)
        tcr_60 = self._rolling_mean(self.trade_count_history, 60)
        features[25] = tcr_5
        features[26] = tcr_15
        features[27] = tcr_60

        # signed_volume_rate at 3 windows [5, 15, 60]s (indices 28-30)
        svr_5 = self._rolling_mean(self.signed_vol_history, 5)
        svr_15 = self._rolling_mean(self.signed_vol_history, 15)
        svr_60 = self._rolling_mean(self.signed_vol_history, 60)
        features[28] = svr_5
        features[29] = svr_15
        features[30] = svr_60

        # price_range / ATR ratio at 2 windows [30, 60]s (indices 31-32)
        for i, w in enumerate([30, 60]):
            n = min(w, len(mid_arr))
            if n > 1:
                window = mid_arr[-n:]
                price_range = float(np.max(window) - np.min(window))
                diffs = np.abs(np.diff(window))
                atr = float(np.mean(diffs)) if len(diffs) > 0 else 1e-10
                features[31 + i] = price_range / max(atr, 1e-10)
            else:
                features[31 + i] = 1.0

        # time_of_day_sin, time_of_day_cos (indices 33-34)
        now_utc = datetime.now(timezone.utc)
        minutes_since_midnight = now_utc.hour * 60 + now_utc.minute + now_utc.second / 60.0
        rth_minutes = (RTH_END_H * 60 + RTH_END_M) - (RTH_START_H * 60 + RTH_START_M)
        minutes_in_session = minutes_since_midnight - (RTH_START_H * 60 + RTH_START_M)
        session_frac = minutes_in_session / rth_minutes if rth_minutes > 0 else 0.5
        session_frac = np.clip(session_frac, 0.0, 1.0)
        features[33] = np.sin(2 * np.pi * session_frac)
        features[34] = np.cos(2 * np.pi * session_frac)

        # ===== GROUP C: New features (14, idx 35-48) =====

        # --- Store intermediates for lagged features ---
        self._trade_imb_5s_hist.append(trade_imb_vals[5])
        self._trade_imb_15s_hist.append(trade_imb_vals[15])
        self._trade_imb_30s_hist.append(trade_imb_vals[30])
        self._vpin_30s_hist.append(vpin_vals[30])
        self._svr_5s_hist.append(svr_5)

        # price_impact_15s (index 35): |return_15s| / sqrt(trade_count_rate_15s + 1)
        features[35] = abs(ret_vals[15]) / (math.sqrt(tcr_15 + 1.0))

        # price_impact_60s (index 36): |return_60s| / sqrt(trade_count_rate_60s + 1)
        features[36] = abs(ret_vals[60]) / (math.sqrt(tcr_60 + 1.0))

        # imb_momentum_10s (index 37): trade_imb_5s[now] - trade_imb_5s[now-10]
        if len(self._trade_imb_5s_hist) > 10:
            features[37] = self._trade_imb_5s_hist[-1] - self._trade_imb_5s_hist[-11]

        # imb_momentum_30s (index 38): trade_imb_15s[now] - trade_imb_15s[now-30]
        if len(self._trade_imb_15s_hist) > 30:
            features[38] = self._trade_imb_15s_hist[-1] - self._trade_imb_15s_hist[-31]

        # imb_momentum_60s (index 39): trade_imb_30s[now] - trade_imb_30s[now-60]
        if len(self._trade_imb_30s_hist) > 60:
            features[39] = self._trade_imb_30s_hist[-1] - self._trade_imb_30s_hist[-61]

        # vpin_acceleration (index 40): vpin_30s[now] - vpin_30s[now-30]
        if len(self._vpin_30s_hist) > 30:
            features[40] = self._vpin_30s_hist[-1] - self._vpin_30s_hist[-31]

        # signed_vol_acceleration (index 41): svr_5s[now] - svr_5s[now-15]
        if len(self._svr_5s_hist) > 15:
            features[41] = self._svr_5s_hist[-1] - self._svr_5s_hist[-16]

        # imb_divergence (index 42): trade_imb_5s - trade_imb_300s
        features[42] = trade_imb_vals[5] - trade_imb_vals[300]

        # return_acceleration (index 43): return_5s - return_30s
        features[43] = ret_vals[5] - ret_vals[30]

        # flow_price_agreement (index 44): sign(svr_5s) * sign(return_5s)
        features[44] = float(np.sign(svr_5) * np.sign(ret_vals[5]))

        # imb_alignment (index 45): trade_imb_5s * trade_imb_300s
        features[45] = trade_imb_vals[5] * trade_imb_vals[300]

        # flow_exhaustion (index 46): |svr_5s[t-10]| - |svr_5s[t]|
        if len(self._svr_5s_hist) > 10:
            features[46] = abs(self._svr_5s_hist[-11]) - abs(self._svr_5s_hist[-1])

        # ===== GROUP D: Session context (2, idx 47-48) =====

        # session_vwap_distance in ticks (index 47)
        if self.session_total_volume > 0 and self.mid_price > 0:
            vwap = self.session_volume_weighted_price / self.session_total_volume
            features[47] = (self.mid_price - vwap) / TICK_SIZE
        else:
            features[47] = 0.0

        # realized_skew_15s (index 48)
        if len(mid_arr) > 15:
            rets_15 = np.diff(mid_arr[-16:]) / (mid_arr[-16:-1] + 1e-12)
            if len(rets_15) > 2:
                m = np.mean(rets_15)
                s = np.std(rets_15)
                if s > 1e-12:
                    features[48] = float(np.mean(((rets_15 - m) / s) ** 3))

        return features

    def reset_session(self) -> None:
        """Reset for new trading day."""
        super().reset_session()
        self._trade_imb_5s_hist.clear()
        self._trade_imb_15s_hist.clear()
        self._trade_imb_30s_hist.clear()
        self._vpin_30s_hist.clear()
        self._svr_5s_hist.clear()
        logger.info("L1FeatureCalculatorV3: session reset (49 features)")


# ===========================================================================
# NQ Student Runner
# ===========================================================================
class NQStudentRunner:
    """
    Main trading loop: Databento live feed -> L1 features -> student inference -> IB execution.

    Modes:
      - paper: Simulates fills using FillModule (no broker connection)
      - live: Places real orders via ib_insync
    """

    def __init__(
        self,
        checkpoint_path: str,
        confidence_threshold: float = 0.5,
        live_mode: bool = False,
        ib_host: str = "127.0.0.1",
        ib_port: int = 7497,
        ib_client_id: int = 10,
        databento_key: Optional[str] = None,
        log_dir: Optional[str] = None,
    ):
        self.live_mode = live_mode
        self.confidence_threshold = confidence_threshold
        self.ib_host = ib_host
        self.ib_port = ib_port
        self.ib_client_id = ib_client_id
        self.databento_key = databento_key or os.environ.get("DATABENTO_API_KEY", "")

        # Logging
        self.log_dir = Path(log_dir) if log_dir else REPO_ROOT / "logs" / "nq_student"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Load model
        self._load_model(checkpoint_path)

        # Feature calculator
        self.feature_calc = L1FeatureCalculator(
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )

        # Safety brakes
        self.brakes = SafetyBrakeManager(
            daily_loss_limit=DAILY_LOSS_LIMIT_USD,
            drift_consecutive_threshold=10,  # 10 consecutive 1s bars
        )

        # Fill module (for paper simulation)
        self.fill_module = FillModule(
            tick_size=TICK_SIZE,
            tick_value=TICK_VALUE,
            commission_per_side=COMMISSION_PER_SIDE,
        )

        # Feature buffer for model inference (60-step)
        self.feature_buffer: deque = deque(maxlen=60)

        # Session state
        self.session_pnl_usd = 0.0
        self.session_trades: List[Dict] = []
        self.position = 0  # -1, 0, +1
        self.position_entry_price = 0.0
        self.position_entry_time = 0.0
        self.last_trade_time = 0.0
        self.n_bars_processed = 0

        # Control
        self.running = False
        self.trading_enabled = True

        # IB connection (lazy init)
        self.ib = None
        self.nq_contract = None

        # State persistence
        self.state_file = self.log_dir / "nq_state.json"
        self.events_file = self.log_dir / "nq_events.jsonl"
        self.daily_file = self.log_dir / "nq_daily.csv"

    def _load_model(self, checkpoint_path: str) -> None:
        """Load student model from checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        config = ckpt.get("config", {})
        input_dim = config.get("input_dim", N_FEATURES)
        seq_len = config.get("seq_len", 60)
        d_model = config.get("d_model", 64)

        self.model = StudentModelLRPT(
            input_dim=input_dim,
            seq_len=seq_len,
            d_model=d_model,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        # Normalization from training
        self.norm_mean = ckpt.get("norm_mean")
        self.norm_std = ckpt.get("norm_std")
        if self.norm_mean is not None:
            self.norm_mean = self.norm_mean.numpy() if torch.is_tensor(self.norm_mean) else self.norm_mean
        if self.norm_std is not None:
            self.norm_std = self.norm_std.numpy() if torch.is_tensor(self.norm_std) else self.norm_std

        n_params = sum(p.numel() for p in self.model.parameters())
        horizon = config.get("horizon", "unknown")
        val_ic = ckpt.get("val_ic", 0.0)
        logger.info(
            f"Loaded student model: {n_params:,} params, horizon={horizon}, "
            f"val_IC={val_ic:.4f}, epoch={ckpt.get('epoch', '?')}"
        )

    def _connect_ib(self) -> None:
        """Connect to IB Gateway/TWS."""
        if not self.live_mode:
            return

        try:
            from ib_insync import IB, Future
            self.ib = IB()
            self.ib.connect(self.ib_host, self.ib_port, clientId=self.ib_client_id)
            self.nq_contract = Future("NQ", exchange="CME")
            self.ib.qualifyContracts(self.nq_contract)
            logger.info(f"Connected to IB: {self.ib_host}:{self.ib_port}")
        except Exception as e:
            logger.error(f"IB connection failed: {e}")
            raise

    def _connect_databento(self):
        """Initialize Databento live feed."""
        try:
            import databento as db
            self.db_live = db.Live(key=self.databento_key)
            self.db_live.subscribe(
                dataset="GLBX.MDP3",
                schema="mbp-1",
                symbols=["NQ.c.0"],
                stype_in="continuous",
            )
            logger.info("Databento live feed subscribed: NQ.c.0 MBP-1")
            return self.db_live
        except Exception as e:
            logger.error(f"Databento connection failed: {e}")
            raise

    def _is_rth(self, now: datetime) -> bool:
        """Check if within RTH window (14:30 - 21:00 UTC)."""
        minutes = now.hour * 60 + now.minute
        rth_start = RTH_START_H * 60 + RTH_START_M
        rth_end = RTH_END_H * 60 + RTH_END_M
        return rth_start <= minutes < rth_end

    def _is_buffered_rth(self, now: datetime) -> bool:
        """Check if within buffered RTH (skip first/last 5 minutes)."""
        minutes = now.hour * 60 + now.minute
        rth_start = RTH_START_H * 60 + RTH_START_M + BUFFER_MINUTES
        rth_end = RTH_END_H * 60 + RTH_END_M - BUFFER_MINUTES
        return rth_start <= minutes < rth_end

    def _should_force_flat(self, now: datetime) -> bool:
        """Check if should force flat (5 min before RTH close)."""
        close_minutes = RTH_END_H * 60 + RTH_END_M
        current_minutes = now.hour * 60 + now.minute
        return current_minutes >= close_minutes - FORCE_FLAT_MINUTES_BEFORE_CLOSE

    def _run_inference(self, features: np.ndarray) -> Dict:
        """
        Run student model inference.

        Returns dict with action, confidence, direction_score, latency_ms.
        """
        self.feature_buffer.append(features)

        if len(self.feature_buffer) < 60:
            return {"action": 2, "confidence": 0.0, "direction_score": 0.0, "latency_ms": 0.0}

        t0 = time_mod.perf_counter()

        x = np.stack(list(self.feature_buffer))  # (60, 50)
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)  # (1, 60, 50)

        with torch.no_grad():
            output = self.model(x_tensor)

        action_logits = output["action_logits"][0]  # (3,)
        dir_logits = output["direction_logits"][0]  # (3,)
        probs = torch.softmax(action_logits, dim=-1).numpy()
        action = int(action_logits.argmax().item())
        confidence = float(probs.max())

        # Direction score = P(up) - P(down)
        dir_probs = torch.softmax(dir_logits, dim=-1).numpy()
        direction_score = float(dir_probs[2] - dir_probs[0])

        latency_ms = (time_mod.perf_counter() - t0) * 1000.0

        return {
            "action": action,
            "confidence": confidence,
            "direction_score": direction_score,
            "probs": probs,
            "dir_probs": dir_probs,
            "latency_ms": latency_ms,
        }

    def _place_order(self, side: str, reason: str = "") -> None:
        """Place market order via IB."""
        if not self.live_mode or self.ib is None:
            return

        from ib_insync import MarketOrder
        action = "BUY" if side == "buy" else "SELL"
        order = MarketOrder(action, 1)  # 1 contract
        trade = self.ib.placeOrder(self.nq_contract, order)
        logger.info(f"ORDER PLACED: {action} 1 NQ @ market ({reason})")

    def _force_flat(self, reason: str = "end_of_session") -> None:
        """Force flat any open position."""
        if self.position == 0:
            return

        side = "sell" if self.position > 0 else "buy"
        logger.info(f"FORCE FLAT: {side} to close position ({reason})")

        if self.live_mode:
            self._place_order(side, reason=f"force_flat: {reason}")

        # Paper PnL estimate
        if self.feature_calc.mid_price > 0:
            direction = 1.0 if self.position > 0 else -1.0
            pnl_points = (self.feature_calc.mid_price - self.position_entry_price) * direction
            pnl_ticks = pnl_points / TICK_SIZE - COMMISSION_RT_TICKS
            pnl_usd = pnl_ticks * TICK_VALUE
            self.session_pnl_usd += pnl_usd

            self._log_event("exit", {
                "side": side,
                "reason": reason,
                "entry_price": self.position_entry_price,
                "exit_price": self.feature_calc.mid_price,
                "pnl_ticks": pnl_ticks,
                "pnl_usd": pnl_usd,
                "session_pnl_usd": self.session_pnl_usd,
            })

            # Record for IC tracking
            if self.session_trades:
                last_trade = self.session_trades[-1]
                realized_ret = pnl_ticks  # in ticks
                self.brakes.record_trade_for_ic(
                    direction_score=last_trade.get("direction_score", 0),
                    realized_ret=realized_ret,
                )

        self.position = 0
        self.position_entry_price = 0.0

    def _execute_trade(self, action: int, inference: Dict) -> None:
        """Execute a trade decision."""
        if action == 2:
            return

        now = time_mod.time()

        # Already in position — skip
        if self.position != 0:
            return

        # Trade interval check
        if now - self.last_trade_time < MIN_TRADE_INTERVAL_S:
            return

        side = "buy" if action == 0 else "sell"
        direction = 1 if action == 0 else -1

        # Paper entry
        self.position = direction
        self.position_entry_price = self.feature_calc.mid_price
        self.position_entry_time = now
        self.last_trade_time = now

        trade_record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "side": side,
            "entry_price": self.position_entry_price,
            "confidence": inference.get("confidence", 0),
            "direction_score": inference.get("direction_score", 0),
            "spread_ticks": self.feature_calc.spread_ticks,
        }
        self.session_trades.append(trade_record)

        self._log_event("entry", trade_record)
        logger.info(
            f"ENTRY {side.upper()} @ {self.position_entry_price:.2f} "
            f"conf={inference.get('confidence', 0):.3f} "
            f"dir_score={inference.get('direction_score', 0):.4f}"
        )

        if self.live_mode:
            self._place_order(side, reason="student_signal")

    def _manage_position(self) -> None:
        """
        Manage open position: check TP/SL/time-stop.

        Uses simple tick-based TP and SL:
          - TP: +8 ticks (2 points NQ = $40)
          - SL: -6 ticks (1.5 points NQ = $30)
          - Time stop: 5 minutes
        """
        if self.position == 0:
            return

        mid = self.feature_calc.mid_price
        if mid <= 0:
            return

        direction = float(self.position)
        pnl_ticks = (mid - self.position_entry_price) * direction / TICK_SIZE
        elapsed = time_mod.time() - self.position_entry_time

        # TP: +8 ticks
        if pnl_ticks >= 8.0:
            self._force_flat("take_profit")
            return

        # SL: -6 ticks
        if pnl_ticks <= -6.0:
            self._force_flat("stop_loss")
            return

        # Time stop: 5 minutes (300s)
        if elapsed > 300.0:
            self._force_flat("time_stop")
            return

    def _on_bar(self) -> None:
        """Process one 1-second bar."""
        self.n_bars_processed += 1
        now_utc = datetime.now(timezone.utc)

        # Get features
        features = self.feature_calc.flush_bar()
        if features is None:
            return  # not enough history yet

        # Update vol brake
        if len(self.feature_calc.mid_history) > 1:
            mids = list(self.feature_calc.mid_history)
            if mids[-2] > 0:
                mid_return = (mids[-1] - mids[-2]) / mids[-2]
                self.brakes.update_vol(mid_return)

        # Run inference
        inference = self._run_inference(features)
        action = inference["action"]
        confidence = inference.get("confidence", 0)
        latency_ms = inference.get("latency_ms", 0)

        # Manage existing position
        self._manage_position()

        # Safety brake check
        allow_trade, brake_reason, threshold_boost = self.brakes.should_trade(
            session_pnl_usd=self.session_pnl_usd,
            features=features,
            latency_ms=latency_ms,
        )

        if not allow_trade:
            if brake_reason and self.n_bars_processed % 60 == 0:  # log every 60s
                logger.info(f"Brake active: {brake_reason}")
            action = 2  # force no-trade

        # Apply confidence threshold with boost from vol/IC brakes
        effective_threshold = self.confidence_threshold + threshold_boost
        if action != 2 and confidence < effective_threshold:
            action = 2

        # Buffered RTH check — no first/last 5 min
        if action != 2 and not self._is_buffered_rth(now_utc):
            action = 2

        # Force flat near close
        if self._should_force_flat(now_utc):
            self._force_flat("session_close")
            return

        # Execute trade decision
        self._execute_trade(action, inference)

        # Write state periodically
        if self.n_bars_processed % 10 == 0:
            self._write_state()

    def _log_event(self, event_type: str, data: Dict) -> None:
        """Append event to JSONL log."""
        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            **data,
        }
        try:
            with open(self.events_file, "a") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error(f"Event log failed: {e}")

    def _write_state(self) -> None:
        """Write current state to JSON file."""
        state = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "mode": "live" if self.live_mode else "paper",
            "position": self.position,
            "session_pnl_usd": self.session_pnl_usd,
            "n_trades": len(self.session_trades),
            "n_bars": self.n_bars_processed,
            "mid_price": self.feature_calc.mid_price,
            "spread_ticks": self.feature_calc.spread_ticks,
            "dd_halted": self.brakes.state.dd_halted,
            "vol_boost": self.brakes.state.vol_threshold_boost,
            "feature_buffer_fill": f"{len(self.feature_buffer)}/60",
            "trading_enabled": self.trading_enabled,
        }
        try:
            with open(self.state_file, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"State write failed: {e}")

    def _write_daily_summary(self) -> None:
        """Append daily summary to CSV."""
        now = datetime.now(timezone.utc)
        n_trades = len(self.session_trades)
        wins = sum(1 for t in self.session_trades
                    if t.get("pnl_usd", 0) > 0)

        header = "date,mode,n_trades,pnl_usd,wins,n_bars,dd_halted\n"
        row = (
            f"{now.strftime('%Y-%m-%d')},{('live' if self.live_mode else 'paper')},"
            f"{n_trades},{self.session_pnl_usd:.2f},{wins},{self.n_bars_processed},"
            f"{self.brakes.state.dd_halted}\n"
        )

        write_header = not self.daily_file.exists()
        with open(self.daily_file, "a") as f:
            if write_header:
                f.write(header)
            f.write(row)

        logger.info(
            f"DAILY SUMMARY: {n_trades} trades, "
            f"PnL=${self.session_pnl_usd:.2f}, "
            f"bars={self.n_bars_processed}"
        )

    def _daily_reset(self) -> None:
        """Reset all state for new trading day."""
        self._write_daily_summary()
        self.session_pnl_usd = 0.0
        self.session_trades.clear()
        self.position = 0
        self.position_entry_price = 0.0
        self.n_bars_processed = 0
        self.feature_calc.reset_session()
        self.feature_buffer.clear()
        self.brakes.reset_session()
        self.last_trade_time = 0.0
        logger.info("=== DAILY RESET ===")

    def run(self) -> None:
        """Main event loop."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(self.log_dir / "nq_student.log"),
            ],
        )

        logger.info("=" * 60)
        logger.info(f"NQ Student Runner starting ({'LIVE' if self.live_mode else 'PAPER'})")
        logger.info(f"Threshold: {self.confidence_threshold}")
        logger.info(f"Log dir: {self.log_dir}")
        logger.info("=" * 60)

        # Connect
        if self.live_mode:
            self._connect_ib()

        live = self._connect_databento()

        self.running = True
        last_bar_time = 0
        last_date = None

        # Signal handler for graceful shutdown
        def signal_handler(sig, frame):
            logger.info("Shutdown signal received")
            self.running = False
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        try:
            for msg in live:
                if not self.running:
                    break

                # Extract timestamp
                ts_ns = getattr(msg, "ts_event", 0)
                if ts_ns == 0:
                    continue

                ts_s = ts_ns / 1e9
                now_utc = datetime.fromtimestamp(ts_s, tz=timezone.utc)

                # Daily reset check
                current_date = now_utc.date()
                if last_date is not None and current_date != last_date:
                    self._force_flat("day_change")
                    self._daily_reset()
                last_date = current_date

                # Skip outside RTH
                if not self._is_rth(now_utc):
                    continue

                # Determine message type from Databento MBP-1
                # action field: 'T' = trade, 'A'/'B'/'C' = quote
                action_char = getattr(msg, "action", "")

                if action_char == "T":
                    # Trade message
                    price = getattr(msg, "price", 0) / PRICE_SCALE
                    size = getattr(msg, "size", 0)
                    side = getattr(msg, "side", "")
                    if price > 0 and size > 0:
                        self.feature_calc.on_trade(price, size, side)
                else:
                    # Quote update
                    bid_px = getattr(msg, "bid_px_00", getattr(msg, "levels", [{}]))
                    ask_px = getattr(msg, "ask_px_00", 0)
                    bid_sz = getattr(msg, "bid_sz_00", 0)
                    ask_sz = getattr(msg, "ask_sz_00", 0)

                    # Handle Databento MBP-1 attribute names
                    if hasattr(msg, 'levels') and msg.levels:
                        level = msg.levels[0]
                        bid_px = level.bid_px / PRICE_SCALE
                        ask_px = level.ask_px / PRICE_SCALE
                        bid_sz = level.bid_sz
                        ask_sz = level.ask_sz
                    elif hasattr(msg, 'bid_px_00'):
                        bid_px = msg.bid_px_00 / PRICE_SCALE
                        ask_px = msg.ask_px_00 / PRICE_SCALE
                        bid_sz = msg.bid_sz_00
                        ask_sz = msg.ask_sz_00
                    else:
                        continue

                    if bid_px > 0 and ask_px > 0:
                        self.feature_calc.on_quote(bid_px, ask_px, bid_sz, ask_sz)

                # 1-second bar aggregation
                bar_time = int(ts_s)  # floor to second
                if bar_time > last_bar_time and last_bar_time > 0:
                    self._on_bar()
                last_bar_time = bar_time

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt")
        except Exception as e:
            logger.error(f"Main loop error: {e}", exc_info=True)
        finally:
            # Cleanup
            self._force_flat("shutdown")
            self._write_daily_summary()
            self._write_state()

            if self.ib is not None:
                try:
                    self.ib.disconnect()
                except Exception:
                    pass

            logger.info("NQ Student Runner stopped")


# ===========================================================================
# Entry Point
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="NQ Student Live Execution")
    parser.add_argument("--checkpoint", required=True, help="Student checkpoint path")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    parser.add_argument("--live", action="store_true", help="Enable live trading (default: paper)")
    parser.add_argument("--ib-host", default="127.0.0.1", help="IB Gateway host")
    parser.add_argument("--ib-port", type=int, default=7497, help="IB Gateway port")
    parser.add_argument("--ib-client-id", type=int, default=10, help="IB client ID")
    parser.add_argument("--log-dir", default=None, help="Log directory")
    parser.add_argument("--databento-key", default=None, help="Databento API key")
    args = parser.parse_args()

    if args.live:
        print("\n" + "!" * 60)
        print("  WARNING: LIVE TRADING MODE")
        print("  Real money at risk. Press Ctrl+C to abort.")
        print("!" * 60)
        response = input("\nType 'CONFIRM' to proceed: ")
        if response.strip() != "CONFIRM":
            print("Aborted.")
            sys.exit(0)

    runner = NQStudentRunner(
        checkpoint_path=args.checkpoint,
        confidence_threshold=args.threshold,
        live_mode=args.live,
        ib_host=args.ib_host,
        ib_port=args.ib_port,
        ib_client_id=args.ib_client_id,
        databento_key=args.databento_key,
        log_dir=args.log_dir,
    )
    runner.run()


if __name__ == "__main__":
    main()
