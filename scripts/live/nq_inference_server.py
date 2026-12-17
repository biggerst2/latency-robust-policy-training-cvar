#!/usr/bin/env python3
"""
NQ L1 Inference Server -- TCP socket bridge for NinjaTrader
=============================================================

Loads 10min and 2min StudentModelLRPT, runs TradingPolicy + SafetyBrakeManager,
returns entry/exit decisions over newline-delimited JSON on localhost TCP.

Architecture:
  NT8 Strategy (C#)              This Server (Python)
  ==================              ====================
  OnMarketData -> accumulate      load 2 student models
  OnBarUpdate  -> build JSON      L1FeatureCalculator
               -> send over TCP   inference (both models)
               <- receive JSON    TradingPolicy.evaluate()
               -> execute orders  SafetyBrakeManager.should_trade()

Protocol (newline-delimited JSON):
  NT8 -> Server (per 1s bar):
    {"bid":20500.25, "ask":20500.50, "bid_sz":5, "ask_sz":3,
     "buy_vol":15, "sell_vol":12, "trade_count":27, "signed_vol":3,
     "vwap_num":553505.25, "quote_updates":8,
     "tod_secs":35400, "pos_10":0, "close_10_pnl":0, "close_2_pnl":0,
     "session_pnl":0, "date":"2026-02-22"}

  Server -> NT8 (response):
    {"enter_10":"LONG", "exit_10":false, "enter_2":null, "exit_2":false,
     "score_10":0.75, "score_2":0.30, "hold_10_rem":580,
     "trading_ok":true, "brake":"", "warmup":false, "latency_ms":3.5}

Usage:
    # Lee-Ready mode (RECOMMENDED — true train/live feature parity):
    python scripts/live/nq_inference_server.py \
        --ckpt-10m checkpoints/student_lr_10min/student_l1_best_ic.pt \
        --lee-ready --thr-10 0.3 --port 5555

    # Prodmatch mode (no calibration layer needed):
    python scripts/live/nq_inference_server.py \
        --ckpt-10m checkpoints/student_prodmatch_10min/student_l1_best_ic.pt \
        --prodmatch --port 5555

    # Legacy mode (requires feature_calibration.json):
    python scripts/live/nq_inference_server.py \
        --ckpt-10m checkpoints/student_l1_10min/student_l1_best_ic.pt \
        --ckpt-2m checkpoints/student_l1_2min/student_l1_best_ic.pt \
        --port 5555
"""
from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.student_model import StudentModelLRPT
from lrpt.production_policy import (
    TradingPolicy, Side, Position, Reject2m,
    HOLD_10, HOLD_2, THR_10, THR_2,
)

# Import L1FeatureCalculator + SafetyBrakeManager from deploy_nq_student
from scripts.live.deploy_nq_student import (
    L1FeatureCalculator, SafetyBrakeManager,
    TICK_SIZE, TICK_VALUE, N_FEATURES, NORM_CLIP,
)

log = logging.getLogger("NQServer")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5555
BUFFER_SIZE = 16384


# ===========================================================================
# Inference Server
# ===========================================================================
class NQInferenceServer:
    """
    TCP socket server for NQ L1 student inference.

    Loads 10min and 2min StudentModelLRPT. Receives aggregated 1s bar data
    from NinjaTrader. Computes 50-dim L1 features, runs dual-model inference,
    evaluates TradingPolicy (10m core + 2m sidecar), checks SafetyBrakeManager,
    and returns entry/exit decisions.

    Position reconciliation:
      - NT8 reports its actual position each bar (pos_10 field).
      - Server computes desired position from TradingPolicy.
      - Response tells NT8 what to change: enter, exit, or nothing.
      - On server restart mid-session, server syncs FROM NT8's reported state.
    """

    def __init__(
        self,
        ckpt_10m: str,
        ckpt_2m: str = "",
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        bbo_overlay: str = "",
        prodmatch: bool = False,
        lee_ready: bool = False,
        replay: bool = False,
        dump_csv: str = "",
        thr_10_override: float = 0.0,
    ):
        self.host = host
        self.port = port
        self._prodmatch = prodmatch
        self._lee_ready = lee_ready
        self._replay = replay

        # --- CSV data dump for diagnostics ---
        self._dump_csv = None
        self._dump_writer = None
        if dump_csv:
            import csv
            self._dump_csv = open(dump_csv, "w", newline="")
            raw_cols = ["bar", "bid", "ask", "bid_sz", "ask_sz", "buy_vol",
                        "sell_vol", "trade_count", "signed_vol", "quote_updates",
                        "tod_secs", "score_10", "score_2"]
            feat_cols = [f"raw_f{i}" for i in range(50)]
            norm_cols = [f"z_f{i}" for i in range(50)]
            self._dump_writer = csv.writer(self._dump_csv)
            self._dump_writer.writerow(raw_cols + feat_cols + norm_cols)
            log.info(f"CSV dump enabled: {dump_csv}")

        # --- Load models ---
        self.model_10m, self.norm_10m, self._keep_feat_10m = self._load_model(ckpt_10m, "10min")
        if ckpt_2m:
            self.model_2m, self.norm_2m, self._keep_feat_2m = self._load_model(ckpt_2m, "2min")
        else:
            # 10min-only mode: create dummy 2min model (never traded)
            self.model_2m, self.norm_2m, self._keep_feat_2m = self._load_model(ckpt_10m, "2min-dummy")
            log.info("No 2min checkpoint -- running 10min-only mode")

        # --- Feature calculator (no normalization -- done per-model) ---
        self.calc = L1FeatureCalculator(norm_mean=None, norm_std=None)

        # --- Separate feature buffers per model (different norm stats) ---
        self.fbuf_10m: deque = deque(maxlen=60)
        self.fbuf_2m: deque = deque(maxlen=60)

        # --- Threshold override ---
        if thr_10_override > 0:
            import lrpt.production_policy as _pp
            old_thr = _pp.THR_10
            _pp.THR_10 = thr_10_override
            # Also update about-to-fire margin
            _pp.ABOUT_TO_FIRE_MARGIN = 0.05
            log.info(f"Threshold override: THR_10 {old_thr} -> {thr_10_override}")

        # --- Policy and safety ---
        self.policy = TradingPolicy()
        self.brakes = SafetyBrakeManager(
            daily_loss_limit=500.0,
            drift_consecutive_threshold=99999,  # DISABLED for testing (was 10)
        )

        # --- State ---
        self.bar_count = 0
        self.session_date: Optional[str] = None
        self.synced = False  # have we synced with NT8's position?

        # Pending entry tracking — don't spam ENTER every bar
        self._pending_entry_10: Optional[str] = None  # "LONG"/"SHORT" or None
        self._pending_entry_10_bar: int = 0            # bar when entry was sent
        self._pending_entry_2: Optional[str] = None
        self._pending_entry_2_bar: int = 0
        self._exit_cooldown_until: int = 0  # no new entries until this bar

        # Z-score bias measurement: accumulate per-feature z-scores to compute
        # mean bias across the session. Used to derive mean-shift offsets.
        # Feature count for 10m model (may be < 50 if --drop-bbo)
        self._n_feat_10m = len(self._keep_feat_10m) if self._keep_feat_10m else N_FEATURES
        self._zscore_sum = np.zeros(self._n_feat_10m, dtype=np.float64)
        self._zscore_count = 0

        # --- Runtime auto-calibration ---
        # DISABLED in prodmatch mode. Prodmatch model was trained on raw
        # L1FeatureCalculator output — features should match without correction.
        # Auto-cal from 120 bars locks in transient market direction (returns,
        # imbalances) as permanent offsets, causing 99% SHORT bias.
        #
        # Only useful in LEGACY mode where L1FeatureCalculator output differs
        # from training distribution (100ms MBO-derived vs 1s native).
        self._autocal_warmup = 120
        self._autocal_raw_sum = np.zeros(N_FEATURES, dtype=np.float64)
        self._autocal_raw_sq = np.zeros(N_FEATURES, dtype=np.float64)
        self._autocal_count = 0
        self._autocal_offset = np.zeros(N_FEATURES, dtype=np.float64)
        self._autocal_active = False
        # In prodmatch/lee-ready mode: skip auto-cal entirely (frozen=True from start)
        # In legacy mode: compute auto-cal from warmup bars
        self._autocal_frozen = self._prodmatch or self._lee_ready

        # Tod offset: NT8 Times[1][0].TimeOfDay returns LOCAL time, not ET.
        # Auto-detect on first bar: if tod_secs > 50000 when bar_count < 100,
        # it's clearly not 09:30 ET (34200). Compute offset to correct.
        self._tod_offset: float = 0.0
        self._tod_offset_detected: bool = False

        # Feature calibration: L1FeatureCalculator computes at 1s resolution, but
        # the model was trained on 100ms features downsampled to 1s. These are
        # fundamentally different computations (e.g., returns 1032x larger, realized
        # vol 4-12x different, range/ATR 73-154x different). We use empirical per-
        # feature affine calibration (scale + offset) computed from validation data
        # to map L1FeatureCalculator output to the training feature distribution.
        #
        # PRODMATCH MODE: The model was trained directly on L1FeatureCalculator
        # output (prodmatch features). No affine calibration needed — features
        # already in the training distribution. Only dead feature fill required.
        #
        # Dead features (bid/ask size always 1 from NT8) are set to training norm
        # mean so they z-score to 0.
        if prodmatch:
            log.info("PRODMATCH mode: skipping affine calibration (features match training)")
            self._calibration = {
                "scale": np.ones(N_FEATURES, dtype=np.float64),
                "offset": np.zeros(N_FEATURES, dtype=np.float64),
            }
        elif lee_ready:
            log.info("LEE-READY mode: using Lee-Ready calibration (temporal resolution only)")
            self._calibration = self._load_calibration(
                cal_file="feature_calibration_lr.json"
            )
        else:
            self._calibration = self._load_calibration()
        self._dead_features = self._build_dead_mask()

        # --- BBO overlay: stored MBO-derived features for dead feature fill ---
        # Instead of zeroing dead features (bid/ask size, l1_imb, micro_price,
        # quote_update_rate, etc.), fill them with real values from stored MBO
        # data. These features are already in training distribution (no
        # calibration needed). Matched by tod_secs (RTH start = 34200).
        self._bbo_overlay = None       # (N, 50) numpy array or None
        self._bbo_overlay_indices = []  # which feature indices to overlay
        RTH_START_SECS = 9 * 3600 + 30 * 60  # 34200
        if bbo_overlay:
            bbo_path = Path(bbo_overlay)
            if bbo_path.exists():
                bbo_data = torch.load(str(bbo_path), map_location="cpu", weights_only=False)
                self._bbo_overlay = bbo_data["features"].numpy()  # (N, 50)
                self._bbo_rth_start = RTH_START_SECS
                # Overlay ALL features that are currently dead
                # These stored values are in raw training distribution (pre-normalization)
                # They bypass calibration entirely — go straight to normalization
                self._bbo_overlay_indices = [
                    19, 20, 21, 23, 24, 25, 26,  # bid/ask size, l1_imb, micro_price, imb_emas
                    28, 29, 30,                    # quote_update_rate, size_change_rates
                    48,                            # cumulative_trade_imbalance
                ]
                log.info(f"BBO overlay loaded: {bbo_path.name}, {self._bbo_overlay.shape[0]} bars")
                log.info(f"  Overlay indices: {self._bbo_overlay_indices}")
                log.info(f"  Features revived: {len(self._bbo_overlay_indices)}/11 dead -> alive")
                log.info(f"  Dead mask unchanged -- overlay overrides dead fill per-bar")
            else:
                log.warning(f"BBO overlay file not found: {bbo_path}")

        # Decision log (last 100 bars for diagnostics)
        self._recent_decisions: deque = deque(maxlen=100)

        # Score distribution tracker (for SHORT bias diagnosis)
        self._score_10_history: List[float] = []
        self._score_2_history: List[float] = []

        log.info(f"Server initialized: {host}:{port}")

    # -------------------------------------------------------------------
    # Model loading
    # -------------------------------------------------------------------
    def _load_model(self, path: str, name: str):
        """Load StudentModelLRPT checkpoint and normalization stats."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})

        model = StudentModelLRPT(
            input_dim=cfg.get("input_dim", 50),
            seq_len=cfg.get("seq_len", 60),
            d_model=cfg.get("d_model", 64),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        norm_mean = ckpt["norm_mean"]
        norm_std = ckpt["norm_std"]
        if torch.is_tensor(norm_mean):
            norm_mean = norm_mean.numpy()
        if torch.is_tensor(norm_std):
            norm_std = norm_std.numpy()

        # Feature subsetting (e.g., --drop-bbo removes f19-f30)
        keep_features = ckpt.get("keep_features", None)

        n_params = sum(p.numel() for p in model.parameters())
        val_ic = ckpt.get("val_ic", 0.0)
        input_dim = cfg.get("input_dim", 50)
        log.info(
            f"Loaded {name}: {n_params:,} params, input_dim={input_dim}, "
            f"val_IC={val_ic:.4f}, epoch={ckpt.get('epoch', '?')}"
        )
        if keep_features:
            log.info(f"  Feature subset: {len(keep_features)}/50 features "
                     f"(dropped: {sorted(set(range(50)) - set(keep_features))})")
        return model, {"mean": norm_mean, "std": norm_std}, keep_features

    # -------------------------------------------------------------------
    # Feature Calibration (L1FeatureCalculator → Training space)
    # -------------------------------------------------------------------
    def _load_calibration(self, cal_file: str = "feature_calibration.json") -> dict:
        """
        Load empirical per-feature affine calibration.

        The calibration maps L1FeatureCalculator output (1s native computation) to
        the training feature distribution (100ms computation downsampled to 1s).

        For each feature: calibrated = scale * raw + offset

        Two calibration files:
          - feature_calibration.json: exchange-assigned training target
          - feature_calibration_lr.json: Lee-Ready training target
            (trade features adjusted for LR parity, non-trade features same)
        """
        cal_path = Path(__file__).parent / cal_file
        if not cal_path.exists():
            log.warning(f"Calibration file not found: {cal_path}")
            log.warning("Using identity calibration (scale=1, offset=0)")
            return {
                "scale": np.ones(N_FEATURES, dtype=np.float64),
                "offset": np.zeros(N_FEATURES, dtype=np.float64),
            }

        import json as _json
        with open(cal_path) as f:
            cal = _json.load(f)

        scale = np.array([cal[str(i)]["scale"] for i in range(N_FEATURES)],
                         dtype=np.float64)
        offset = np.array([cal[str(i)]["offset"] for i in range(N_FEATURES)],
                          dtype=np.float64)

        # Log significant corrections
        sig = [(i, cal[str(i)]["name"], scale[i], offset[i])
               for i in range(N_FEATURES) if abs(scale[i] - 1.0) > 0.1]
        log.info(f"Feature calibration loaded: {len(sig)} features with scale != 1.0")
        for idx, name, s, o in sig:
            log.info(f"  [{idx:2d}] {name:30s} scale={s:.4f} offset={o:+.6f}")

        return {"scale": scale, "offset": offset}

    def _build_dead_mask(self) -> np.ndarray:
        """
        Build mask of dead features — features NT8 cannot provide meaningfully.

        Dead features are set to training norm mean (z-score → 0) after calibration.

        Modes:
          - LEGACY (exchange-assigned training): f46 + f48 dead
          - LEE-READY (LR training): only f46 dead
          - PRODMATCH: only f46 dead
          - REPLAY (any mode + --replay): adds f19-f30 (BBO-dependent features)
            Market Replay strips L1 depth (bid_sz=ask_sz=1 always).
            The model still works on the remaining 38 features — the core
            signal (trade_imb, VPIN, returns, realized_vol) is all alive.
        """
        dead = np.zeros(N_FEATURES, dtype=bool)

        # f46 (tod_cos) — always dead: time-of-day encoding mismatch.
        dead[46] = True

        if not self._lee_ready and not self._prodmatch:
            # LEGACY mode: f48 (cum_trade_imb) drifts due to classification mismatch.
            dead[48] = True

        if self._replay:
            # Market Replay: Tick Replay strips BBO depth (bid_sz=ask_sz=1).
            # f19-f30: bid_size, ask_size, l1_imbalance, spread_ticks,
            # micro_price_deviation, l1_imbalance_ema_{1s,5s,15s}, spread_z,
            # quote_update_rate, bid_size_change_rate, ask_size_change_rate
            for i in range(19, 31):
                dead[i] = True

        dead_indices = [i for i in range(N_FEATURES) if dead[i]]
        mode = "LEE-READY" if self._lee_ready else ("PRODMATCH" if self._prodmatch else "LEGACY")
        if self._replay:
            mode += "+REPLAY"
        log.info(f"Dead features ({mode} mode): {dead_indices} ({sum(dead)}/50)")
        return dead

    def _apply_calibration(self, features: np.ndarray, norm: dict) -> np.ndarray:
        """Apply calibration: map L1FeatureCalculator output to training space.

        In prodmatch mode: features are already in training distribution, only
        dead feature fill and BBO overlay are applied (affine is identity).

        In legacy mode: full affine calibration (scale + offset) is applied first.

        Args:
            features: raw features from L1FeatureCalculator (50,)
            norm: model-specific norm dict with 'mean' and 'std' for dead feature fill
        """
        calibrated = features.copy()

        # Step 1: Affine transform (identity in prodmatch mode)
        if not self._prodmatch:
            calibrated = calibrated * self._calibration["scale"] + self._calibration["offset"]

        # Step 1.5: Runtime auto-calibration offset
        # Shifts live feature means to match training means. Computed during
        # warmup from first N bars. Fixes systematic biases like realized_vol
        # being 4.6x larger from NT8 vs MBO training data.
        if self._autocal_active:
            calibrated += self._autocal_offset

        # One-time verification log
        if not hasattr(self, '_cal_verify_done'):
            self._cal_verify_done = True
            mode = ("PRODMATCH (identity)" if self._prodmatch
                    else "LEE-READY (LR calibration)" if self._lee_ready
                    else "LEGACY (affine)")
            log.info(f"[CAL] Mode: {mode}")
            log.info(f"[CAL] Raw feat[0:10]: {features[:10].tolist()}")
            log.info(f"[CAL] After cal[0:10]: {calibrated[:10].tolist()}")

        # Step 2: Dead features -> training mean (so they z-score to 0)
        # For models with feature subsetting (keep_features), norm is subset-sized
        # and can't index into 50-dim dead mask. Dead masking is also unnecessary:
        # dropped features won't reach the model, and kept features (like f46) are
        # properly overridden by tod_secs downstream.
        if self._keep_feat_10m is None:
            calibrated[self._dead_features] = norm["mean"][self._dead_features]

        # Step 3: BBO overlay -- replace dead features with stored MBO values
        # These are already in training distribution (no calibration needed).
        # Overlay OVERRIDES dead fill for bars where stored data is available.
        # For bars outside stored range (warmup), dead fill (z=0) remains.
        if self._bbo_overlay is not None and hasattr(self, '_current_tod_secs'):
            bar_idx = int(self._current_tod_secs) - self._bbo_rth_start
            if 0 <= bar_idx < self._bbo_overlay.shape[0]:
                for fidx in self._bbo_overlay_indices:
                    calibrated[fidx] = self._bbo_overlay[bar_idx, fidx]

        return calibrated

    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------
    def _normalize(self, features: np.ndarray, norm: dict) -> np.ndarray:
        """Normalize raw features with model-specific mean/std."""
        f = (features - norm["mean"]) / (norm["std"] + 1e-6)
        f = np.clip(f, -NORM_CLIP, NORM_CLIP)
        return np.nan_to_num(f, 0.0).astype(np.float32)

    def _run_inference(self, model, fbuf: deque) -> float:
        """
        Run model inference on feature buffer.
        Returns direction_score = P(up) - P(down) in [-1, +1].
        """
        if len(fbuf) < 60:
            return 0.0

        x = np.stack(list(fbuf))  # (60, n_features)
        x_t = torch.from_numpy(x).float().unsqueeze(0)  # (1, 60, n_features)

        with torch.no_grad():
            out = model(x_t)

        dir_logits = out["direction_logits"][0]  # (3,) [down, range, up]
        dir_probs = F.softmax(dir_logits, dim=-1).numpy()
        return float(dir_probs[2] - dir_probs[0])  # P(up) - P(down)

    def _desired_pos_10(self) -> int:
        """Get desired 10m position from policy: +1, -1, or 0."""
        p = self.policy.core_position
        if p is None:
            return 0
        return 1 if p.side == Side.LONG else -1

    def _desired_pos_2(self) -> int:
        """Get desired 2m position from policy: +1, -1, or 0."""
        p = self.policy.sidecar_position
        if p is None:
            return 0
        return 1 if p.side == Side.LONG else -1

    # -------------------------------------------------------------------
    # Main per-bar processing
    # -------------------------------------------------------------------
    def process_bar(self, msg: dict) -> dict:
        """
        Process one 1s bar from NT8. Returns response dict.

        This is the core logic:
          1. Session reset on new date
          2. Handle pending close events from NT8
          3. Update L1FeatureCalculator from aggregated bar data
          4. Compute features
          5. Run dual-model inference
          6. Safety brake check
          7. TradingPolicy evaluation
          8. Reconcile desired vs actual position -> entry/exit commands
        """
        t0 = time.perf_counter()

        # --- 1. Session management ---
        date_str = msg.get("date", "")
        if date_str and date_str != self.session_date:
            if self.session_date is not None:
                # End-of-day report for previous session
                report = self.policy.get_daily_report()
                log.info(f"Session end report: {json.dumps(report, default=str)}")
            self.session_date = date_str
            self.bar_count = 0
            self.synced = False
            self._pending_entry_10 = None
            self._pending_entry_2 = None
            self._exit_cooldown_until = 0
            self._score_10_history = []
            self._score_2_history = []
            self.policy.on_session_start()
            self.brakes.reset_session()
            self.calc.reset_session()
            self.fbuf_10m.clear()
            self.fbuf_2m.clear()
            log.info(f"New session: {date_str}")

        self.bar_count += 1

        # --- 1b. Tod timezone correction ---
        # NT8 Times[1][0].TimeOfDay returns LOCAL time, not exchange time (ET).
        # Auto-detect: if early in session and tod_secs >> 34200 (09:30 ET),
        # compute the offset. E.g., CET = ET + 6h, tod=55800 for 09:30 ET bar.
        raw_tod = msg.get("tod_secs", 0.0)
        if not self._tod_offset_detected and self.bar_count <= 5 and raw_tod > 0:
            RTH_START = 34200.0  # 09:30 ET
            if raw_tod > 50000:
                # First bar should be near RTH start. Offset = raw - expected.
                self._tod_offset = raw_tod - RTH_START
                log.info(
                    f"[TOD] Auto-detected timezone offset: {self._tod_offset:.0f}s "
                    f"({self._tod_offset/3600:.1f}h). "
                    f"raw_tod={raw_tod:.0f} -> corrected={raw_tod - self._tod_offset:.0f}")
            self._tod_offset_detected = True
        if self._tod_offset != 0 and raw_tod > 0:
            msg["tod_secs"] = (raw_tod - self._tod_offset) % 86400

        # --- 2. Handle pending close events from NT8 ---
        close_10_pnl = msg.get("close_10_pnl", 0.0)
        close_2_pnl = msg.get("close_2_pnl", 0.0)

        if close_10_pnl != 0.0:
            self.policy.on_trade_closed("10min", close_10_pnl)
            # Sync: NT8 closed the position, clear policy state
            self.policy.core_position = None
            self._pending_entry_10 = None
            self._exit_cooldown_until = self.bar_count + HOLD_10  # match backtest hold period
            log.info(f"10m closed by NT8: PnL={close_10_pnl:+.1f}t")

        if close_2_pnl != 0.0:
            self.policy.on_trade_closed("2min", close_2_pnl)
            self.policy.sidecar_position = None
            self._pending_entry_2 = None
            log.info(f"2m closed by NT8: PnL={close_2_pnl:+.1f}t")

        # --- 2b. Track pending entries ---
        actual_10 = msg.get("pos_10", 0)
        actual_2 = msg.get("pos_2", 0)

        # If pending entry was filled by NT8, clear pending flag
        if self._pending_entry_10 and actual_10 != 0:
            log.info(f"10m entry confirmed by NT8: pos={actual_10}")
            self._pending_entry_10 = None
        # If pending entry timed out (10 bars with no fill), clear and retry
        if self._pending_entry_10 and (self.bar_count - self._pending_entry_10_bar) > 10:
            log.warning(f"10m entry timed out after 10 bars, clearing")
            self._pending_entry_10 = None
            self.policy.core_position = None  # clear phantom position

        if self._pending_entry_2 and actual_2 != 0:
            self._pending_entry_2 = None
        if self._pending_entry_2 and (self.bar_count - self._pending_entry_2_bar) > 10:
            self._pending_entry_2 = None
            self.policy.sidecar_position = None

        # --- 3. Update feature calculator from aggregated bar ---
        bid = msg.get("bid", 0.0)
        ask = msg.get("ask", 0.0)

        if bid <= 0 or ask <= 0:
            return self._warmup_response(0.0)

        # Set bar state directly (replaces on_trade/on_quote per-tick calls)
        self.calc.bid_price = bid
        self.calc.ask_price = ask
        self.calc.bid_size = int(msg.get("bid_sz", 1))
        self.calc.ask_size = int(msg.get("ask_sz", 1))
        self.calc.mid_price = (bid + ask) / 2.0
        self.calc.spread_ticks = (ask - bid) / TICK_SIZE
        self.calc.bar_buy_volume = msg.get("buy_vol", 0.0)
        self.calc.bar_sell_volume = msg.get("sell_vol", 0.0)
        self.calc.bar_trade_count = int(msg.get("trade_count", 0))
        self.calc.bar_signed_volume = msg.get("signed_vol", 0.0)
        self.calc.bar_quote_updates = int(msg.get("quote_updates", 0))

        # VWAP accumulators (normally updated per-tick in on_trade)
        vwap_num = msg.get("vwap_num", 0.0)
        bar_total_vol = msg.get("buy_vol", 0.0) + msg.get("sell_vol", 0.0)
        self.calc.session_volume_weighted_price += vwap_num
        self.calc.session_total_volume += bar_total_vol

        # --- 4. Compute features ---
        features = self.calc.flush_bar()  # (50,) or None
        if features is None:
            return self._warmup_response(0.0)

        # --- 4a. Runtime auto-calibration accumulation ---
        # SKIP in prodmatch mode (frozen=True from init). Only runs in legacy mode
        # where L1FeatureCalculator output has systematic scale differences vs training.
        if not self._autocal_frozen:
            self._autocal_raw_sum += features
            self._autocal_raw_sq += features ** 2
            self._autocal_count += 1

            if self._autocal_count >= self._autocal_warmup:
                live_mean = self._autocal_raw_sum / self._autocal_count
                train_mean = self.norm_10m["mean"].copy()

                # Offset: shift live features to match training mean
                self._autocal_offset = train_mean - live_mean

                # Zero out dead features (overwritten to train_mean anyway)
                self._autocal_offset[self._dead_features] = 0.0
                # Zero out tod features (overwritten from replay timestamp)
                self._autocal_offset[45] = 0.0
                self._autocal_offset[46] = 0.0

                self._autocal_active = True
                self._autocal_frozen = True

                # Log per-feature corrections
                log.info(f"[AUTOCAL] Computed from {self._autocal_count} bars:")
                big_shifts = []
                for i in range(N_FEATURES):
                    if self._dead_features[i] or i in (45, 46):
                        continue
                    train_std_i = self.norm_10m["std"][i] + 1e-12
                    z_shift = self._autocal_offset[i] / train_std_i
                    if abs(z_shift) > 0.3:
                        big_shifts.append((i, z_shift, live_mean[i], train_mean[i]))
                        log.info(
                            f"  f{i:02d}: live_mean={live_mean[i]:+.8f} "
                            f"train_mean={train_mean[i]:+.8f} "
                            f"offset={self._autocal_offset[i]:+.8f} "
                            f"(z_shift={z_shift:+.2f})"
                        )
                if big_shifts:
                    log.info(
                        f"[AUTOCAL] {len(big_shifts)} features with |z_shift|>0.3: "
                        + " ".join(f"f{i}={z:+.2f}" for i, z, _, _ in big_shifts)
                    )
                else:
                    log.info("[AUTOCAL] All features within 0.3 z-shift -- good alignment")

        # --- 4b. Empirical calibration + training normalization ---
        # L1FeatureCalculator computes features at 1s resolution, but the model
        # was trained on 100ms features downsampled to 1s. The affine calibration
        # maps L1FeatureCalculator output to the training feature distribution.
        # Dead features (NT8 can't provide) are set to training mean (z=0).
        # BBO overlay (if loaded) fills dead features with stored MBO values.
        self._current_tod_secs = msg.get("tod_secs", 0.0)
        cal_10 = self._apply_calibration(features, self.norm_10m)
        cal_2 = self._apply_calibration(features, self.norm_2m)

        # Fix time_of_day features AFTER calibration: use replay timestamp,
        # not wall-clock. Must be after calibration because sin/cos values are
        # already in training domain [-1, +1] — applying scale=221.8 would
        # produce z-scores of +100 and clip to +10 permanently.
        # NOTE: Skip override for dead features UNLESS model uses feature
        # subsetting (keep_features) -- subset models skip dead masking so
        # tod override is the only way to set correct values.
        tod_secs = msg.get("tod_secs", 0.0)
        if tod_secs > 0:
            rth_start_et = 9 * 3600 + 30 * 60  # 9:30 AM ET = 34200s
            rth_end_et = 16 * 3600              # 4:00 PM ET = 57600s
            rth_duration = rth_end_et - rth_start_et
            session_frac = np.clip(
                (tod_secs - rth_start_et) / rth_duration, 0.0, 1.0
            )
            has_subset = self._keep_feat_10m is not None
            if has_subset or not self._dead_features[45]:
                cal_10[45] = np.sin(2 * np.pi * session_frac)
                cal_2[45] = np.sin(2 * np.pi * session_frac)
            if has_subset or not self._dead_features[46]:
                cal_10[46] = np.cos(2 * np.pi * session_frac)
                cal_2[46] = np.cos(2 * np.pi * session_frac)

        # --- 4b3. Feature subsetting (--drop-bbo models) ---
        # If model was trained on a feature subset, select those features
        # BEFORE normalization (norm stats are already subset-aligned).
        if self._keep_feat_10m is not None:
            cal_10 = cal_10[self._keep_feat_10m]
        if self._keep_feat_2m is not None:
            cal_2 = cal_2[self._keep_feat_2m]

        feat_10 = self._normalize(cal_10, self.norm_10m)
        feat_2 = self._normalize(cal_2, self.norm_2m)
        self.fbuf_10m.append(feat_10)
        self.fbuf_2m.append(feat_2)

        # --- 4b2. CSV dump for diagnostics ---
        if self._dump_writer is not None:
            raw_row = [
                self.bar_count, bid, ask,
                msg.get("bid_sz", 0), msg.get("ask_sz", 0),
                msg.get("buy_vol", 0), msg.get("sell_vol", 0),
                msg.get("trade_count", 0), msg.get("signed_vol", 0),
                msg.get("quote_updates", 0), msg.get("tod_secs", 0),
                0.0, 0.0,  # scores filled later
            ]
            feat_row = [float(features[i]) for i in range(50)]
            norm_row = [float(feat_10[i]) for i in range(len(feat_10))]
            self._dump_csv_pending = raw_row + feat_row + norm_row

        # --- 4c. Z-score bias measurement ---
        # Accumulate per-feature z-scores to measure mean bias.
        # At session end, mean_z[i] tells us the systematic offset for each
        # feature. A mean_z of +3 means the calibrated value is 3*std above
        # training mean — we need to subtract 3*std from the calibrated value.
        self._zscore_sum += feat_10
        self._zscore_count += 1
        if self._zscore_count in (300, 1000, 5000, 10000, 20000):
            mean_z = self._zscore_sum / self._zscore_count
            nf = len(mean_z)
            # Log in chunks of 10
            for start in range(0, nf, 10):
                end = min(start + 10, nf)
                log.info(
                    f"[ZBIAS n={self._zscore_count}] feat[{start}:{end}] mean_z: "
                    + " ".join(f"{mean_z[i]:+.3f}" for i in range(start, end)))
            # Flag features with |mean_z| > 1 as significantly biased
            biased = [(i, mean_z[i]) for i in range(nf) if abs(mean_z[i]) > 1.0]
            if biased:
                log.info(
                    f"[ZBIAS n={self._zscore_count}] BIASED |mean_z|>1: "
                    + " ".join(f"f{i}={z:+.2f}" for i, z in biased))

        # --- 5. Inference ---
        score_10m = self._run_inference(self.model_10m, self.fbuf_10m)
        score_2m = self._run_inference(self.model_2m, self.fbuf_2m)

        # Flush CSV row with scores
        if self._dump_writer is not None and hasattr(self, '_dump_csv_pending'):
            self._dump_csv_pending[11] = score_10m
            self._dump_csv_pending[12] = score_2m
            self._dump_writer.writerow(self._dump_csv_pending)
            if self.bar_count % 100 == 0:
                self._dump_csv.flush()

        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Diagnostic: log raw NT8 data + features + scores
        # Frequent early on to debug, then periodic
        do_diag = (
            self.bar_count <= 5           # first 5 bars of raw data
            or self.bar_count in (61, 62, 120, 200, 300, 500, 1000)
            or (self.bar_count <= 300 and self.bar_count % 30 == 0)  # every 30s for first 5 min
        )
        if do_diag:
            n_clipped = int(np.sum(np.abs(feat_10) >= NORM_CLIP - 0.01))
            log.info(
                f"[DIAG bar={self.bar_count}] NT8 raw: "
                f"bid={bid:.2f} ask={ask:.2f} bid_sz={msg.get('bid_sz',0)} "
                f"ask_sz={msg.get('ask_sz',0)} buy_vol={msg.get('buy_vol',0)} "
                f"sell_vol={msg.get('sell_vol',0)} trade_count={msg.get('trade_count',0)} "
                f"signed_vol={msg.get('signed_vol',0)} quote_upd={msg.get('quote_updates',0)} "
                f"tod={msg.get('tod_secs',0):.0f}"
            )
            log.info(
                f"[DIAG bar={self.bar_count}] Raw feat[0:10]: "
                + " ".join(f"{features[i]:+.6f}" for i in range(10))
            )
            log.info(
                f"[DIAG bar={self.bar_count}] Raw feat[10:20]: "
                + " ".join(f"{features[i]:+.6f}" for i in range(10, 20))
            )
            log.info(
                f"[DIAG bar={self.bar_count}] Cal feat[0:10]: "
                + " ".join(f"{cal_10[i]:+.6f}" for i in range(10))
            )
            log.info(
                f"[DIAG bar={self.bar_count}] Cal feat[10:20]: "
                + " ".join(f"{cal_10[i]:+.6f}" for i in range(10, 20))
            )
            log.info(
                f"[DIAG bar={self.bar_count}] Norm feat[0:10]: "
                + " ".join(f"{feat_10[i]:+.4f}" for i in range(10))
            )
            # Full z-score dump to find bias sources
            nf = len(feat_10)
            for start in range(10, nf, 10):
                end = min(start + 10, nf)
                log.info(
                    f"[DIAG bar={self.bar_count}] Norm feat[{start}:{end}]: "
                    + " ".join(f"{feat_10[i]:+.4f}" for i in range(start, end))
                )
            # Flag features with |z| > 3
            biased = [(i, feat_10[i]) for i in range(nf) if abs(feat_10[i]) > 3.0]
            if biased:
                log.info(
                    f"[DIAG bar={self.bar_count}] BIASED |z|>3: "
                    + " ".join(f"f{i}={z:+.1f}" for i, z in biased)
                )
            log.info(
                f"[DIAG bar={self.bar_count}] score_10={score_10m:+.4f} "
                f"score_2={score_2m:+.4f} | clipped={n_clipped}/50 | "
                f"fbuf={len(self.fbuf_10m)}/60"
            )

        # Still warming up model buffer or auto-calibration?
        if len(self.fbuf_10m) < 60:
            return self._warmup_response(latency_ms, score_10m, score_2m)
        if not self._autocal_frozen:
            return self._warmup_response(latency_ms, score_10m, score_2m)

        # --- Sync with NT8 on first non-warmup bar ---
        if not self.synced:
            self._sync_with_nt8(msg)
            self.synced = True

        # --- 6. Vol brake update ---
        if len(self.calc.mid_history) > 1:
            mids = list(self.calc.mid_history)
            if mids[-2] > 0:
                self.brakes.update_vol((mids[-1] - mids[-2]) / mids[-2])

        # --- Safety brakes ---
        session_pnl_usd = msg.get("session_pnl", 0.0)
        allow_trade, brake_reason, boost = self.brakes.should_trade(
            session_pnl_usd=session_pnl_usd,
            features=features,
            latency_ms=latency_ms,
            bar_idx=self.bar_count,
        )

        # --- 7. Policy evaluation ---
        # NOTE on rollover: when hold expires and score is still qualifying,
        # _evaluate_core clears the old position AND creates a new one in the
        # same call. Reconcile sees desired=actual → no exit. The position
        # effectively stays open. This is INTENTIONAL — it's equivalent to
        # the Python backtest's immediate re-entry and keeps exposure during
        # sustained moves. Do NOT force-exit on hold expiry.

        # Snapshot desired position BEFORE evaluate
        old_desired_10 = self._desired_pos_10()
        old_desired_2 = self._desired_pos_2()

        tod_secs = msg.get("tod_secs", 0.0)
        decision = self.policy.evaluate(
            bar_idx=self.bar_count,
            score_10m=score_10m,
            score_2m=score_2m,
            ts=msg.get("ts", 0.0),
            time_of_day_secs=tod_secs,
            is_blackout=False,
        )

        # Desired position AFTER evaluate
        new_desired_10 = self._desired_pos_10()
        new_desired_2 = self._desired_pos_2()

        # --- 8. Reconcile desired vs NT8 actual ---
        actual_10 = msg.get("pos_10", 0)
        actual_2 = msg.get("pos_2", 0)

        enter_10, exit_10 = self._reconcile(
            desired=new_desired_10, actual=actual_10, name="10m"
        )
        enter_2, exit_2 = self._reconcile(
            desired=new_desired_2, actual=actual_2, name="2m"
        )

        # Suppress entries if pending entry already sent (prevent spam)
        if enter_10 and self._pending_entry_10:
            enter_10 = None  # already sent, waiting for fill
        if enter_2 and self._pending_entry_2:
            enter_2 = None

        # Suppress entries during exit cooldown + clear phantom positions.
        # Bug: policy.evaluate() runs every bar including during cooldown.
        # If score crosses threshold during cooldown, policy creates a
        # phantom core_position. When cooldown expires, reconcile enters
        # using the stale phantom — even if current score is 0.005.
        # Fix: wipe any position created during cooldown immediately.
        # Cooldown is ONLY set after stop-loss exits (NT8 close_10_pnl),
        # NOT after hold expiry (rollover is fine — keeps exposure).
        if self.bar_count < self._exit_cooldown_until:
            enter_10 = None
            enter_2 = None
            if self.policy.core_position is not None:
                self.policy.core_position = None

        # Flatten 2m if policy says so
        flatten_2m = (decision.reject_2_reason == Reject2m.FLATTENED_OPPOSITE)
        if flatten_2m and actual_2 != 0:
            exit_2 = True
            enter_2 = None

        # Override entries if brakes engaged — also clear phantom positions
        if not allow_trade:
            if enter_10:
                self.policy.core_position = None
            if enter_2:
                self.policy.sidecar_position = None
            enter_10 = None
            enter_2 = None

        # Track pending entries (AFTER all gates)
        if enter_10:
            self._pending_entry_10 = enter_10
            self._pending_entry_10_bar = self.bar_count
        if enter_2:
            self._pending_entry_2 = enter_2
            self._pending_entry_2_bar = self.bar_count

        # Build response
        response = {
            "enter_10": enter_10,
            "exit_10": exit_10,
            "enter_2": enter_2,
            "exit_2": exit_2,
            "flatten_2m": flatten_2m,
            "score_10": round(score_10m, 4),
            "score_2": round(score_2m, 4),
            "hold_10_rem": (
                self.policy.core_position.hold_until - self.bar_count
                if self.policy.core_position else 0
            ),
            "hold_2_rem": (
                self.policy.sidecar_position.hold_until - self.bar_count
                if self.policy.sidecar_position else 0
            ),
            "trading_ok": allow_trade,
            "brake": brake_reason[:80] if brake_reason else "",
            "boost": round(boost, 2),
            "warmup": False,
            "latency_ms": round(latency_ms, 1),
            "bar": self.bar_count,
            "reject_2": decision.reject_2_reason.name,
        }

        # Log significant events
        if enter_10:
            log.info(
                f">> ENTER 10m {enter_10} | score={score_10m:+.3f} "
                f"| bar={self.bar_count}"
            )
        if exit_10:
            log.info(f">> EXIT 10m | bar={self.bar_count}")
        if enter_2:
            log.info(
                f">> ENTER 2m {enter_2} | score={score_2m:+.3f} "
                f"| bar={self.bar_count}"
            )
        if exit_2:
            reason = "flatten" if flatten_2m else "hold_expired"
            log.info(f">> EXIT 2m ({reason}) | bar={self.bar_count}")

        # Track scores for distribution analysis
        self._score_10_history.append(score_10m)
        self._score_2_history.append(score_2m)

        # Periodic status log (every 60 bars = 1 minute)
        if self.bar_count % 60 == 0:
            status = self.policy.get_status()
            log.info(
                f"[bar {self.bar_count}] "
                f"score_10={score_10m:+.3f} score_2={score_2m:+.3f} "
                f"pos_10={actual_10} pos_2={actual_2} "
                f"pnl=${session_pnl_usd:.0f} "
                f"2m_trades={status.get('sidecar_trades_today', 0)} "
                f"brakes={'OK' if allow_trade else brake_reason[:30]} "
                f"latency={latency_ms:.1f}ms"
            )

        # Score distribution histogram (every 300 bars = 5 minutes)
        if self.bar_count % 300 == 0 and len(self._score_10_history) > 10:
            s10 = np.array(self._score_10_history)
            s2 = np.array(self._score_2_history)
            pct_pos_10 = float(np.mean(s10 > 0) * 100)
            pct_neg_10 = float(np.mean(s10 < 0) * 100)
            pct_above_thr = float(np.mean(np.abs(s10) > THR_10) * 100)
            log.info(
                f"[SCORE DIST bar={self.bar_count}] "
                f"10m: mean={np.mean(s10):+.3f} std={np.std(s10):.3f} "
                f"min={np.min(s10):+.3f} max={np.max(s10):+.3f} "
                f"| pos={pct_pos_10:.0f}% neg={pct_neg_10:.0f}% "
                f"|score|>{THR_10}={pct_above_thr:.0f}%"
            )
            log.info(
                f"[SCORE DIST bar={self.bar_count}] "
                f"2m:  mean={np.mean(s2):+.3f} std={np.std(s2):.3f} "
                f"min={np.min(s2):+.3f} max={np.max(s2):+.3f}"
            )
            # Percentile breakdown
            pcts = [5, 25, 50, 75, 95]
            p10 = np.percentile(s10, pcts)
            log.info(
                f"[SCORE DIST bar={self.bar_count}] "
                f"10m percentiles: "
                + " ".join(f"p{p}={v:+.3f}" for p, v in zip(pcts, p10))
            )

        self._recent_decisions.append(response)
        return response

    def _reconcile(
        self, desired: int, actual: int, name: str
    ) -> Tuple[Optional[str], bool]:
        """
        Compare desired position (from policy) with actual (from NT8).
        Returns (enter_signal, exit_signal).

        Rules:
          - desired=0, actual!=0 -> exit
          - desired!=0, actual=0 -> enter
          - desired!=0, actual!=0, desired!=actual -> exit (enter next bar)
          - desired==actual -> nothing
        """
        enter = None
        exit_flag = False

        if desired == 0 and actual != 0:
            exit_flag = True
        elif desired != 0 and actual == 0:
            enter = "LONG" if desired == 1 else "SHORT"
        elif desired != 0 and actual != 0 and desired != actual:
            # Reversal: exit first, server will re-send enter next bar
            exit_flag = True
        # else: desired == actual, do nothing

        return enter, exit_flag

    def _sync_with_nt8(self, msg: dict) -> None:
        """
        On first non-warmup bar, sync server state FROM NT8's actual position.
        Prevents the server from force-exiting valid positions after restart.
        """
        actual_10 = msg.get("pos_10", 0)
        actual_2 = msg.get("pos_2", 0)

        if actual_10 != 0 and self.policy.core_position is None:
            side = Side.LONG if actual_10 == 1 else Side.SHORT
            self.policy.core_position = Position(
                side=side,
                entry_bar=self.bar_count,
                horizon="10min",
                hold_until=self.bar_count + HOLD_10,
            )
            log.info(f"Synced 10m position from NT8: {side.name}")

        if actual_2 != 0 and self.policy.sidecar_position is None:
            side = Side.LONG if actual_2 == 1 else Side.SHORT
            self.policy.sidecar_position = Position(
                side=side,
                entry_bar=self.bar_count,
                horizon="2min",
                hold_until=self.bar_count + HOLD_2,
            )
            log.info(f"Synced 2m position from NT8: {side.name}")

    def _warmup_response(
        self, latency_ms: float, score_10: float = 0.0, score_2: float = 0.0
    ) -> dict:
        """Response during warmup (no trading)."""
        return {
            "enter_10": None,
            "exit_10": False,
            "enter_2": None,
            "exit_2": False,
            "flatten_2m": False,
            "score_10": round(score_10, 4),
            "score_2": round(score_2, 4),
            "hold_10_rem": 0,
            "hold_2_rem": 0,
            "trading_ok": False,
            "brake": "warmup",
            "boost": 0.0,
            "warmup": True,
            "latency_ms": round(latency_ms, 1),
            "bar": self.bar_count,
            "reject_2": "",
        }

    # -------------------------------------------------------------------
    # TCP Server
    # -------------------------------------------------------------------
    def handle_client(self, conn: socket.socket, addr) -> None:
        """Handle a single NT8 client connection."""
        log.info(f"NT8 client connected: {addr}")
        buffer = ""

        try:
            while True:
                data = conn.recv(BUFFER_SIZE)
                if not data:
                    break

                buffer += data.decode("utf-8")

                # Process complete JSON messages (newline-delimited)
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

                        response = self.process_bar(msg)
                        response_json = json.dumps(response) + "\n"
                        conn.sendall(response_json.encode("utf-8"))

                    except json.JSONDecodeError as e:
                        error = json.dumps({"error": f"JSON parse: {e}"}) + "\n"
                        conn.sendall(error.encode("utf-8"))

                    except Exception as e:
                        log.error(f"Bar processing error: {e}", exc_info=True)
                        error = json.dumps({"error": str(e)}) + "\n"
                        conn.sendall(error.encode("utf-8"))

        except (ConnectionResetError, BrokenPipeError):
            log.info(f"NT8 client disconnected: {addr}")
        except Exception as e:
            log.error(f"Client handler error: {e}", exc_info=True)
        finally:
            conn.close()
            log.info(f"Client connection closed: {addr}")

    def run(self) -> None:
        """Run TCP socket server (blocking)."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)

        log.info("=" * 60)
        log.info(f"NQ Inference Server listening on {self.host}:{self.port}")
        log.info(f"Models: 10min (THR={THR_10}), 2min (THR={THR_2})")
        log.info(f"Hold periods: 10m={HOLD_10}s, 2m={HOLD_2}s")
        log.info("Waiting for NinjaTrader connection...")
        log.info("=" * 60)

        try:
            while True:
                conn, addr = server.accept()
                thread = threading.Thread(
                    target=self.handle_client,
                    args=(conn, addr),
                    daemon=True,
                )
                thread.start()
        except KeyboardInterrupt:
            log.info("Shutting down...")
        finally:
            server.close()
            # Print final session report
            report = self.policy.get_daily_report()
            if report:
                log.info(f"Final session report: {json.dumps(report, default=str)}")


# ===========================================================================
# Self-test
# ===========================================================================
def self_test():
    """Quick self-test with synthetic data (no real checkpoints needed)."""
    import tempfile
    import os

    print("=== NQ Inference Server Self-Test ===\n")

    # Create dummy checkpoints
    model = StudentModelLRPT(input_dim=50, seq_len=60, d_model=64)
    tmpdir = tempfile.mkdtemp()

    for name in ["10min", "2min"]:
        path = os.path.join(tmpdir, f"test_{name}.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {"input_dim": 50, "seq_len": 60, "d_model": 64, "horizon": name},
            "norm_mean": torch.zeros(50),
            "norm_std": torch.ones(50),
            "val_ic": 0.05,
            "epoch": 1,
        }, path)

    def _run_mode(mode_name, server):
        """Simulate 250 bars and verify warmup behavior."""
        print(f"\n--- Testing {mode_name} mode ---")
        warmup_end = None
        for i in range(250):
            mid = 20000.0 + np.random.randn() * 2
            msg = {
                "bid": mid - 0.125,
                "ask": mid + 0.125,
                "bid_sz": 5,
                "ask_sz": 3,
                "buy_vol": float(np.random.poisson(10)),
                "sell_vol": float(np.random.poisson(10)),
                "trade_count": np.random.poisson(20),
                "signed_vol": float(np.random.randn() * 5),
                "vwap_num": mid * np.random.poisson(20),
                "quote_updates": np.random.poisson(8),
                "tod_secs": 35400.0 + i,
                "pos_10": 0,
                "pos_2": 0,
                "close_10_pnl": 0.0,
                "close_2_pnl": 0.0,
                "session_pnl": 0.0,
                "date": "2026-02-22",
            }
            response = server.process_bar(msg)

            if warmup_end is None and not response["warmup"]:
                warmup_end = i
                print(f"  Warmup ended at bar {i}")

            if warmup_end is not None:
                assert not response["warmup"], f"Bar {i} should not be warmup"

            if response.get("enter_10"):
                print(f"  Bar {i}: ENTER 10m {response['enter_10']} "
                      f"score={response['score_10']:+.3f}")

        assert warmup_end is not None, "Warmup should end before bar 250"
        if server._prodmatch or server._lee_ready:
            # No auto-cal: warmup = L1FeatureCalc (~58) + model buffer (60) = ~118
            assert 110 <= warmup_end <= 130, f"No-autocal warmup should end ~118, got {warmup_end}"
        else:
            # Legacy: warmup = L1FeatureCalc (~58) + auto-cal (120) = ~178
            assert 170 <= warmup_end <= 195, f"Legacy warmup should end ~178, got {warmup_end}"
        print(f"  Warmup: {warmup_end} bars, latency: {response['latency_ms']:.1f}ms")
        return True

    # Test 1: Legacy mode (both models, calibration)
    server_legacy = NQInferenceServer(
        ckpt_10m=os.path.join(tmpdir, "test_10min.pt"),
        ckpt_2m=os.path.join(tmpdir, "test_2min.pt"),
        prodmatch=False,
    )
    assert _run_mode("LEGACY", server_legacy)

    # Test 2: Prodmatch mode (10min only, no calibration)
    server_prodmatch = NQInferenceServer(
        ckpt_10m=os.path.join(tmpdir, "test_10min.pt"),
        prodmatch=True,
    )
    assert _run_mode("PRODMATCH", server_prodmatch)

    # Verify prodmatch skips calibration AND auto-cal
    assert server_prodmatch._prodmatch is True
    assert np.allclose(server_prodmatch._calibration["scale"], 1.0)
    assert np.allclose(server_prodmatch._calibration["offset"], 0.0)
    assert server_prodmatch._autocal_frozen is True, "Prodmatch should skip auto-cal"
    assert server_prodmatch._autocal_active is False, "Prodmatch should not activate auto-cal"
    print("\n  Prodmatch calibration: identity, auto-cal: DISABLED (CORRECT)")

    # Test 3: Lee-Ready mode (10min only, LR calibration, no auto-cal)
    server_lr = NQInferenceServer(
        ckpt_10m=os.path.join(tmpdir, "test_10min.pt"),
        lee_ready=True,
        thr_10_override=0.3,
    )
    assert _run_mode("LEE-READY", server_lr)
    assert server_lr._lee_ready is True
    assert server_lr._autocal_frozen is True, "Lee-Ready should skip auto-cal"
    # Dead mask: only f46 in LR mode (f48 alive because both train+live use LR)
    assert server_lr._dead_features[46] == True, "f46 (tod_cos) should be dead"
    assert server_lr._dead_features[48] == False, "f48 should be ALIVE in LR mode"
    assert sum(server_lr._dead_features) == 1, f"LR mode: 1 dead feat expected, got {sum(server_lr._dead_features)}"
    print(f"  Lee-Ready dead features: {[i for i in range(50) if server_lr._dead_features[i]]} (CORRECT)")

    # Test 4: Lee-Ready + Replay mode (10min, LR cal, BBO features masked)
    server_replay = NQInferenceServer(
        ckpt_10m=os.path.join(tmpdir, "test_10min.pt"),
        lee_ready=True,
        replay=True,
        thr_10_override=0.3,
    )
    assert _run_mode("LEE-READY+REPLAY", server_replay)
    assert server_replay._replay is True
    # Dead mask: f46 + f19-f30 (12 BBO features) = 13 total
    expected_dead = [46] + list(range(19, 31))
    for i in expected_dead:
        assert server_replay._dead_features[i] == True, f"f{i} should be dead in replay"
    assert server_replay._dead_features[48] == False, "f48 alive in LR+replay"
    n_dead = int(sum(server_replay._dead_features))
    assert n_dead == 13, f"LR+REPLAY: 13 dead feat expected, got {n_dead}"
    print(f"  Replay dead features ({n_dead}/50): {[i for i in range(50) if server_replay._dead_features[i]]} (CORRECT)")

    # Test 5: Prodmatch + NoBBO (38-feature model, no dead mask, live==replay)
    BBO_FEATURES = list(range(19, 31))
    keep_features = [i for i in range(50) if i not in BBO_FEATURES]
    model_38 = StudentModelLRPT(input_dim=38, seq_len=60, d_model=64)
    path_38 = os.path.join(tmpdir, "test_10min_nobbo.pt")
    torch.save({
        "model_state_dict": model_38.state_dict(),
        "config": {"input_dim": 38, "seq_len": 60, "d_model": 64, "horizon": "10min"},
        "norm_mean": torch.zeros(38),
        "norm_std": torch.ones(38),
        "val_ic": 0.05,
        "epoch": 1,
        "keep_features": keep_features,
        "drop_features": BBO_FEATURES,
    }, path_38)
    server_nobbo = NQInferenceServer(
        ckpt_10m=path_38,
        prodmatch=True,
    )
    assert _run_mode("PRODMATCH+NOBBO", server_nobbo)
    assert server_nobbo._keep_feat_10m == keep_features
    assert len(server_nobbo._keep_feat_10m) == 38
    # With nobbo, dead features don't matter -- model never sees BBO
    print(f"  NoBBO keep_features: {len(keep_features)}/50 (CORRECT)")

    # Cleanup
    for f in os.listdir(tmpdir):
        os.remove(os.path.join(tmpdir, f))
    os.rmdir(tmpdir)

    print("\n=== Self-test PASSED (all 5 modes) ===")


# ===========================================================================
# Entry point
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="NQ L1 Inference Server for NinjaTrader"
    )
    parser.add_argument(
        "--ckpt-10m", default="",
        help="Path to 10min student checkpoint (.pt)"
    )
    parser.add_argument(
        "--ckpt-2m", default="",
        help="Path to 2min student checkpoint (.pt). Optional in --prodmatch mode."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port")
    parser.add_argument("--test", action="store_true", help="Run self-test")
    parser.add_argument(
        "--prodmatch", action="store_true",
        help="Prodmatch mode: skip affine calibration (model trained on L1FeatureCalculator output)"
    )
    parser.add_argument(
        "--lee-ready", action="store_true",
        help="Lee-Ready mode: model trained on Lee-Ready classified features. "
             "Uses feature_calibration_lr.json (temporal resolution only, no "
             "trade classification compression). f48 stays alive."
    )
    parser.add_argument(
        "--thr-10", type=float, default=0.0,
        help="Override THR_10 threshold (default: use production_policy.py value). "
             "Lee-Ready model optimal: 0.3"
    )
    parser.add_argument(
        "--replay", action="store_true",
        help="Market Replay mode: masks BBO-dependent features (f19-f30) as dead. "
             "Tick Replay strips depth (bid_sz=ask_sz=1). Core signal features "
             "(trade_imb, VPIN, returns, vol) remain alive."
    )
    parser.add_argument(
        "--bbo-overlay", default="",
        help="Path to l1_1s .pt file for MBO BBO overlay (fills dead features with stored MBO data)"
    )
    parser.add_argument(
        "--dump-csv", default="",
        help="Dump every bar's raw data + features + z-scores to CSV for diagnostics"
    )
    args = parser.parse_args()

    log_file = REPO_ROOT / "logs" / "nq_server.log"
    log_file.parent.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_file), mode="w"),  # overwrite each run
        ],
    )
    logging.getLogger().info(f"Logging to {log_file}")

    if args.test:
        self_test()
        return

    if not args.ckpt_10m:
        parser.error("--ckpt-10m is required (unless --test)")
        return

    if not args.ckpt_2m and not args.prodmatch and not args.lee_ready:
        parser.error("--ckpt-2m required in legacy mode (use --prodmatch or --lee-ready for 10min-only)")
        return

    server = NQInferenceServer(
        ckpt_10m=args.ckpt_10m,
        ckpt_2m=args.ckpt_2m,
        host=args.host,
        port=args.port,
        bbo_overlay=args.bbo_overlay,
        prodmatch=args.prodmatch,
        lee_ready=args.lee_ready,
        replay=args.replay,
        dump_csv=args.dump_csv,
        thr_10_override=args.thr_10,
    )
    server.run()


if __name__ == "__main__":
    main()
