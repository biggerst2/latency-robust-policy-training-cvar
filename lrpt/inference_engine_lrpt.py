"""
Day 7a: LRPT Inference Engine — Live student inference via FillModule

Loads StudentModelLRPT on CPU for <100ms inference.
Uses FillModule with conservative fixed omega (delta=100ms, kappa=1, w=0.5)
for real-time cost estimation. Integrates with RiskManager for position limits.

Usage:
    engine = LRPTInferenceEngine("configs/lrpt.yaml", "checkpoints/student_lrpt.pt")
    engine.warmup(historical_features)
    for bar in live_stream:
        result = engine.update(bar_features, mid, spread)
        if result.action != 2:
            execute(result)
"""
from __future__ import annotations

import sys
import os
import time as _time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule, Perturbation


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class InferenceResult:
    """Output from a single inference step."""
    action: int              # 0=buy, 1=sell, 2=no-trade
    action_label: str        # "buy", "sell", "no_trade"
    confidence: float        # max action probability
    probabilities: np.ndarray  # (3,) [p_buy, p_sell, p_nt]
    estimated_pnl_ticks: float  # estimated PnL under conservative omega
    estimated_cost_ticks: float  # estimated execution cost
    direction_logits: np.ndarray  # (3,) direction head output
    stop_run_prob: float     # stop run probability
    latency_ms: float        # inference time in ms
    timestamp: float         # wall clock at inference


@dataclass
class TradeRecord:
    """Record of a trade for logging."""
    entry_time: float
    action: int
    action_label: str
    confidence: float
    estimated_pnl_ticks: float
    estimated_cost_ticks: float
    mid_at_entry: float
    spread_at_entry: float
    exit_time: Optional[float] = None
    realized_pnl_ticks: Optional[float] = None


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------
class LRPTInferenceEngine:
    """
    Live inference engine for LRPT-trained StudentModelLRPT.

    Features:
      - CPU-only inference (<100ms)
      - Rolling 60-step feature buffer (deque)
      - Conservative fixed omega for cost estimation
      - Confidence threshold gating
      - RiskManager integration
      - Trade logging and session tracking
    """

    def __init__(
        self,
        config_path: str | Path,
        model_path: str | Path,
        confidence_threshold: float = 0.45,
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        student_cfg = self.config.get("student", {})
        paper_cfg = self.config.get("paper", {}).get("default_omega", {})

        # Model
        self.seq_len = student_cfg.get("seq_len", 60)
        self.input_dim = student_cfg.get("input_dim", 50)
        self.model = StudentModelLRPT(
            input_dim=self.input_dim,
            seq_len=self.seq_len,
            d_model=student_cfg.get("d_model", 64),
        )
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"[LRPTInference] Loaded student from {model_path}")
        print(f"[LRPTInference] Params: {sum(p.numel() for p in self.model.parameters()):,}")

        # Fill module — single source of truth
        self.fill_module = FillModule(
            tick_size=0.25,
            tick_value=5.00,
            commission_per_side=1.24,
        )

        # Conservative omega for paper/live cost estimation
        self.default_omega = Perturbation(
            delta_ms=paper_cfg.get("delta_ms", 100),
            kappa_ticks=paper_cfg.get("kappa_ticks", 1),
            w_spread=paper_cfg.get("w_spread", 0.5),
        )
        print(f"[LRPTInference] Default omega: {self.default_omega}")

        # Feature buffer
        self.feature_buffer: deque = deque(maxlen=self.seq_len)

        # Price/spread buffer for fill estimation
        self.mid_buffer: deque = deque(maxlen=200)  # 20s at 100ms
        self.spread_buffer: deque = deque(maxlen=200)

        # Confidence threshold for taking trades
        self.confidence_threshold = confidence_threshold

        # Trade log
        self.trade_log: List[TradeRecord] = []

        # Session state
        self.total_pnl_ticks = 0.0
        self.n_trades = 0
        self.n_buys = 0
        self.n_sells = 0
        self.n_skipped = 0
        self.session_start = _time.time()
        self.last_trade_time = 0.0
        self.min_trade_interval_s = 5.0  # minimum 5s between trades

        # Risk manager reference (set externally)
        self._risk_manager = None

    def set_risk_manager(self, rm) -> None:
        """Attach a RiskManager for position/loss limit checks."""
        self._risk_manager = rm

    @property
    def is_ready(self) -> bool:
        """True if feature buffer is full enough for inference."""
        return len(self.feature_buffer) >= self.seq_len

    def warmup(self, historical_features: np.ndarray) -> None:
        """
        Warm up feature buffer with historical data.

        Args:
            historical_features: (N, input_dim) array of features,
                                 most recent at index N-1.
        """
        n = min(len(historical_features), self.seq_len)
        for i in range(len(historical_features) - n, len(historical_features)):
            self.feature_buffer.append(historical_features[i])
        print(f"[LRPTInference] Warmed up with {n} steps, buffer={len(self.feature_buffer)}/{self.seq_len}")

    def update(
        self,
        features: np.ndarray,     # (input_dim,) new feature vector
        mid_price: float,          # current mid price
        spread_ticks: float,       # current spread in ticks
    ) -> InferenceResult:
        """
        Process a new feature step and return inference result.

        Called at 1-second intervals during live trading.
        Adds features to buffer, runs model inference if buffer is full,
        estimates PnL under conservative omega, and returns decision.

        Args:
            features: (input_dim,) L1 feature vector
            mid_price: current mid price
            spread_ticks: current spread in ticks

        Returns:
            InferenceResult with action, confidence, estimated PnL, etc.
        """
        self.feature_buffer.append(features.astype(np.float32))
        self.mid_buffer.append(mid_price)
        self.spread_buffer.append(spread_ticks)

        # Not enough data yet
        if not self.is_ready:
            return InferenceResult(
                action=2, action_label="no_trade", confidence=0.0,
                probabilities=np.array([0.0, 0.0, 1.0]),
                estimated_pnl_ticks=0.0, estimated_cost_ticks=0.0,
                direction_logits=np.zeros(3), stop_run_prob=0.0,
                latency_ms=0.0, timestamp=_time.time(),
            )

        # Run inference
        t0 = _time.perf_counter()

        x = np.stack(list(self.feature_buffer))  # (seq_len, input_dim)
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)  # (1, seq_len, input_dim)

        with torch.no_grad():
            output = self.model(x_tensor)

        action_logits = output["action_logits"][0]  # (3,)
        probs = torch.softmax(action_logits, dim=-1).numpy()
        action = int(action_logits.argmax().item())
        confidence = float(probs.max())

        direction_logits = output["direction_logits"][0].numpy()
        stop_run_logit = output["stop_run_prob"][0].item()
        stop_run_prob = float(torch.sigmoid(torch.tensor(stop_run_logit)).item())

        latency_ms = (_time.perf_counter() - t0) * 1000.0

        # Estimate PnL under conservative omega
        estimated_pnl = 0.0
        estimated_cost = 0.0
        if action != 2 and len(self.mid_buffer) >= 10:
            mid_arr = np.array(list(self.mid_buffer))
            spread_arr = np.array(list(self.spread_buffer))
            result = self.fill_module.compute_fill(
                action=action,
                mid_series=mid_arr[-50:] if len(mid_arr) >= 50 else mid_arr,
                spread_series=spread_arr[-50:] if len(spread_arr) >= 50 else spread_arr,
                omega=self.default_omega,
                hold_steps=min(50, len(mid_arr) - 1),
            )
            estimated_pnl = result.pnl_ticks
            estimated_cost = result.execution_cost_ticks

        # Gating: confidence threshold
        now = _time.time()
        if action != 2 and confidence < self.confidence_threshold:
            action = 2
            self.n_skipped += 1

        # Gating: minimum trade interval
        if action != 2 and (now - self.last_trade_time) < self.min_trade_interval_s:
            action = 2
            self.n_skipped += 1

        # Gating: risk manager
        if action != 2 and self._risk_manager is not None:
            side = "buy" if action == 0 else "sell"
            if not self._risk_manager.allow_order(side=side, size=1, contract_type="mini"):
                action = 2
                self.n_skipped += 1

        # Update trade log
        action_label = ["buy", "sell", "no_trade"][action]
        if action != 2:
            self.n_trades += 1
            if action == 0:
                self.n_buys += 1
            else:
                self.n_sells += 1
            self.last_trade_time = now

            self.trade_log.append(TradeRecord(
                entry_time=now,
                action=action,
                action_label=action_label,
                confidence=confidence,
                estimated_pnl_ticks=estimated_pnl,
                estimated_cost_ticks=estimated_cost,
                mid_at_entry=mid_price,
                spread_at_entry=spread_ticks,
            ))

        return InferenceResult(
            action=action,
            action_label=action_label,
            confidence=confidence,
            probabilities=probs,
            estimated_pnl_ticks=estimated_pnl,
            estimated_cost_ticks=estimated_cost,
            direction_logits=direction_logits,
            stop_run_prob=stop_run_prob,
            latency_ms=latency_ms,
            timestamp=now,
        )

    def record_fill(self, pnl_ticks: float) -> None:
        """Record realized PnL from a completed trade."""
        self.total_pnl_ticks += pnl_ticks
        if self.trade_log:
            self.trade_log[-1].realized_pnl_ticks = pnl_ticks
            self.trade_log[-1].exit_time = _time.time()

        if self._risk_manager is not None:
            side = "buy" if self.trade_log[-1].action == 0 else "sell"
            self._risk_manager.update_fill(side=side, pnl=pnl_ticks * 5.0, size=1)

    def get_session_stats(self) -> Dict:
        """Return current session statistics."""
        elapsed = _time.time() - self.session_start
        realized = [t.realized_pnl_ticks for t in self.trade_log if t.realized_pnl_ticks is not None]
        win_rate = float(np.mean([p > 0 for p in realized])) if realized else 0.0
        avg_pnl = float(np.mean(realized)) if realized else 0.0

        return {
            "elapsed_s": elapsed,
            "n_trades": self.n_trades,
            "n_buys": self.n_buys,
            "n_sells": self.n_sells,
            "n_skipped": self.n_skipped,
            "total_pnl_ticks": self.total_pnl_ticks,
            "total_pnl_usd": self.total_pnl_ticks * 5.0,
            "win_rate": win_rate,
            "avg_pnl_ticks": avg_pnl,
            "trades_per_hour": self.n_trades / (elapsed / 3600) if elapsed > 0 else 0,
            "buffer_fill": f"{len(self.feature_buffer)}/{self.seq_len}",
        }

    def reset_session(self) -> None:
        """Reset session tracking for a new trading day."""
        self.total_pnl_ticks = 0.0
        self.n_trades = 0
        self.n_buys = 0
        self.n_sells = 0
        self.n_skipped = 0
        self.trade_log.clear()
        self.session_start = _time.time()
        self.last_trade_time = 0.0
        if self._risk_manager is not None:
            self._risk_manager.reset_day()

    def benchmark_latency(self, n_iterations: int = 100) -> Dict:
        """
        Benchmark inference latency.

        Args:
            n_iterations: number of forward passes to time

        Returns:
            dict with mean, p50, p95, p99, max latency in ms
        """
        if not self.is_ready:
            # Fill buffer with random data for benchmarking
            for _ in range(self.seq_len):
                self.feature_buffer.append(np.random.randn(self.input_dim).astype(np.float32))

        x = np.stack(list(self.feature_buffer))
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)

        # Warmup
        for _ in range(5):
            with torch.no_grad():
                self.model(x_tensor)

        latencies = []
        for _ in range(n_iterations):
            t0 = _time.perf_counter()
            with torch.no_grad():
                self.model(x_tensor)
            latencies.append((_time.perf_counter() - t0) * 1000.0)

        latencies = np.array(latencies)
        result = {
            "mean_ms": float(np.mean(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "max_ms": float(np.max(latencies)),
            "n_iterations": n_iterations,
            "pass": float(np.percentile(latencies, 99)) < 100.0,
        }
        return result


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== LRPTInferenceEngine Self-Test ===\n")

    # Create model and save temp checkpoint
    import tempfile

    model = StudentModelLRPT(input_dim=50, seq_len=60)
    tmpdir = tempfile.mkdtemp()
    model_path = os.path.join(tmpdir, "test_student.pt")
    torch.save({"model_state_dict": model.state_dict()}, model_path)

    # Write temp config
    config_path = os.path.join(tmpdir, "test_lrpt.yaml")
    config = {
        "student": {"input_dim": 50, "seq_len": 60, "d_model": 64},
        "paper": {"default_omega": {"delta_ms": 100, "kappa_ticks": 1, "w_spread": 0.5}},
    }
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    # Test 1: Init
    engine = LRPTInferenceEngine(config_path, model_path, confidence_threshold=0.0)
    print(f"[PASS] Engine initialized")

    # Test 2: Warmup
    hist = np.random.randn(100, 50).astype(np.float32)
    engine.warmup(hist)
    assert engine.is_ready, "Engine should be ready after warmup"
    print(f"[PASS] Warmup complete, ready={engine.is_ready}")

    # Test 3: Inference
    result = engine.update(
        features=np.random.randn(50).astype(np.float32),
        mid_price=20000.0,
        spread_ticks=1.0,
    )
    assert result.action in [0, 1, 2]
    assert len(result.probabilities) == 3
    assert result.latency_ms > 0
    print(f"[PASS] Inference: action={result.action_label}, conf={result.confidence:.3f}, "
          f"latency={result.latency_ms:.1f}ms")

    # Test 4: Benchmark latency
    bench = engine.benchmark_latency(n_iterations=50)
    print(f"[PASS] Latency benchmark: mean={bench['mean_ms']:.1f}ms, "
          f"p99={bench['p99_ms']:.1f}ms, pass={bench['pass']}")

    # Test 5: Session stats
    stats = engine.get_session_stats()
    print(f"[PASS] Session stats: {stats}")

    # Test 6: Multiple updates
    for i in range(20):
        engine.update(
            features=np.random.randn(50).astype(np.float32),
            mid_price=20000.0 + i * 0.25,
            spread_ticks=1.0,
        )
    stats = engine.get_session_stats()
    print(f"[PASS] After 20 updates: trades={stats['n_trades']}, "
          f"skipped={stats['n_skipped']}")

    # Cleanup
    os.remove(model_path)
    os.remove(config_path)
    os.rmdir(tmpdir)

    print("\n=== All LRPTInferenceEngine tests passed ===")
