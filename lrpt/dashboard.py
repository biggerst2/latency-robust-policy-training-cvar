"""
Day 7b: LRPT Paper Trading Dashboard — Terminal-based live monitor

Displays real-time trading status, P&L tracking, action distribution,
latency monitoring, and risk utilization. Follows live_runner.py patterns.

Usage:
    dashboard = LRPTPaperDashboard(engine, risk_manager)
    dashboard.run(data_stream)

    # Or standalone with mock data:
    python lrpt/dashboard.py --config cleanroom_project/configs/lrpt.yaml \
                             --model checkpoints/student_lrpt.pt \
                             --features data/l1_features.parquet
"""
from __future__ import annotations

import json
import os
import sys
import time as _time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lrpt.inference_engine_lrpt import LRPTInferenceEngine, InferenceResult


# ---------------------------------------------------------------------------
# Terminal rendering
# ---------------------------------------------------------------------------
def _clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def _bar(value: float, width: int = 20, fill: str = "#", empty: str = "-") -> str:
    """Render a simple text progress bar."""
    clamped = max(0.0, min(1.0, value))
    filled = int(clamped * width)
    return f"[{fill * filled}{empty * (width - filled)}]"


def _color(text: str, code: int) -> str:
    """ANSI color wrapper."""
    return f"\033[{code}m{text}\033[0m"


def _green(text: str) -> str:
    return _color(text, 32)


def _red(text: str) -> str:
    return _color(text, 31)


def _yellow(text: str) -> str:
    return _color(text, 33)


def _cyan(text: str) -> str:
    return _color(text, 36)


def _bold(text: str) -> str:
    return _color(text, 1)


def _pnl_color(value: float) -> str:
    """Color PnL values green/red."""
    s = f"{value:+.2f}"
    return _green(s) if value >= 0 else _red(s)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
class LRPTPaperDashboard:
    """
    Terminal-based paper trading dashboard for LRPT.

    Displays:
      - Position and P&L status
      - Action distribution over recent trades
      - Latency monitoring
      - Risk utilization
      - Trade log (last N trades)
      - Equity curve (ASCII sparkline)
    """

    def __init__(
        self,
        engine: LRPTInferenceEngine,
        risk_manager=None,
        max_display_trades: int = 15,
        refresh_interval_s: float = 1.0,
    ):
        self.engine = engine
        self.risk_manager = risk_manager
        self.max_display_trades = max_display_trades
        self.refresh_interval_s = refresh_interval_s

        # Equity tracking
        self.equity_curve: List[float] = [0.0]
        self.pnl_history: deque = deque(maxlen=500)

        # Latency tracking
        self.latency_history: deque = deque(maxlen=100)

        # Action distribution tracking
        self.action_counts = [0, 0, 0]  # buy, sell, no_trade

        # Recent results for display
        self.last_result: Optional[InferenceResult] = None
        self.step_count = 0

    def on_inference(self, result: InferenceResult) -> None:
        """Update dashboard state after an inference step."""
        self.last_result = result
        self.step_count += 1
        self.action_counts[result.action] += 1
        self.latency_history.append(result.latency_ms)

    def on_fill(self, pnl_ticks: float) -> None:
        """Update dashboard state after a realized fill."""
        self.pnl_history.append(pnl_ticks)
        cum_pnl = self.equity_curve[-1] + pnl_ticks
        self.equity_curve.append(cum_pnl)

    def render(self) -> str:
        """Render the full dashboard as a string."""
        stats = self.engine.get_session_stats()
        lines = []

        # Header
        lines.append("")
        lines.append(_bold("=" * 70))
        lines.append(_bold("  LRPT Paper Trading Dashboard — NQ Futures"))
        lines.append(_bold("=" * 70))
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        elapsed_m = stats["elapsed_s"] / 60
        lines.append(f"  {_cyan(now_str)}  |  Session: {elapsed_m:.1f}min  |  Steps: {self.step_count:,}")
        lines.append("")

        # P&L Section
        lines.append(_bold("  P&L"))
        lines.append("  " + "-" * 50)
        total_ticks = stats["total_pnl_ticks"]
        total_usd = stats["total_pnl_usd"]
        lines.append(f"  Total PnL:     {_pnl_color(total_ticks)} ticks  ({_pnl_color(total_usd)} USD)")
        lines.append(f"  Avg PnL/trade: {_pnl_color(stats['avg_pnl_ticks'])} ticks")
        lines.append(f"  Win Rate:      {stats['win_rate']:.1%}")
        lines.append(f"  Trades:        {stats['n_trades']}  "
                      f"({stats['n_buys']}B / {stats['n_sells']}S / {stats['n_skipped']} skipped)")
        lines.append(f"  Trades/Hour:   {stats['trades_per_hour']:.1f}")
        lines.append("")

        # Equity sparkline
        lines.append(_bold("  Equity Curve (ticks)"))
        lines.append("  " + "-" * 50)
        lines.append("  " + self._sparkline(self.equity_curve[-60:], width=50))
        lines.append("")

        # Action Distribution
        lines.append(_bold("  Action Distribution"))
        lines.append("  " + "-" * 50)
        total_actions = sum(self.action_counts) or 1
        p_buy = self.action_counts[0] / total_actions
        p_sell = self.action_counts[1] / total_actions
        p_nt = self.action_counts[2] / total_actions
        lines.append(f"  Buy:      {_bar(p_buy, 25)} {p_buy:.1%} ({self.action_counts[0]})")
        lines.append(f"  Sell:     {_bar(p_sell, 25)} {p_sell:.1%} ({self.action_counts[1]})")
        lines.append(f"  No Trade: {_bar(p_nt, 25)} {p_nt:.1%} ({self.action_counts[2]})")
        lines.append("")

        # Last Signal
        lines.append(_bold("  Last Signal"))
        lines.append("  " + "-" * 50)
        if self.last_result:
            r = self.last_result
            action_str = {0: _green("BUY"), 1: _red("SELL"), 2: _yellow("NO_TRADE")}[r.action]
            lines.append(f"  Action:     {action_str}  (conf={r.confidence:.3f})")
            lines.append(f"  Probs:      buy={r.probabilities[0]:.3f}  "
                          f"sell={r.probabilities[1]:.3f}  nt={r.probabilities[2]:.3f}")
            lines.append(f"  Est. PnL:   {_pnl_color(r.estimated_pnl_ticks)} ticks  "
                          f"(cost={r.estimated_cost_ticks:.2f})")
            lines.append(f"  Stop Run:   {r.stop_run_prob:.3f}")
        else:
            lines.append("  (waiting for first signal)")
        lines.append("")

        # Latency
        lines.append(_bold("  Latency"))
        lines.append("  " + "-" * 50)
        if self.latency_history:
            lat = np.array(self.latency_history)
            mean_lat = float(np.mean(lat))
            p99_lat = float(np.percentile(lat, 99))
            max_lat = float(np.max(lat))
            status = _green("OK") if p99_lat < 100 else _red("HIGH")
            lines.append(f"  Mean: {mean_lat:.1f}ms  |  P99: {p99_lat:.1f}ms  |  "
                          f"Max: {max_lat:.1f}ms  |  Status: {status}")
            lines.append(f"  Buffer: {stats['buffer_fill']}")
        else:
            lines.append("  (no data)")
        lines.append("")

        # Risk
        lines.append(_bold("  Risk"))
        lines.append("  " + "-" * 50)
        if self.risk_manager is not None:
            rm = self.risk_manager
            pos_pct = abs(rm.position) / max(rm.config.max_position, 1)
            loss_pct = abs(rm.realized_pnl) / max(abs(rm.config.max_daily_loss), 1)
            lines.append(f"  Position:   {rm.position:+d} / {rm.config.max_position}  "
                          f"{_bar(pos_pct, 15)}")
            lines.append(f"  Daily Loss: ${rm.realized_pnl:+.2f} / -${abs(rm.config.max_daily_loss):.0f}  "
                          f"{_bar(loss_pct, 15)}")
            lines.append(f"  Allowed:    {_green('YES') if rm.allowed else _red('NO')}")
            if rm.blocks > 0:
                lines.append(f"  Blocks:     {rm.blocks} ({rm.blocks_by_reason})")
        else:
            lines.append("  (no risk manager attached)")
        lines.append("")

        # Recent trades
        lines.append(_bold("  Recent Trades"))
        lines.append("  " + "-" * 50)
        recent = self.engine.trade_log[-self.max_display_trades:]
        if recent:
            lines.append(f"  {'Time':>10s}  {'Action':>6s}  {'Conf':>5s}  {'Mid':>10s}  "
                          f"{'Est.PnL':>7s}  {'Real':>7s}")
            for t in reversed(recent):
                entry = datetime.fromtimestamp(t.entry_time).strftime("%H:%M:%S")
                realized = f"{t.realized_pnl_ticks:+.2f}" if t.realized_pnl_ticks is not None else "  --  "
                lines.append(f"  {entry:>10s}  {t.action_label:>6s}  {t.confidence:>5.3f}  "
                              f"{t.mid_at_entry:>10.2f}  {t.estimated_pnl_ticks:>+7.2f}  {realized:>7s}")
        else:
            lines.append("  (no trades yet)")
        lines.append("")
        lines.append(_bold("=" * 70))
        lines.append("  Press Ctrl+C to stop")
        lines.append("")

        return "\n".join(lines)

    def display(self) -> None:
        """Clear screen and print dashboard."""
        _clear_screen()
        print(self.render())

    def _sparkline(self, values: List[float], width: int = 50) -> str:
        """Render ASCII sparkline of equity curve."""
        if len(values) < 2:
            return "---"

        # Resample to fit width
        n = len(values)
        if n > width:
            indices = np.linspace(0, n - 1, width).astype(int)
            sampled = [values[i] for i in indices]
        else:
            sampled = list(values)

        if not sampled:
            return "---"

        lo = min(sampled)
        hi = max(sampled)
        rng = hi - lo if hi > lo else 1.0

        blocks = " _.,:-=^*#@"
        out = []
        for v in sampled:
            idx = int((v - lo) / rng * (len(blocks) - 1))
            idx = max(0, min(idx, len(blocks) - 1))
            out.append(blocks[idx])

        lo_str = f"{lo:+.1f}"
        hi_str = f"{hi:+.1f}"
        return f"{lo_str} {''.join(out)} {hi_str}"

    def run(
        self,
        features_iter,
        mid_iter,
        spread_iter,
        max_steps: Optional[int] = None,
    ) -> None:
        """
        Main dashboard loop. Iterates over data streams and displays live status.

        Args:
            features_iter: iterator yielding (input_dim,) feature vectors
            mid_iter: iterator yielding mid prices
            spread_iter: iterator yielding spread in ticks
            max_steps: optional limit on steps
        """
        print("[Dashboard] Starting paper trading session...")
        step = 0
        try:
            for features, mid, spread in zip(features_iter, mid_iter, spread_iter):
                result = self.engine.update(features, mid, spread)
                self.on_inference(result)

                # Simulate immediate fill for paper trading
                if result.action != 2:
                    pnl = result.estimated_pnl_ticks
                    self.engine.record_fill(pnl)
                    self.on_fill(pnl)

                # Refresh display
                if step % max(1, int(self.refresh_interval_s)) == 0:
                    self.display()

                step += 1
                if max_steps is not None and step >= max_steps:
                    break

        except KeyboardInterrupt:
            print("\n[Dashboard] Stopped by user")

        # Final display
        self.display()
        print(f"\n[Dashboard] Session ended after {step} steps")

    def save_session(self, output_path: str | Path) -> None:
        """Save session data for post-analysis."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        stats = self.engine.get_session_stats()
        with open(output_path / "session_stats.json", "w") as f:
            json.dump(stats, f, indent=2, default=str)

        # Trade log
        trades = []
        for t in self.engine.trade_log:
            trades.append({
                "entry_time": t.entry_time,
                "action": t.action,
                "action_label": t.action_label,
                "confidence": t.confidence,
                "estimated_pnl_ticks": t.estimated_pnl_ticks,
                "estimated_cost_ticks": t.estimated_cost_ticks,
                "mid_at_entry": t.mid_at_entry,
                "spread_at_entry": t.spread_at_entry,
                "exit_time": t.exit_time,
                "realized_pnl_ticks": t.realized_pnl_ticks,
            })
        with open(output_path / "trade_log.json", "w") as f:
            json.dump(trades, f, indent=2, default=str)

        # Equity curve
        with open(output_path / "equity_curve.json", "w") as f:
            json.dump(self.equity_curve, f)

        print(f"[Dashboard] Session saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LRPT Paper Trading Dashboard")
    parser.add_argument("--config", type=str, default="cleanroom_project/configs/lrpt.yaml")
    parser.add_argument("--model", type=str, required=True, help="Student model checkpoint")
    parser.add_argument("--features", type=str, required=True, help="L1 features parquet")
    parser.add_argument("--output-dir", type=str, default="artifacts/lrpt_paper")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.45)
    args = parser.parse_args()

    import pandas as pd

    engine = LRPTInferenceEngine(
        config_path=args.config,
        model_path=args.model,
        confidence_threshold=args.confidence,
    )

    # Load features
    df = pd.read_parquet(args.features)
    exclude = {"timestamp", "bkt", "date", "session", "dead",
               "fwd_mid_ret_5s", "fwd_mid_ret_10s", "fwd_mid_ret_30s",
               "fwd_abs_move_5s", "mid_px"}
    feat_cols = [c for c in df.columns if c not in exclude and df[c].dtype != object]
    features = df[feat_cols].fillna(0).values.astype(np.float32)
    mids = df["mid_px"].values if "mid_px" in df.columns else np.full(len(df), 20000.0)
    spreads = df["spread_ticks"].values if "spread_ticks" in df.columns else np.ones(len(df))

    # Warmup with first seq_len rows
    seq_len = engine.seq_len
    engine.warmup(features[:seq_len])

    # Create dashboard
    dashboard = LRPTPaperDashboard(engine)

    # Run from seq_len onward
    dashboard.run(
        features_iter=iter(features[seq_len:]),
        mid_iter=iter(mids[seq_len:]),
        spread_iter=iter(spreads[seq_len:]),
        max_steps=args.max_steps,
    )

    # Save session
    dashboard.save_session(args.output_dir)
