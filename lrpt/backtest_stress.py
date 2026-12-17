"""
Day 6: Stress Backtester — Omega-grid stress backtest with gate checks

Runs the trained student model through historical data across all 36
perturbation scenarios. Uses FillModule (same as training) as single
source of truth for fills.

Gate requirements (OOT validation):
  - Net > +0.10 tick/trade
  - CVaR_0.9 > -0.20
  - Drop(0→200ms) < 30%
  - Worst-session PnL/day >= 0
  - Calibration error < 10%
"""
from __future__ import annotations

import math
import sys
import os
import time as _time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule, Perturbation
from lrpt.scenario_sampler import ScenarioSampler, ScenarioConfig
from lrpt.mbo_replayer import session_label


# ---------------------------------------------------------------------------
# Gate Result
# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    """Gate requirement check results."""
    net_per_trade_ticks: float
    cvar_09: float
    latency_drop_pct: float
    worst_session_pnl: float
    calibration_error: float
    passed: bool

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return (
            f"GateResult({status}):\n"
            f"  net/trade   = {self.net_per_trade_ticks:+.4f} ticks (>+0.10)\n"
            f"  CVaR_0.9    = {self.cvar_09:+.4f} ticks (>-0.20)\n"
            f"  latency_drop = {self.latency_drop_pct:.1%} (<30%)\n"
            f"  worst_session = {self.worst_session_pnl:+.4f} ticks (>=0)\n"
            f"  calib_error  = {self.calibration_error:.1%} (<10%)"
        )


# ---------------------------------------------------------------------------
# Stress Backtester
# ---------------------------------------------------------------------------
class StressBacktester:
    """
    Run student model through historical data across the full 36-scenario
    omega grid.

    Produces:
      - Per-scenario equity curves
      - PnL heatmap over (delta, kappa, w)
      - Latency degradation curve
      - Per-session analysis
      - Gate pass/fail verdict
    """

    def __init__(
        self,
        config_path: Path,
        model_path: Path,
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        student_cfg = self.config.get("student", {})
        scenario_cfg = self.config.get("scenarios", {})
        gate_cfg = self.config.get("gates", {})

        # Load student model
        self.model = StudentModelLRPT(
            input_dim=student_cfg.get("input_dim", 50),
            seq_len=student_cfg.get("seq_len", 60),
            d_model=student_cfg.get("d_model", 64),
        )
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"[StressBacktester] Loaded student from {model_path}")

        # Fill module
        self.fill_module = FillModule(
            tick_size=0.25,
            tick_value=5.00,
            commission_per_side=1.24,
        )

        # Scenario grid
        self.scenario_sampler = ScenarioSampler(ScenarioConfig(**scenario_cfg))

        # Gate thresholds
        self.gate_thresholds = gate_cfg

    def run_backtest(
        self,
        features: np.ndarray,       # (N, feat_dim) L1 features at 1s
        mid_series: np.ndarray,      # (N,) mid prices
        spread_series: np.ndarray,   # (N,) spread in ticks
        timestamps_ns: np.ndarray,   # (N,) nanosecond timestamps
        dates: np.ndarray,           # (N,) date strings
        seq_len: int = 60,
        fill_horizon: int = 10,      # 10 seconds hold
        trade_interval: int = 30,    # minimum 30s between trades
    ) -> Dict[str, pd.DataFrame]:
        """
        Run full stress backtest.

        Returns:
            'trades': DataFrame of all trades with per-scenario PnL
            'per_scenario': DataFrame indexed by scenario with aggregate metrics
            'per_session': DataFrame of session-level PnL
            'equity_curves': DataFrame with cumulative PnL per scenario
        """
        N = len(features)
        K = self.scenario_sampler.K
        grid = self.scenario_sampler.full_grid()

        omega_labels = [self.scenario_sampler.get_scenario_label(i) for i in range(K)]

        trades = []
        last_trade_idx = -trade_interval

        print(f"[StressBacktester] Running over {N:,} timesteps, {K} scenarios...")
        t0 = _time.perf_counter()

        for i in range(seq_len, N - fill_horizon):
            if i - last_trade_idx < trade_interval:
                continue

            # Prepare input
            x = torch.from_numpy(
                features[i - seq_len: i].astype(np.float32)
            ).unsqueeze(0)  # (1, seq_len, feat_dim)

            with torch.no_grad():
                output = self.model(x)
                action_logits = output["action_logits"][0]  # (3,)
                action = int(action_logits.argmax().item())
                action_probs = torch.softmax(action_logits, dim=-1).numpy()

            if action == 2:  # no-trade
                continue

            # Compute PnL under all 36 scenarios
            mid_window = mid_series[i: i + fill_horizon]
            spread_window = spread_series[i: i + fill_horizon]

            if len(mid_window) < fill_horizon:
                continue

            trade_record = {
                "idx": i,
                "timestamp_ns": timestamps_ns[i] if timestamps_ns is not None else i,
                "date": dates[i] if dates is not None else "",
                "session": session_label(int(timestamps_ns[i])) if timestamps_ns is not None else "",
                "action": action,
                "action_label": ["buy", "sell", "no_trade"][action],
                "p_buy": action_probs[0],
                "p_sell": action_probs[1],
                "p_nt": action_probs[2],
                "mid_entry": mid_window[0],
            }

            for k in range(K):
                omega = Perturbation(
                    delta_ms=int(grid["delta_ms"][k].item()),
                    kappa_ticks=int(grid["kappa_ticks"][k].item()),
                    w_spread=float(grid["w_spread"][k].item()),
                )
                result = self.fill_module.compute_fill(
                    action=action,
                    mid_series=mid_window,
                    spread_series=spread_window,
                    omega=omega,
                    hold_steps=fill_horizon,
                )
                trade_record[f"pnl_{omega_labels[k]}"] = result.pnl_ticks
                trade_record[f"cost_{omega_labels[k]}"] = result.execution_cost_ticks

            trades.append(trade_record)
            last_trade_idx = i

        elapsed = _time.perf_counter() - t0
        print(f"  {len(trades)} trades in {elapsed:.1f}s")

        if not trades:
            print("  WARNING: No trades generated!")
            return {"trades": pd.DataFrame(), "per_scenario": pd.DataFrame(),
                    "per_session": pd.DataFrame(), "equity_curves": pd.DataFrame()}

        df_trades = pd.DataFrame(trades)

        # Per-scenario metrics
        pnl_cols = [c for c in df_trades.columns if c.startswith("pnl_")]
        per_scenario = {}
        for col in pnl_cols:
            label = col.replace("pnl_", "")
            pnl = df_trades[col].values
            per_scenario[label] = {
                "mean_pnl": np.mean(pnl),
                "total_pnl": np.sum(pnl),
                "win_rate": np.mean(pnl > 0),
                "n_trades": len(pnl),
                "sharpe": np.mean(pnl) / (np.std(pnl) + 1e-8) * np.sqrt(252 * 20),
                "max_dd_ticks": self._max_drawdown(pnl),
            }
        df_scenario = pd.DataFrame(per_scenario).T

        # Per-session PnL
        session_records = []
        if "date" in df_trades.columns and "session" in df_trades.columns:
            for (date, session), grp in df_trades.groupby(["date", "session"]):
                rec = {"date": date, "session": session}
                for col in pnl_cols:
                    rec[col] = grp[col].sum()
                session_records.append(rec)
        df_session = pd.DataFrame(session_records) if session_records else pd.DataFrame()

        # Equity curves
        equity = {}
        for col in pnl_cols:
            equity[col] = np.cumsum(df_trades[col].values)
        df_equity = pd.DataFrame(equity)

        return {
            "trades": df_trades,
            "per_scenario": df_scenario,
            "per_session": df_session,
            "equity_curves": df_equity,
        }

    def check_gate(self, results: Dict[str, pd.DataFrame]) -> GateResult:
        """Check Phase 5 gate requirements."""
        df_trades = results["trades"]
        df_scenario = results["per_scenario"]
        df_session = results["per_session"]

        if len(df_trades) == 0:
            return GateResult(
                net_per_trade_ticks=0, cvar_09=0, latency_drop_pct=1.0,
                worst_session_pnl=-999, calibration_error=1.0, passed=False,
            )

        pnl_cols = [c for c in df_trades.columns if c.startswith("pnl_")]

        # 1. Net per trade (mean across all scenarios)
        all_pnl = df_trades[pnl_cols].values.flatten()
        net_per_trade = float(np.mean(all_pnl))

        # 2. CVaR_0.9
        n_tail = max(int(math.ceil(0.1 * len(all_pnl))), 1)
        sorted_pnl = np.sort(all_pnl)
        cvar_09 = float(np.mean(sorted_pnl[:n_tail]))

        # 3. Latency drop
        latency_drop = self._latency_degradation(df_scenario)

        # 4. Worst session PnL
        if len(df_session) > 0:
            session_pnl_cols = [c for c in df_session.columns if c.startswith("pnl_")]
            worst_session = float(df_session[session_pnl_cols].sum(axis=1).min())
        else:
            worst_session = 0.0

        # 5. Calibration error
        cal_error = self._calibration_error(df_trades)

        # Gate check
        thresholds = self.gate_thresholds
        passed = (
            net_per_trade > thresholds.get("min_net_per_trade_ticks", 0.10)
            and cvar_09 > thresholds.get("min_cvar_09", -0.20)
            and latency_drop < thresholds.get("max_latency_drop_pct", 0.30)
            and worst_session >= thresholds.get("min_worst_session_pnl", 0.0)
            and cal_error < thresholds.get("max_calibration_error", 0.10)
        )

        return GateResult(
            net_per_trade_ticks=net_per_trade,
            cvar_09=cvar_09,
            latency_drop_pct=latency_drop,
            worst_session_pnl=worst_session,
            calibration_error=cal_error,
            passed=passed,
        )

    def _latency_degradation(self, df_scenario: pd.DataFrame) -> float:
        """Compute (PnL_d0 - PnL_d200) / PnL_d0."""
        # Find scenarios with delta=0 and delta=200
        d0_rows = [idx for idx in df_scenario.index if idx.startswith("d0_")]
        d200_rows = [idx for idx in df_scenario.index if idx.startswith("d200_")]

        if not d0_rows or not d200_rows:
            return 0.0

        pnl_d0 = df_scenario.loc[d0_rows, "mean_pnl"].mean()
        pnl_d200 = df_scenario.loc[d200_rows, "mean_pnl"].mean()

        if pnl_d0 <= 0:
            return 1.0  # no baseline profit
        return float((pnl_d0 - pnl_d200) / pnl_d0)

    def _calibration_error(self, df_trades: pd.DataFrame) -> float:
        """
        Expected Calibration Error of action probabilities.
        Bins predictions by confidence, computes |accuracy - confidence|.
        """
        if len(df_trades) == 0:
            return 0.0

        # Use the most common scenario (d0_k0_w0.0) for calibration
        pnl_col = "pnl_d0_k0_w0.0"
        if pnl_col not in df_trades.columns:
            return 0.0

        # Confidence = max action probability
        confidences = df_trades[["p_buy", "p_sell", "p_nt"]].max(axis=1).values
        correct = (df_trades[pnl_col].values > 0).astype(float)

        # 5 bins
        n_bins = 5
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
            if mask.sum() == 0:
                continue
            bin_conf = confidences[mask].mean()
            bin_acc = correct[mask].mean()
            ece += mask.sum() / len(confidences) * abs(bin_acc - bin_conf)

        return float(ece)

    @staticmethod
    def _max_drawdown(pnl: np.ndarray) -> float:
        """Maximum drawdown in ticks."""
        cum = np.cumsum(pnl)
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        return float(dd.max()) if len(dd) > 0 else 0.0

    def generate_report(
        self,
        results: Dict[str, pd.DataFrame],
        gate: GateResult,
        output_dir: Path,
    ):
        """Save results and generate report files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save DataFrames
        results["trades"].to_parquet(output_dir / "trades.parquet", index=False)
        results["per_scenario"].to_csv(output_dir / "per_scenario.csv")
        if len(results["per_session"]) > 0:
            results["per_session"].to_csv(output_dir / "per_session.csv", index=False)
        results["equity_curves"].to_csv(output_dir / "equity_curves.csv", index=False)

        # Gate report
        with open(output_dir / "gate_report.txt", "w") as f:
            f.write("LRPT Stress Backtest Gate Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(str(gate) + "\n\n")
            f.write("Per-Scenario Summary:\n")
            f.write(results["per_scenario"].to_string() + "\n")

        print(f"\n[StressBacktester] Report saved to {output_dir}")
        print(gate)

    def generate_figures(
        self,
        results: Dict[str, pd.DataFrame],
        output_dir: Path,
    ):
        """Generate visualization figures (matplotlib)."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[StressBacktester] matplotlib not available, skipping figures")
            return

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df_equity = results["equity_curves"]
        df_scenario = results["per_scenario"]

        # 1. Equity curves
        fig, ax = plt.subplots(figsize=(14, 6))
        for col in df_equity.columns:
            alpha = 0.3 if "d200" in col else (0.6 if "d100" in col else 1.0)
            ax.plot(df_equity[col].values, alpha=alpha, linewidth=0.5, label=col.replace("pnl_", ""))
        ax.set_title("Equity Curves Across Omega Scenarios")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative PnL (ticks)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.legend(fontsize=5, ncol=6, loc="upper left")
        fig.tight_layout()
        fig.savefig(output_dir / "equity_curves.png", dpi=150)
        plt.close(fig)

        # 2. PnL heatmap (delta vs kappa, for each w)
        w_values = [0.0, 0.5, 1.0]
        delta_values = [0, 50, 100, 200]
        kappa_values = [0, 1, 2]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for wi, w in enumerate(w_values):
            heatmap = np.zeros((len(delta_values), len(kappa_values)))
            for di, d in enumerate(delta_values):
                for ki, k in enumerate(kappa_values):
                    label = f"d{d}_k{k}_w{w:.1f}"
                    if label in df_scenario.index:
                        heatmap[di, ki] = df_scenario.loc[label, "mean_pnl"]

            im = axes[wi].imshow(heatmap, cmap="RdYlGn", aspect="auto")
            axes[wi].set_xticks(range(len(kappa_values)))
            axes[wi].set_xticklabels(kappa_values)
            axes[wi].set_yticks(range(len(delta_values)))
            axes[wi].set_yticklabels(delta_values)
            axes[wi].set_xlabel("kappa (ticks)")
            axes[wi].set_ylabel("delta (ms)")
            axes[wi].set_title(f"w={w:.1f}")

            # Annotate
            for di in range(len(delta_values)):
                for ki in range(len(kappa_values)):
                    axes[wi].text(ki, di, f"{heatmap[di, ki]:.2f}",
                                  ha="center", va="center", fontsize=8)
            plt.colorbar(im, ax=axes[wi], shrink=0.8)

        fig.suptitle("Mean PnL (ticks/trade) by Omega")
        fig.tight_layout()
        fig.savefig(output_dir / "pnl_heatmap.png", dpi=150)
        plt.close(fig)

        # 3. Latency degradation curve
        fig, ax = plt.subplots(figsize=(8, 5))
        for w in w_values:
            pnls = []
            for d in delta_values:
                matching = [idx for idx in df_scenario.index
                           if idx.startswith(f"d{d}_") and f"w{w:.1f}" in idx]
                if matching:
                    pnls.append(df_scenario.loc[matching, "mean_pnl"].mean())
                else:
                    pnls.append(0)
            ax.plot(delta_values, pnls, marker="o", label=f"w={w:.1f}")

        ax.set_xlabel("Latency Delta (ms)")
        ax.set_ylabel("Mean PnL (ticks/trade)")
        ax.set_title("Latency Degradation Curve")
        ax.legend()
        ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
        fig.tight_layout()
        fig.savefig(output_dir / "latency_curve.png", dpi=150)
        plt.close(fig)

        print(f"[StressBacktester] Figures saved to {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LRPT Stress Backtester")
    parser.add_argument("--config", type=str, default="cleanroom_project/configs/lrpt.yaml")
    parser.add_argument("--model", type=str, required=True, help="Student model checkpoint")
    parser.add_argument("--features", type=str, required=True, help="L1 features parquet")
    parser.add_argument("--output-dir", type=str, default="artifacts/lrpt_stress")
    args = parser.parse_args()

    bt = StressBacktester(Path(args.config), Path(args.model))

    # Load features
    df = pd.read_parquet(args.features)
    exclude = {"timestamp", "bkt", "date", "session", "dead",
               "fwd_mid_ret_5s", "fwd_mid_ret_10s", "fwd_mid_ret_30s",
               "fwd_abs_move_5s", "mid_px"}
    feat_cols = [c for c in df.columns if c not in exclude and df[c].dtype != object]
    features = df[feat_cols].fillna(0).values.astype(np.float32)
    mids = df["mid_px"].values if "mid_px" in df.columns else np.zeros(len(df))
    spreads = df["spread_ticks"].values if "spread_ticks" in df.columns else np.ones(len(df))
    timestamps = df["bkt"].values if "bkt" in df.columns else np.arange(len(df))
    dates = df["date"].values if "date" in df.columns else np.array([""] * len(df))

    results = bt.run_backtest(
        features=features,
        mid_series=mids,
        spread_series=spreads,
        timestamps_ns=timestamps,
        dates=dates,
    )

    gate = bt.check_gate(results)
    bt.generate_report(results, gate, Path(args.output_dir))
    bt.generate_figures(results, Path(args.output_dir))
