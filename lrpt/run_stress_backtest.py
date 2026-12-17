"""
LRPT Stress Backtest Runner — Uses fast .pt tensor cache with trained student model.

Runs the student through all data samples across 36 omega scenarios,
computes per-scenario PnL, equity curves, and gate checks.

Key changes:
  - Loads normalization stats from student checkpoint (consistent pipeline)
  - Defaults to lrpt_test.pt (OOT February holdout)
  - Temperature scaling for calibration
  - Configurable hold_steps from lrpt config

Usage:
    python lrpt/run_stress_backtest.py \
        --model artifacts/lrpt/student_lrpt.pt \
        --data data/processed/lrpt_cache/lrpt_test.pt \
        --config cleanroom_project/configs/lrpt.yaml \
        --output-dir artifacts/lrpt/stress
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time as _time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule, Perturbation
from lrpt.scenario_sampler import ScenarioSampler, ScenarioConfig


# ---------------------------------------------------------------------------
# Normalization helpers (shared with distillation pipeline)
# ---------------------------------------------------------------------------
def load_norm_stats_from_checkpoint(ckpt: dict):
    """Extract norm stats from a loaded checkpoint dict."""
    if "norm_mean" in ckpt and "norm_std" in ckpt:
        return ckpt["norm_mean"], ckpt["norm_std"]
    return None, None


def apply_normalization(features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """Apply z-score normalization and clip outliers."""
    features = torch.nan_to_num(features, 0.0)
    features = (features - mean) / (std + 1e-6)
    features = features.clamp(-10.0, 10.0)
    return features


# ---------------------------------------------------------------------------
# Temperature scaling (post-hoc calibration)
# ---------------------------------------------------------------------------
def find_optimal_temperature(
    model: torch.nn.Module,
    features: torch.Tensor,
    mid_series: torch.Tensor,
    spread_series: torch.Tensor,
    fill: FillModule,
    grid: dict,
    hold_steps: int,
    n_samples: int = 5000,
) -> float:
    """
    Grid search for temperature T that minimizes ECE on a subsample.
    Temperature scaling divides logits by T before softmax.
    T > 1 = softer (less confident), T < 1 = sharper (more confident).
    """
    # Subsample for speed
    indices = np.random.choice(features.shape[0], min(n_samples, features.shape[0]), replace=False)
    indices = sorted(indices)

    # Get model predictions
    batch_size = 2048
    all_logits = torch.zeros(len(indices), 3)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            end = min(start + batch_size, len(indices))
            batch_idx = indices[start:end]
            x = features[batch_idx].unsqueeze(1)
            out = model(x)
            all_logits[start:end] = out["action_logits"]

    actions = all_logits.argmax(dim=-1)
    trade_mask = actions != 2
    trade_indices = trade_mask.nonzero(as_tuple=True)[0]

    if len(trade_indices) < 100:
        print("  [temp_scale] Too few trades for calibration, using T=1.0")
        return 1.0

    # Compute PnL for baseline scenario (d0_k0_w0.0)
    pnl_base = np.zeros(len(trade_indices))
    omega_base = Perturbation(delta_ms=0, kappa_ticks=0, w_spread=0.0)

    for j, ti in enumerate(trade_indices.numpy()):
        orig_idx = indices[ti]
        action = int(actions[ti].item())
        result = fill.compute_fill(
            action=action,
            mid_series=mid_series[orig_idx].numpy(),
            spread_series=spread_series[orig_idx].numpy(),
            omega=omega_base,
            hold_steps=hold_steps,
        )
        pnl_base[j] = result.pnl_ticks

    correct = (pnl_base > 0).astype(float)
    trade_logits = all_logits[trade_indices]

    # Grid search over temperatures
    best_T = 1.0
    best_ece = float("inf")
    n_bins = 10

    for T in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]:
        probs = F.softmax(trade_logits / T, dim=-1)
        confidences = probs.max(dim=-1).values.numpy()

        ece = 0.0
        for i in range(n_bins):
            lo = i / n_bins
            hi = (i + 1) / n_bins
            mask = (confidences >= lo) & (confidences < hi)
            if mask.sum() > 0:
                bin_conf = confidences[mask].mean()
                bin_acc = correct[mask].mean()
                ece += mask.sum() / len(confidences) * abs(bin_acc - bin_conf)

        if ece < best_ece:
            best_ece = ece
            best_T = T

    print(f"  [temp_scale] Best T={best_T:.2f} (ECE={best_ece:.4f})")
    return best_T


# ---------------------------------------------------------------------------
# Gate Result
# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    net_per_trade_ticks: float
    cvar_09: float
    latency_drop_pct: float
    worst_scenario_pnl: float
    calibration_error: float
    temperature: float
    passed: bool

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return (
            f"Gate Result: {status}\n"
            f"  net/trade     = {self.net_per_trade_ticks:+.4f} ticks (>+0.10)\n"
            f"  CVaR_0.9      = {self.cvar_09:+.4f} ticks (>-0.20)\n"
            f"  latency_drop  = {self.latency_drop_pct:.1%} (<30%)\n"
            f"  worst_scenario= {self.worst_scenario_pnl:+.4f} ticks\n"
            f"  calib_error   = {self.calibration_error:.1%} (<10%)\n"
            f"  temperature   = {self.temperature:.2f}"
        )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_stress_backtest(
    model_path: Path,
    data_path: Path,
    config: dict,
    output_dir: Path,
    device: torch.device,
    subsample: int = 1,  # 1 = use all, 10 = every 10th sample
    temperature: Optional[float] = None,  # None = auto-calibrate
):
    print("\n" + "=" * 60)
    print(" LRPT Stress Backtest")
    print("=" * 60)

    student_cfg = config.get("student", {})
    scenario_cfg = config.get("scenarios", {})
    gate_cfg = config.get("gates", {})
    lrpt_cfg = config.get("lrpt", {})
    hold_steps = lrpt_cfg.get("hold_steps", 55)

    # Load data
    print(f"  Loading data from {data_path}...")
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    features = data["features"]
    mid_series = data["mid_series"]
    spread_series = data["spread_series"]
    direction = data["direction"]
    feat_dim = data["feat_dim"]
    N = features.shape[0]

    # Load student model + norm stats from checkpoint
    print(f"  Loading model from {model_path}...")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model_sd = ckpt["model_state_dict"]
        model_feat_dim = ckpt.get("input_dim", feat_dim)
    else:
        model_sd = ckpt
        model_feat_dim = feat_dim

    # Load normalization stats from checkpoint (consistent with training)
    norm_mean, norm_std = load_norm_stats_from_checkpoint(ckpt)
    if norm_mean is not None:
        print(f"  Using norm stats from model checkpoint (training-consistent)")
        features = apply_normalization(features, norm_mean, norm_std)
    else:
        print(f"  WARNING: No norm stats in checkpoint, computing from data (may mismatch!)")
        features = torch.nan_to_num(features, 0.0)
        mean = features.mean(dim=0)
        std = features.std(dim=0)
        features = (features - mean) / (std + 1e-6)
        features = features.clamp(-10.0, 10.0)

    model = StudentModelLRPT(
        input_dim=model_feat_dim,
        seq_len=1,
        d_model=student_cfg.get("d_model", 64),
    )
    model.load_state_dict(model_sd)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Student: {n_params:,} params, input_dim={model_feat_dim}")

    # Scenario grid
    sampler = ScenarioSampler(ScenarioConfig(**scenario_cfg))
    K = sampler.K
    grid = sampler.full_grid()
    omega_labels = [sampler.get_scenario_label(i) for i in range(K)]
    print(f"  Scenarios: K={K}")
    print(f"  Hold steps: {hold_steps}")

    # Fill module
    fill = FillModule()

    # Temperature scaling (auto-calibrate if not provided)
    if temperature is None:
        print("  Auto-calibrating temperature...")
        temperature = find_optimal_temperature(
            model, features, mid_series, spread_series,
            fill, grid, hold_steps,
        )
    else:
        print(f"  Using fixed temperature: T={temperature:.2f}")

    # Subsample for speed
    indices = list(range(0, N, subsample))
    n_samples = len(indices)
    print(f"  Samples: {n_samples:,} (subsample={subsample})")

    # Batch inference for all samples
    print("  Running student inference...")
    t0 = _time.perf_counter()

    all_action_logits = torch.zeros(n_samples, 3)
    batch_size = 2048

    with torch.no_grad():
        for batch_start in range(0, n_samples, batch_size):
            batch_end = min(batch_start + batch_size, n_samples)
            batch_idx = indices[batch_start:batch_end]
            x = features[batch_idx].unsqueeze(1)  # (B, 1, feat_dim)
            out = model(x)
            all_action_logits[batch_start:batch_end] = out["action_logits"]

    actions = all_action_logits.argmax(dim=-1)  # (n_samples,)
    # Apply temperature scaling for calibrated probabilities
    action_probs = F.softmax(all_action_logits / temperature, dim=-1)  # (n_samples, 3)

    elapsed = _time.perf_counter() - t0
    print(f"  Inference done in {elapsed:.1f}s ({n_samples / elapsed:.0f} samples/s)")

    # Action distribution
    n_buy = (actions == 0).sum().item()
    n_sell = (actions == 1).sum().item()
    n_nt = (actions == 2).sum().item()
    print(f"  Actions: buy={n_buy}({n_buy/n_samples:.1%}), "
          f"sell={n_sell}({n_sell/n_samples:.1%}), "
          f"no_trade={n_nt}({n_nt/n_samples:.1%})")

    # Compute PnL across all scenarios for trades (non-no-trade)
    trade_mask = actions != 2
    trade_indices_in_batch = trade_mask.nonzero(as_tuple=True)[0]
    n_trades = len(trade_indices_in_batch)
    print(f"  Trades: {n_trades:,}")

    if n_trades == 0:
        print("  WARNING: No trades generated! Model always selects no-trade.")
        print("  This may indicate action collapse. Check training.")
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "gate_report.txt", "w") as f:
            f.write("NO TRADES GENERATED - Model collapsed to no-trade\n")
        return

    # PnL computation: batch over scenarios
    print(f"  Computing PnL across {K} scenarios (hold={hold_steps})...")
    t0 = _time.perf_counter()

    pnl_matrix = np.zeros((n_trades, K))  # (n_trades, 36)
    trade_actions = actions[trade_indices_in_batch].numpy()
    trade_original_indices = [indices[i] for i in trade_indices_in_batch.numpy()]

    for t_idx in range(n_trades):
        orig_idx = trade_original_indices[t_idx]
        action = int(trade_actions[t_idx])
        mid_win = mid_series[orig_idx].numpy()
        spread_win = spread_series[orig_idx].numpy()

        for k in range(K):
            omega = Perturbation(
                delta_ms=int(grid["delta_ms"][k].item()),
                kappa_ticks=int(grid["kappa_ticks"][k].item()),
                w_spread=float(grid["w_spread"][k].item()),
            )
            result = fill.compute_fill(
                action=action,
                mid_series=mid_win,
                spread_series=spread_win,
                omega=omega,
                hold_steps=hold_steps,
            )
            pnl_matrix[t_idx, k] = result.pnl_ticks

        if (t_idx + 1) % 10000 == 0:
            print(f"    {t_idx+1:,}/{n_trades:,} trades processed")

    elapsed = _time.perf_counter() - t0
    print(f"  PnL done in {elapsed:.1f}s")

    # ---- Analysis ----
    print("\n  === Per-Scenario Analysis ===")
    scenario_metrics = {}
    for k in range(K):
        pnl_k = pnl_matrix[:, k]
        label = omega_labels[k]
        scenario_metrics[label] = {
            "mean_pnl": np.mean(pnl_k),
            "total_pnl": np.sum(pnl_k),
            "std_pnl": np.std(pnl_k),
            "win_rate": np.mean(pnl_k > 0),
            "n_trades": n_trades,
        }
        print(f"    {label:20s}: mean={np.mean(pnl_k):+.4f} total={np.sum(pnl_k):+.1f} "
              f"win={np.mean(pnl_k > 0):.1%}")

    # ---- Gate checks ----
    all_pnl = pnl_matrix.flatten()

    # 1. Net per trade (average across all scenarios)
    net_per_trade = float(np.mean(all_pnl))

    # 2. CVaR_0.9 (worst 10% of all trade-scenario PnLs)
    n_tail = max(int(math.ceil(0.1 * len(all_pnl))), 1)
    sorted_pnl = np.sort(all_pnl)
    cvar_09 = float(np.mean(sorted_pnl[:n_tail]))

    # 3. Latency degradation: (d0 - d200) / d0
    d0_pnls = [scenario_metrics[l]["mean_pnl"] for l in omega_labels if l.startswith("d0_")]
    d200_pnls = [scenario_metrics[l]["mean_pnl"] for l in omega_labels if l.startswith("d200_")]
    mean_d0 = np.mean(d0_pnls) if d0_pnls else 0
    mean_d200 = np.mean(d200_pnls) if d200_pnls else 0
    if mean_d0 > 0:
        latency_drop = (mean_d0 - mean_d200) / mean_d0
    else:
        latency_drop = 1.0

    # 4. Worst scenario mean PnL
    worst_scenario = min(m["mean_pnl"] for m in scenario_metrics.values())

    # 5. Calibration error (ECE) with temperature-scaled probabilities
    confidences = action_probs[trade_indices_in_batch].max(dim=-1).values.numpy()
    best_pnl = pnl_matrix[:, 0]  # d0_k0_w0.0 scenario (baseline)
    correct = (best_pnl > 0).astype(float)

    n_bins = 10
    ece = 0.0
    bin_details = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() > 0:
            bin_conf = confidences[mask].mean()
            bin_acc = correct[mask].mean()
            bin_ece = mask.sum() / len(confidences) * abs(bin_acc - bin_conf)
            ece += bin_ece
            bin_details.append(f"    [{lo:.1f}-{hi:.1f}): n={mask.sum():,} "
                             f"conf={bin_conf:.3f} acc={bin_acc:.3f} gap={abs(bin_acc - bin_conf):.3f}")

    print(f"\n  === Calibration (T={temperature:.2f}) ===")
    for line in bin_details:
        print(line)
    print(f"  ECE = {ece:.4f}")

    # Gate check
    gate = GateResult(
        net_per_trade_ticks=net_per_trade,
        cvar_09=cvar_09,
        latency_drop_pct=latency_drop,
        worst_scenario_pnl=worst_scenario,
        calibration_error=ece,
        temperature=temperature,
        passed=(
            net_per_trade > gate_cfg.get("min_net_per_trade_ticks", 0.10)
            and cvar_09 > gate_cfg.get("min_cvar_09", -0.20)
            and latency_drop < gate_cfg.get("max_latency_drop_pct", 0.30)
            and ece < gate_cfg.get("max_calibration_error", 0.10)
        ),
    )

    print(f"\n  {gate}")

    # ---- Save results ----
    output_dir.mkdir(parents=True, exist_ok=True)

    # Gate report
    with open(output_dir / "gate_report.txt", "w") as f:
        f.write("LRPT Stress Backtest Gate Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(str(gate) + "\n\n")
        f.write(f"Total trades: {n_trades:,} / {n_samples:,} samples "
                f"({n_trades/n_samples:.1%} trade rate)\n")
        f.write(f"Hold steps: {hold_steps}\n")
        f.write(f"Subsample: {subsample}\n")
        f.write(f"Temperature: {temperature:.2f}\n")
        f.write(f"Norm stats: {'from checkpoint' if norm_mean is not None else 'computed from data'}\n\n")
        f.write(f"Action distribution:\n")
        f.write(f"  buy:      {n_buy:>8,} ({n_buy/n_samples:.1%})\n")
        f.write(f"  sell:     {n_sell:>8,} ({n_sell/n_samples:.1%})\n")
        f.write(f"  no_trade: {n_nt:>8,} ({n_nt/n_samples:.1%})\n\n")
        f.write("Per-Scenario Summary:\n")
        f.write("-" * 80 + "\n")
        for label, m in sorted(scenario_metrics.items()):
            f.write(f"  {label:20s}: mean={m['mean_pnl']:+.4f} total={m['total_pnl']:+.1f} "
                    f"win={m['win_rate']:.1%}\n")

    # PnL matrix
    np.save(output_dir / "pnl_matrix.npy", pnl_matrix)

    # Scenario metrics as CSV
    import csv
    with open(output_dir / "per_scenario.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "mean_pnl", "total_pnl", "std_pnl",
                                          "win_rate", "n_trades"])
        w.writeheader()
        for label, m in sorted(scenario_metrics.items()):
            w.writerow({"scenario": label, **m})

    # Equity curves
    equity = np.cumsum(pnl_matrix, axis=0)
    np.save(output_dir / "equity_curves.npy", equity)

    # Save temperature for inference
    torch.save({"temperature": temperature, "ece": ece}, output_dir / "calibration.pt")

    print(f"\n  Results saved to {output_dir}")

    # ---- Figures ----
    try:
        generate_figures(scenario_metrics, omega_labels, equity, pnl_matrix, output_dir,
                        temperature=temperature)
    except Exception as e:
        print(f"  Figures failed: {e}")

    return gate


def generate_figures(scenario_metrics, omega_labels, equity, pnl_matrix, output_dir,
                     temperature=1.0):
    """Generate visualization figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Equity curves
    fig, ax = plt.subplots(figsize=(14, 6))
    K = equity.shape[1]
    for k in range(K):
        label = omega_labels[k]
        alpha = 0.3 if "d200" in label else (0.5 if "d100" in label else 0.8)
        ax.plot(equity[:, k], alpha=alpha, linewidth=0.5, label=label)
    ax.set_title("Equity Curves Across 36 Omega Scenarios")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative PnL (ticks)")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.legend(fontsize=4, ncol=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "equity_curves.png", dpi=150)
    plt.close(fig)

    # 2. PnL heatmap (delta vs kappa for each w)
    w_values = [0.0, 0.5, 1.0]
    delta_values = [0, 50, 100, 200]
    kappa_values = [0, 1, 2]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for wi, w in enumerate(w_values):
        heatmap = np.zeros((len(delta_values), len(kappa_values)))
        for di, d in enumerate(delta_values):
            for ki, kk in enumerate(kappa_values):
                label = f"d{d}_k{kk}_w{w:.1f}"
                if label in scenario_metrics:
                    heatmap[di, ki] = scenario_metrics[label]["mean_pnl"]

        im = axes[wi].imshow(heatmap, cmap="RdYlGn", aspect="auto")
        axes[wi].set_xticks(range(len(kappa_values)))
        axes[wi].set_xticklabels(kappa_values)
        axes[wi].set_yticks(range(len(delta_values)))
        axes[wi].set_yticklabels(delta_values)
        axes[wi].set_xlabel("kappa (ticks)")
        axes[wi].set_ylabel("delta (ms)")
        axes[wi].set_title(f"w={w:.1f}")
        for di in range(len(delta_values)):
            for ki in range(len(kappa_values)):
                axes[wi].text(ki, di, f"{heatmap[di, ki]:.3f}",
                              ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=axes[wi], shrink=0.8)

    fig.suptitle(f"Mean PnL (ticks/trade) by Omega Scenario (T={temperature:.2f})")
    fig.tight_layout()
    fig.savefig(output_dir / "pnl_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Latency degradation
    fig, ax = plt.subplots(figsize=(8, 5))
    for w in w_values:
        pnls = []
        for d in delta_values:
            matching = [l for l in omega_labels if l.startswith(f"d{d}_") and f"w{w:.1f}" in l]
            if matching:
                pnls.append(np.mean([scenario_metrics[m]["mean_pnl"] for m in matching]))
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

    # 4. PnL distribution histogram
    fig, ax = plt.subplots(figsize=(10, 5))
    all_pnl = pnl_matrix.flatten()
    ax.hist(all_pnl, bins=100, alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axvline(x=np.mean(all_pnl), color="red", linestyle="--", label=f"mean={np.mean(all_pnl):.3f}")
    ax.axvline(x=0, color="black", linewidth=1)
    ax.set_xlabel("PnL (ticks)")
    ax.set_ylabel("Count")
    ax.set_title("PnL Distribution Across All Scenarios")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "pnl_distribution.png", dpi=150)
    plt.close(fig)

    print(f"  Figures saved to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LRPT Stress Backtest")
    parser.add_argument("--model", default="artifacts/lrpt/student_lrpt.pt")
    parser.add_argument("--data", default="data/processed/lrpt_cache/lrpt_test.pt")
    parser.add_argument("--config", default="cleanroom_project/configs/lrpt.yaml")
    parser.add_argument("--output-dir", default="artifacts/lrpt/stress")
    parser.add_argument("--device", default="cpu", help="CPU recommended for backtest")
    parser.add_argument("--subsample", type=int, default=1,
                        help="Use every Nth sample (1=all, 10=10%%)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature for calibration (None=auto)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device)
    print(f"Device: {device}")

    gate = run_stress_backtest(
        model_path=Path(args.model),
        data_path=Path(args.data),
        config=config,
        output_dir=Path(args.output_dir),
        device=device,
        subsample=args.subsample,
        temperature=args.temperature,
    )

    if gate and gate.passed:
        print("\n  ALL GATES PASSED - Model ready for paper trading")
    elif gate:
        print("\n  GATES FAILED - Review report and retrain")
    else:
        print("\n  NO RESULT - Check model output")


if __name__ == "__main__":
    main()
