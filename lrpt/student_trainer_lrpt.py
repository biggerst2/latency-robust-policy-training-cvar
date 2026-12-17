"""
Day 5: Student Trainer LRPT — Knowledge distillation with LRPT loss

Distills the trained LRPT teacher into the lightweight student model.
Student uses L1 features (B, 60, 50) and learns to:
  1. Match teacher's soft action distribution (KL)
  2. Match teacher's direction labels (hard CE)
  3. Maximize CVaR over perturbation scenarios (LRPT)

Pre-computes teacher soft labels to avoid online teacher inference.
"""
from __future__ import annotations

import sys
import os
import time as _time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule
from lrpt.scenario_sampler import ScenarioSampler, ScenarioConfig
from lrpt.lrpt_loss import LRPTLoss, LRPTConfig


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class StudentDistillationDataset(Dataset):
    """
    Dataset for LRPT student distillation.

    Loads:
      - L1 features (50-dim) at 1s resolution from existing feature parquet
      - Pre-computed teacher predictions (action_logits, direction, stop_run)
      - Mid/spread series for fill simulation

    Teacher predictions are pre-computed by Day 4's export_teacher_predictions().
    Timestamps are aligned between student features and teacher preds.
    """

    def __init__(
        self,
        student_features_path: Path,
        teacher_preds_path: Path,
        mid_spread_path: Path,
        seq_len: int = 60,
        fill_horizon_1s: int = 10,  # 10 seconds at 1s resolution
    ):
        self.seq_len = seq_len
        self.fill_horizon = fill_horizon_1s

        # Load student L1 features
        df_feat = pd.read_parquet(student_features_path)
        print(f"[StudentDS] Loaded {len(df_feat):,} L1 feature rows")

        # Identify feature columns (exclude timestamp, labels, etc.)
        exclude = {"timestamp", "bkt", "date", "session", "dead",
                   "fwd_mid_ret_5s", "fwd_mid_ret_10s", "fwd_mid_ret_30s",
                   "fwd_abs_move_5s", "mid_px"}
        feat_cols = [c for c in df_feat.columns if c not in exclude and df_feat[c].dtype != object]
        self.feature_dim = len(feat_cols)
        self.features = df_feat[feat_cols].values.astype(np.float32)
        print(f"[StudentDS] Feature dim: {self.feature_dim}")

        # Mid and spread for fill simulation
        if "mid_px" in df_feat.columns:
            self.mids = df_feat["mid_px"].values.astype(np.float64)
        elif mid_spread_path and Path(mid_spread_path).exists():
            ms_df = pd.read_parquet(mid_spread_path)
            self.mids = ms_df["mid"].values.astype(np.float64)
        else:
            # Fallback: reconstruct from features if possible
            self.mids = np.zeros(len(df_feat), dtype=np.float64)

        if "spread_ticks" in df_feat.columns:
            self.spreads = df_feat["spread_ticks"].values.astype(np.float64)
        else:
            self.spreads = np.ones(len(df_feat), dtype=np.float64)  # default 1 tick

        # Direction labels from forward returns
        if "fwd_mid_ret_10s" in df_feat.columns:
            fwd = df_feat["fwd_mid_ret_10s"].values
            self.direction = np.zeros(len(df_feat), dtype=np.int64)
            self.direction[fwd > 2.0] = 1
            self.direction[fwd < -2.0] = 2
        else:
            self.direction = np.zeros(len(df_feat), dtype=np.int64)

        # Load teacher predictions
        if Path(teacher_preds_path).exists():
            df_teacher = pd.read_parquet(teacher_preds_path)
            self.teacher_action_logits = df_teacher[
                ["action_logit_0", "action_logit_1", "action_logit_2"]
            ].values.astype(np.float32)
            print(f"[StudentDS] Loaded {len(df_teacher):,} teacher predictions")

            # Align lengths
            min_len = min(len(self.features), len(self.teacher_action_logits))
            self.features = self.features[:min_len]
            self.mids = self.mids[:min_len]
            self.spreads = self.spreads[:min_len]
            self.direction = self.direction[:min_len]
            self.teacher_action_logits = self.teacher_action_logits[:min_len]
        else:
            # No teacher preds: use uniform as placeholder
            print(f"[StudentDS] WARNING: No teacher predictions found, using uniform")
            self.teacher_action_logits = np.zeros(
                (len(self.features), 3), dtype=np.float32
            )

        # NaN handling
        nan_mask = np.isnan(self.features).any(axis=1)
        self.features[nan_mask] = 0.0

        self.valid_start = seq_len
        self.valid_end = len(self.features) - fill_horizon

    def __len__(self):
        return max(0, self.valid_end - self.valid_start)

    def __getitem__(self, idx):
        i = self.valid_start + idx

        # Student feature sequence
        x = self.features[i - self.seq_len: i]  # (60, feat_dim)

        # Mid/spread for fill sim
        mid_series = self.mids[i: i + self.fill_horizon]
        spread_series = self.spreads[i: i + self.fill_horizon]

        # Teacher soft labels
        teacher_logits = self.teacher_action_logits[i]

        # Hard direction label
        direction = self.direction[i]

        return (
            torch.from_numpy(x),
            torch.from_numpy(mid_series.copy()).float(),
            torch.from_numpy(spread_series.copy()).float(),
            torch.from_numpy(teacher_logits),
            torch.tensor(direction, dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class StudentTrainerLRPT:
    """
    LRPT student distillation trainer.

    Combined loss:
      alpha_KL * KL(student_action || teacher_action)  [soft distillation]
      + beta_hard * CE(student_direction, true_labels)  [hard supervision]
      + gamma_lrpt * LRPT_loss(student_action, 36 scenarios)
    """

    def __init__(self, config_path: Path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[StudentTrainerLRPT] Device: {self.device}")

        student_cfg = self.config.get("student", {})
        lrpt_cfg = self.config.get("lrpt", {})
        train_cfg = self.config.get("training", {})
        scenario_cfg = self.config.get("scenarios", {})

        # Initialize student model
        self.model = StudentModelLRPT(
            input_dim=student_cfg.get("input_dim", 50),
            seq_len=student_cfg.get("seq_len", 60),
            d_model=student_cfg.get("d_model", 64),
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[StudentTrainerLRPT] Model params: {n_params:,}")

        # Components
        self.fill_module = FillModule(
            tick_size=0.25,
            tick_value=5.00,
            commission_per_side=1.24,
            no_trade_reward=lrpt_cfg.get("no_trade_reward", 0.0),
        )
        self.scenario_sampler = ScenarioSampler(ScenarioConfig(**scenario_cfg))
        self.lrpt_loss_fn = LRPTLoss(LRPTConfig(**lrpt_cfg))

        # Loss weights
        self.alpha_kl = student_cfg.get("alpha_kl", 0.7)
        self.beta_hard = student_cfg.get("beta_hard", 0.2)
        self.gamma_lrpt = student_cfg.get("gamma_lrpt", 0.1)

        # Hard label losses
        self.crit_direction = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.get("lr", 1e-4),
            weight_decay=train_cfg.get("weight_decay", 0.01),
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=5
        )

        # Gumbel temperature
        self.gumbel_tau = train_cfg.get("gumbel_tau_start", 2.0)
        self.gumbel_tau_end = train_cfg.get("gumbel_tau_end", 0.5)
        self.gumbel_anneal_epochs = train_cfg.get("gumbel_tau_anneal_epochs", 15)

        # Training config
        self.max_epochs = train_cfg.get("max_epochs", 30)
        self.patience = train_cfg.get("patience", 5)
        self.grad_clip = train_cfg.get("gradient_clip", 1.0)
        self.batch_size = train_cfg.get("batch_size", 64)
        self.temperature = lrpt_cfg.get("temperature", 2.0)

    def _update_gumbel_tau(self, epoch: int):
        if epoch >= self.gumbel_anneal_epochs:
            self.gumbel_tau = self.gumbel_tau_end
        else:
            frac = epoch / self.gumbel_anneal_epochs
            self.gumbel_tau = 2.0 - frac * (2.0 - self.gumbel_tau_end)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Single distillation epoch."""
        self.model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        omega_grid = self.scenario_sampler.full_grid_to_device(self.device)

        for x, mid_series, spread_series, teacher_logits, direction in dataloader:
            x = x.to(self.device)
            mid_series = mid_series.to(self.device)
            spread_series = spread_series.to(self.device)
            teacher_logits = teacher_logits.to(self.device)
            direction = direction.to(self.device)

            self.optimizer.zero_grad()

            # Forward
            output = self.model(x)
            action_logits = output["action_logits"]  # (B, 3)
            direction_logits = output["direction_logits"]  # (B, 3)

            # 1. KL distillation: student action || teacher action
            log_p_student = F.log_softmax(action_logits / self.temperature, dim=-1)
            p_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
            kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (self.temperature ** 2)

            # 2. Hard direction loss
            hard_loss = self.crit_direction(direction_logits, direction)

            # 3. LRPT loss
            action_probs = FillModule.gumbel_softmax_sample(
                action_logits, tau=self.gumbel_tau
            )
            pnl = self.fill_module.compute_fill_batch_torch(
                action_probs=action_probs,
                mid_series=mid_series,
                spread_series=spread_series,
                omega_delta=omega_grid["delta_ms"],
                omega_kappa=omega_grid["kappa_ticks"],
                omega_w=omega_grid["w_spread"],
            )
            lrpt_loss, lrpt_components = self.lrpt_loss_fn(
                pnl_scenarios=pnl,
                student_logits=action_logits,
                base_logits=teacher_logits,  # teacher as base for KL
            )

            # Combined loss
            total = (
                self.alpha_kl * kl_loss
                + self.beta_hard * hard_loss
                + self.gamma_lrpt * lrpt_loss
            )

            total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            # Log
            epoch_losses["total"] += total.item()
            epoch_losses["kl"] += kl_loss.item()
            epoch_losses["hard"] += hard_loss.item()
            epoch_losses["lrpt"] += lrpt_loss.item()
            for k, v in lrpt_components.items():
                epoch_losses[f"lrpt_{k}"] += v.item()

            with torch.no_grad():
                probs = torch.softmax(action_logits, dim=-1).mean(dim=0)
                epoch_losses["p_buy"] += probs[0].item()
                epoch_losses["p_sell"] += probs[1].item()
                epoch_losses["p_nt"] += probs[2].item()

            n_batches += 1

        self.scheduler.step()
        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validation epoch."""
        self.model.eval()
        val_losses = defaultdict(float)
        n_batches = 0

        omega_grid = self.scenario_sampler.full_grid_to_device(self.device)

        with torch.no_grad():
            for x, mid_series, spread_series, teacher_logits, direction in dataloader:
                x = x.to(self.device)
                mid_series = mid_series.to(self.device)
                spread_series = spread_series.to(self.device)
                teacher_logits = teacher_logits.to(self.device)
                direction = direction.to(self.device)

                output = self.model(x)
                action_logits = output["action_logits"]

                # Hard action for PnL evaluation
                action_probs = torch.zeros_like(action_logits)
                action_probs.scatter_(1, action_logits.argmax(dim=-1, keepdim=True), 1.0)

                pnl = self.fill_module.compute_fill_batch_torch(
                    action_probs=action_probs,
                    mid_series=mid_series,
                    spread_series=spread_series,
                    omega_delta=omega_grid["delta_ms"],
                    omega_kappa=omega_grid["kappa_ticks"],
                    omega_w=omega_grid["w_spread"],
                )

                val_losses["mean_pnl"] += pnl.mean().item()
                val_losses["min_pnl"] += pnl.min().item()

                # KL
                log_p = F.log_softmax(action_logits / self.temperature, dim=-1)
                p_t = F.softmax(teacher_logits / self.temperature, dim=-1)
                kl = F.kl_div(log_p, p_t, reduction="batchmean") * (self.temperature ** 2)
                val_losses["kl"] += kl.item()

                n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in val_losses.items()}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_dir: Path,
    ):
        """Full training loop with early stopping."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_val_kl = float("inf")
        patience_counter = 0

        for epoch in range(self.max_epochs):
            t0 = _time.perf_counter()
            self._update_gumbel_tau(epoch)

            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            elapsed = _time.perf_counter() - t0

            print(
                f"Epoch {epoch + 1}/{self.max_epochs} "
                f"({elapsed:.1f}s) tau={self.gumbel_tau:.2f} | "
                f"train: total={train_metrics['total']:.4f} "
                f"kl={train_metrics['kl']:.4f} "
                f"hard={train_metrics['hard']:.4f} "
                f"lrpt={train_metrics['lrpt']:.4f} | "
                f"val: pnl={val_metrics.get('mean_pnl', 0):.4f} "
                f"kl={val_metrics.get('kl', 0):.4f} | "
                f"p=[{train_metrics.get('p_buy', 0):.2f},"
                f"{train_metrics.get('p_sell', 0):.2f},"
                f"{train_metrics.get('p_nt', 0):.2f}]"
            )

            # Early stopping on KL
            val_kl = val_metrics.get("kl", float("inf"))
            if val_kl < best_val_kl:
                best_val_kl = val_kl
                patience_counter = 0
                torch.save(
                    self.model.state_dict(),
                    save_dir / "student_lrpt_best.pt",
                )
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        # Save final
        torch.save(self.model.state_dict(), save_dir / "student_lrpt_final.pt")
        print(f"Saved final model -> {save_dir / 'student_lrpt_final.pt'}")

    def benchmark_inference(self, input_dim: int = 50, seq_len: int = 60, n_iters: int = 1000):
        """Benchmark CPU inference latency."""
        self.model.eval()
        self.model.cpu()

        x = torch.randn(1, seq_len, input_dim)

        # Warmup
        for _ in range(10):
            with torch.no_grad():
                self.model(x)

        t0 = _time.perf_counter()
        for _ in range(n_iters):
            with torch.no_grad():
                self.model(x)
        elapsed = (_time.perf_counter() - t0) * 1000 / n_iters  # ms per inference

        result = "PASS" if elapsed < 100 else "FAIL"
        print(f"[Inference Benchmark] {elapsed:.2f} ms/inference ({result}, target <100ms)")
        return elapsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LRPT Student Trainer")
    parser.add_argument("--config", type=str, default="cleanroom_project/configs/lrpt.yaml")
    parser.add_argument("--student-features", type=str, required=True)
    parser.add_argument("--teacher-preds", type=str, required=True)
    parser.add_argument("--mid-spread", type=str, default="")
    parser.add_argument("--save-dir", type=str, default="checkpoints/lrpt_student")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    trainer = StudentTrainerLRPT(Path(args.config))

    if args.benchmark:
        trainer.benchmark_inference()
        sys.exit(0)

    dataset = StudentDistillationDataset(
        student_features_path=Path(args.student_features),
        teacher_preds_path=Path(args.teacher_preds),
        mid_spread_path=Path(args.mid_spread) if args.mid_spread else Path(""),
        seq_len=trainer.config.get("student", {}).get("seq_len", 60),
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds = torch.utils.data.Subset(dataset, range(train_size))
    val_ds = torch.utils.data.Subset(dataset, range(train_size, train_size + val_size))

    train_loader = DataLoader(
        train_ds, batch_size=trainer.batch_size, shuffle=True, num_workers=4,
    )
    val_loader = DataLoader(
        val_ds, batch_size=trainer.batch_size, shuffle=False, num_workers=2,
    )

    trainer.train(train_loader, val_loader, Path(args.save_dir))

    # Benchmark after training
    trainer.benchmark_inference(input_dim=dataset.feature_dim)
