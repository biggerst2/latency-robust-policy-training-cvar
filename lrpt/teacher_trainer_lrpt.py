"""
Day 4: Teacher Trainer LRPT — Two-phase teacher training

Phase 1: Use existing teacher_trainer.py to train base model -> teacher_base.pt
Phase 2: This module — add action head, train with LRPT loss using
         frozen teacher_base.pt as KL prior.

Only trains action head (+ optionally last N transformer layers).
Base heads (quantiles, stop_run, direction) are frozen.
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
from torch.utils.data import Dataset, DataLoader
import yaml

# Add parent for model imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from models.teacher_model import TeacherModelLRPT
from lrpt.fill_module import FillModule
from lrpt.scenario_sampler import ScenarioSampler, ScenarioConfig
from lrpt.lrpt_loss import LRPTLoss, LRPTConfig


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class LRPTTeacherDataset(Dataset):
    """
    Dataset for LRPT teacher training.

    Loads pre-cached WorldState data from parquet (Day 1 output).
    Each sample: (feature_sequence, mid_series, spread_series, labels)
    """

    def __init__(
        self,
        cache_dir: Path,
        seq_len: int = 256,
        fill_horizon: int = 100,  # 10 seconds of 100ms snapshots
        feature_dim: int = 500,
    ):
        self.seq_len = seq_len
        self.fill_horizon = fill_horizon
        self.feature_dim = feature_dim

        # Load all cached parquet files
        cache_dir = Path(cache_dir)
        parquet_files = sorted(cache_dir.glob("ws_cache_*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No ws_cache_*.parquet files in {cache_dir}")

        dfs = [pd.read_parquet(f) for f in parquet_files]
        self.data = pd.concat(dfs, ignore_index=True)
        print(f"[LRPTTeacherDataset] Loaded {len(self.data):,} snapshots from {len(parquet_files)} files")

        # Extract arrays
        feat_cols = [f"feat_{i:03d}" for i in range(feature_dim)]
        available_cols = [c for c in feat_cols if c in self.data.columns]
        self.feature_dim = len(available_cols)

        self.features = self.data[available_cols].values.astype(np.float32)
        self.mids = self.data["mid"].values.astype(np.float64)
        self.spreads = self.data["spread_ticks"].values.astype(np.float64)

        # Forward returns for labels (compute from mid series)
        # fwd_ret_50 = mid[t+50] - mid[t] in ticks
        n = len(self.mids)
        self.fwd_ret = np.zeros(n, dtype=np.float32)
        for i in range(n - fill_horizon):
            self.fwd_ret[i] = (self.mids[i + fill_horizon] - self.mids[i]) / 0.25  # in ticks

        # Direction labels: 0=neutral, 1=up, 2=down
        self.direction = np.zeros(n, dtype=np.int64)
        self.direction[self.fwd_ret > 2.0] = 1   # >2 ticks up
        self.direction[self.fwd_ret < -2.0] = 2   # >2 ticks down

        # Valid indices: need seq_len past + fill_horizon future
        self.valid_start = seq_len
        self.valid_end = n - fill_horizon

    def __len__(self):
        return max(0, self.valid_end - self.valid_start)

    def __getitem__(self, idx):
        i = self.valid_start + idx

        # Feature sequence: [i-seq_len : i]
        x = self.features[i - self.seq_len: i]  # (seq_len, feat_dim)

        # Mid and spread series for fill module: [i : i+fill_horizon]
        mid_series = self.mids[i: i + self.fill_horizon]  # (fill_horizon,)
        spread_series = self.spreads[i: i + self.fill_horizon]  # (fill_horizon,)

        # Labels
        direction = self.direction[i]

        return (
            torch.from_numpy(x),
            torch.from_numpy(mid_series.copy()).float(),
            torch.from_numpy(spread_series.copy()).float(),
            torch.tensor(direction, dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class TeacherTrainerLRPT:
    """
    LRPT Phase 2 teacher training.

    Loads teacher_base.pt (from Phase 1), adds action head, trains with LRPT loss.
    Base heads are frozen. KL regularizer uses frozen teacher_base as prior.
    """

    def __init__(self, config_path: Path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[TeacherTrainerLRPT] Device: {self.device}")

        teacher_cfg = self.config.get("teacher", {})
        lrpt_cfg = self.config.get("lrpt", {})
        train_cfg = self.config.get("training", {})
        scenario_cfg = self.config.get("scenarios", {})

        input_dim = teacher_cfg.get("input_dim", 500)
        seq_len = teacher_cfg.get("seq_len", 256)

        # Initialize LRPT model
        self.model = TeacherModelLRPT(
            input_dim=input_dim,
            d_model=teacher_cfg.get("d_model", 256),
            nhead=teacher_cfg.get("nhead", 8),
            num_layers=teacher_cfg.get("num_layers", 6),
            dropout=teacher_cfg.get("dropout", 0.1),
            seq_len=seq_len,
        ).to(self.device)

        # Frozen base model (KL prior)
        self.base_model = TeacherModelLRPT(
            input_dim=input_dim,
            d_model=teacher_cfg.get("d_model", 256),
            nhead=teacher_cfg.get("nhead", 8),
            num_layers=teacher_cfg.get("num_layers", 6),
            dropout=teacher_cfg.get("dropout", 0.1),
            seq_len=seq_len,
        ).to(self.device)
        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad = False

        # Components
        self.fill_module = FillModule(
            tick_size=0.25,
            tick_value=5.00,
            commission_per_side=1.24,
            no_trade_reward=lrpt_cfg.get("no_trade_reward", 0.0),
        )
        self.scenario_sampler = ScenarioSampler(ScenarioConfig(**scenario_cfg))
        self.lrpt_loss_fn = LRPTLoss(LRPTConfig(**lrpt_cfg))

        # Freeze base heads if configured
        if teacher_cfg.get("freeze_base", True):
            self._freeze_base_heads()

        # Optimizer (only trainable parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=train_cfg.get("lr", 1e-4),
            weight_decay=train_cfg.get("weight_decay", 0.01),
        )
        self.scaler = torch.amp.GradScaler("cuda") if train_cfg.get("amp", True) and self.device.type == "cuda" else None
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=5
        )

        # Gumbel-Softmax temperature schedule
        self.gumbel_tau = train_cfg.get("gumbel_tau_start", 2.0)
        self.gumbel_tau_end = train_cfg.get("gumbel_tau_end", 0.5)
        self.gumbel_anneal_epochs = train_cfg.get("gumbel_tau_anneal_epochs", 15)

        # Training config
        self.max_epochs = train_cfg.get("max_epochs", 30)
        self.patience = train_cfg.get("patience", 5)
        self.grad_clip = train_cfg.get("gradient_clip", 1.0)
        self.batch_size = train_cfg.get("batch_size", 64)

    def _freeze_base_heads(self):
        """Freeze embedding, transformer, and base heads. Only action head is trainable."""
        for name, param in self.model.named_parameters():
            if "head_action" not in name:
                param.requires_grad = False
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        print(f"[TeacherTrainerLRPT] Frozen base heads. Trainable: {n_trainable:,} / {n_total:,}")

    def load_base_checkpoint(self, path: Path):
        """Load teacher_base.pt for both active model and frozen prior."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        # Load into both models (base heads will match, action head will be random)
        missing_active, _ = self.model.load_state_dict(state, strict=False)
        missing_base, _ = self.base_model.load_state_dict(state, strict=False)
        print(f"[TeacherTrainerLRPT] Loaded base checkpoint from {path}")
        if missing_active:
            print(f"  Missing keys in active model (expected for action head): {missing_active}")

    def _update_gumbel_tau(self, epoch: int):
        """Linear annealing of Gumbel-Softmax temperature."""
        if epoch >= self.gumbel_anneal_epochs:
            self.gumbel_tau = self.gumbel_tau_end
        else:
            frac = epoch / self.gumbel_anneal_epochs
            tau_start = self.gumbel_tau_end + (2.0 - self.gumbel_tau_end)  # reset to start
            self.gumbel_tau = 2.0 - frac * (2.0 - self.gumbel_tau_end)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Single LRPT training epoch."""
        self.model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        omega_grid = self.scenario_sampler.full_grid_to_device(self.device)
        dro_weights = self.scenario_sampler.get_dro_weights_tensor(self.device)

        for features, mid_series, spread_series, direction in dataloader:
            features = features.to(self.device)
            mid_series = mid_series.to(self.device)
            spread_series = spread_series.to(self.device)
            direction = direction.to(self.device)

            self.optimizer.zero_grad()

            use_amp = self.scaler is not None
            with torch.amp.autocast("cuda", enabled=use_amp):
                # Forward pass
                output = self.model(features)

                # Action logits at last time step
                action_logits = output["action_logits"][:, -1, :]  # (B, 3)

                # Gumbel-Softmax action sampling
                action_probs = FillModule.gumbel_softmax_sample(
                    action_logits, tau=self.gumbel_tau
                )

                # Compute PnL across 36 scenarios
                pnl = self.fill_module.compute_fill_batch_torch(
                    action_probs=action_probs,
                    mid_series=mid_series,
                    spread_series=spread_series,
                    omega_delta=omega_grid["delta_ms"],
                    omega_kappa=omega_grid["kappa_ticks"],
                    omega_w=omega_grid["w_spread"],
                )  # (B, 36)

                # Frozen base logits for KL
                with torch.no_grad():
                    base_out = self.base_model(features)
                    base_action_logits = base_out["action_logits"][:, -1, :]

                # LRPT loss
                lrpt_loss, lrpt_components = self.lrpt_loss_fn(
                    pnl_scenarios=pnl,
                    student_logits=action_logits,
                    base_logits=base_action_logits,
                    dro_weights=dro_weights,
                )

            # Backward
            if self.scaler is not None:
                self.scaler.scale(lrpt_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.grad_clip,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                lrpt_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.grad_clip,
                )
                self.optimizer.step()

            # Log
            epoch_losses["total"] += lrpt_loss.item()
            for k, v in lrpt_components.items():
                epoch_losses[k] += v.item()

            # Track action distribution
            with torch.no_grad():
                probs = torch.softmax(action_logits, dim=-1).mean(dim=0)
                epoch_losses["p_buy"] += probs[0].item()
                epoch_losses["p_sell"] += probs[1].item()
                epoch_losses["p_nt"] += probs[2].item()

            n_batches += 1

        self.scheduler.step()

        # Average
        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validation with full scenario grid."""
        self.model.eval()
        val_losses = defaultdict(float)
        n_batches = 0
        all_pnl = []

        omega_grid = self.scenario_sampler.full_grid_to_device(self.device)

        with torch.no_grad():
            for features, mid_series, spread_series, direction in dataloader:
                features = features.to(self.device)
                mid_series = mid_series.to(self.device)
                spread_series = spread_series.to(self.device)

                output = self.model(features)
                action_logits = output["action_logits"][:, -1, :]

                # Hard action selection for validation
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
                all_pnl.append(pnl.cpu())

                base_out = self.base_model(features)
                base_logits = base_out["action_logits"][:, -1, :]

                loss, components = self.lrpt_loss_fn(
                    pnl, action_logits, base_logits
                )
                val_losses["total"] += loss.item()
                for k, v in components.items():
                    val_losses[k] += v.item()

                n_batches += 1

        all_pnl = torch.cat(all_pnl, dim=0)
        val_losses["mean_pnl_all"] = all_pnl.mean().item()
        val_losses["min_pnl_all"] = all_pnl.min().item()

        return {k: v / max(n_batches, 1) if k not in ("mean_pnl_all", "min_pnl_all") else v
                for k, v in val_losses.items()}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_dir: Path,
    ):
        """Full training loop with early stopping."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.max_epochs):
            t0 = _time.perf_counter()
            self._update_gumbel_tau(epoch)

            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            elapsed = _time.perf_counter() - t0

            # Print
            print(
                f"Epoch {epoch + 1}/{self.max_epochs} "
                f"({elapsed:.1f}s) tau={self.gumbel_tau:.2f} | "
                f"train_loss={train_metrics['total']:.4f} "
                f"cvar={train_metrics.get('cvar', 0):.4f} "
                f"kl={train_metrics.get('kl', 0):.4f} | "
                f"val_loss={val_metrics['total']:.4f} "
                f"val_pnl={val_metrics.get('mean_pnl_all', 0):.4f} | "
                f"p_buy={train_metrics.get('p_buy', 0):.2f} "
                f"p_sell={train_metrics.get('p_sell', 0):.2f} "
                f"p_nt={train_metrics.get('p_nt', 0):.2f}"
            )

            # Check for collapse
            p_max = max(
                train_metrics.get("p_buy", 0),
                train_metrics.get("p_sell", 0),
                train_metrics.get("p_nt", 0),
            )
            if p_max > 0.90:
                print(f"  WARNING: Action distribution collapsed (max_prob={p_max:.2f})")

            # Early stopping
            if val_metrics["total"] < best_val_loss:
                best_val_loss = val_metrics["total"]
                patience_counter = 0
                self.save_checkpoint(
                    save_dir / "teacher_lrpt_best.pt", epoch, val_metrics["total"]
                )
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # DRO weight update
            if self.scenario_sampler.config.use_group_dro:
                # Use validation PnL per scenario for DRO update
                per_group = val_metrics.get("per_group_losses", np.zeros(36))
                if hasattr(per_group, "__len__") and len(per_group) == 36:
                    self.scenario_sampler.update_dro_weights(per_group)

        # Save final
        self.save_checkpoint(
            save_dir / "teacher_lrpt_final.pt", epoch, val_metrics.get("total", 0)
        )

    def save_checkpoint(self, path: Path, epoch: int, val_loss: float):
        """Save model checkpoint."""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "gumbel_tau": self.gumbel_tau,
            },
            path,
        )
        print(f"  Saved checkpoint -> {path}")

    def export_teacher_predictions(
        self,
        dataloader: DataLoader,
        output_path: Path,
    ):
        """
        Pre-compute teacher predictions for student distillation.
        Saves action_logits + base head logits at each timestep.
        """
        self.model.eval()
        records = []

        with torch.no_grad():
            for features, mid_series, spread_series, direction in dataloader:
                features = features.to(self.device)
                output = self.model(features)

                # Last timestep predictions
                action = output["action_logits"][:, -1, :].cpu().numpy()
                direction_logits = output["direction_logits"][:, -1, :].cpu().numpy()
                stop_run = output["stop_run_prob"][:, -1, :].cpu().numpy()
                quantiles = output["return_quantiles"][:, -1, :].cpu().numpy()

                for b in range(action.shape[0]):
                    rec = {
                        "action_logit_0": action[b, 0],
                        "action_logit_1": action[b, 1],
                        "action_logit_2": action[b, 2],
                        "stop_run_logit": stop_run[b, 0],
                    }
                    for j in range(3):
                        rec[f"dir_{j}"] = direction_logits[b, j]
                    for j in range(quantiles.shape[1]):
                        rec[f"quantile_{j}"] = quantiles[b, j]
                    records.append(rec)

        df = pd.DataFrame(records)
        df.to_parquet(output_path, index=False)
        print(f"[TeacherTrainerLRPT] Exported {len(df):,} teacher predictions -> {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LRPT Teacher Trainer (Phase 2)")
    parser.add_argument("--config", type=str, default="cleanroom_project/configs/lrpt.yaml")
    parser.add_argument("--cache-dir", type=str, required=True, help="WorldState cache directory")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Phase 1 teacher_base.pt")
    parser.add_argument("--save-dir", type=str, default="checkpoints/lrpt_teacher")
    args = parser.parse_args()

    trainer = TeacherTrainerLRPT(Path(args.config))

    if args.base_checkpoint:
        trainer.load_base_checkpoint(Path(args.base_checkpoint))

    dataset = LRPTTeacherDataset(
        cache_dir=Path(args.cache_dir),
        seq_len=trainer.config.get("teacher", {}).get("seq_len", 256),
        feature_dim=trainer.config.get("teacher", {}).get("input_dim", 500),
    )

    # Split: 80% train, 20% val (temporal)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds = torch.utils.data.Subset(dataset, range(train_size))
    val_ds = torch.utils.data.Subset(dataset, range(train_size, train_size + val_size))

    train_loader = DataLoader(
        train_ds, batch_size=trainer.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=trainer.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    trainer.train(train_loader, val_loader, Path(args.save_dir))
