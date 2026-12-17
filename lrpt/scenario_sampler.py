"""
Day 3a: Scenario Sampler — Full omega grid with Group DRO weights

Replaces models/scenario_sampler.py with corrected parameters and DRO support.
Generates all 36 (delta, kappa, w) combinations for every training step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch


@dataclass
class ScenarioConfig:
    """Configuration for perturbation sampling."""
    delta_values: List[int] = field(default_factory=lambda: [0, 50, 100, 200])
    kappa_values: List[int] = field(default_factory=lambda: [0, 1, 2])
    w_values: List[float] = field(default_factory=lambda: [0.0, 0.5, 1.0])
    use_group_dro: bool = True
    dro_step_size: float = 0.01
    dro_weight_clip_min_factor: float = 0.1
    dro_weight_clip_max_factor: float = 10.0


class ScenarioSampler:
    """
    Generates perturbation scenarios omega=(delta, kappa, w) for LRPT.

    Key design: always uses FULL GRID (K=36) for every sample, not random K=8.
    This ensures CVaR_0.9 has enough scenarios (bottom 4 of 36) to be meaningful.

    Supports Group DRO: adversarial weight update to up-weight worst-performing
    (delta, kappa, w) groups.
    """

    def __init__(self, config: ScenarioConfig):
        self.config = config

        # Build full grid
        self._grid: List[Tuple[int, int, float]] = []
        for d in config.delta_values:
            for k in config.kappa_values:
                for w in config.w_values:
                    self._grid.append((d, k, w))

        self.n_scenarios = len(self._grid)  # 36

        # Pre-compute tensors
        self._delta_tensor = torch.tensor(
            [g[0] for g in self._grid], dtype=torch.float32
        )
        self._kappa_tensor = torch.tensor(
            [g[1] for g in self._grid], dtype=torch.float32
        )
        self._w_tensor = torch.tensor(
            [g[2] for g in self._grid], dtype=torch.float32
        )

        # DRO weights: uniform init
        self.dro_weights = np.ones(self.n_scenarios) / self.n_scenarios

    @property
    def K(self) -> int:
        return self.n_scenarios

    def full_grid(self) -> Dict[str, torch.Tensor]:
        """
        Return all 36 scenario combinations as tensors.

        Returns:
            dict with keys 'delta_ms', 'kappa_ticks', 'w_spread',
            each of shape (36,).
        """
        return {
            "delta_ms": self._delta_tensor.clone(),
            "kappa_ticks": self._kappa_tensor.clone(),
            "w_spread": self._w_tensor.clone(),
        }

    def full_grid_to_device(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """Full grid on specified device."""
        return {
            "delta_ms": self._delta_tensor.to(device),
            "kappa_ticks": self._kappa_tensor.to(device),
            "w_spread": self._w_tensor.to(device),
        }

    def get_dro_weights_tensor(self, device: torch.device) -> torch.Tensor:
        """Return DRO weights as (K,) tensor on device."""
        return torch.tensor(self.dro_weights, dtype=torch.float32, device=device)

    def update_dro_weights(self, per_group_losses: np.ndarray) -> None:
        """
        Multiplicative weight update for Group DRO.

        w_g *= exp(eta * loss_g)
        w /= sum(w)
        Clip to [min_factor/n, max_factor/n] for stability.

        Args:
            per_group_losses: (K,) array of mean losses per scenario group
        """
        if not self.config.use_group_dro:
            return

        eta = self.config.dro_step_size
        self.dro_weights *= np.exp(eta * per_group_losses)
        self.dro_weights /= self.dro_weights.sum()

        # Clip for stability
        n = self.n_scenarios
        lo = self.config.dro_weight_clip_min_factor / n
        hi = self.config.dro_weight_clip_max_factor / n
        self.dro_weights = np.clip(self.dro_weights, lo, hi)
        self.dro_weights /= self.dro_weights.sum()

    def get_group_index(self, delta: int, kappa: int, w: float) -> int:
        """Map (delta, kappa, w) triple to a flat group index."""
        for i, (d, k, ww) in enumerate(self._grid):
            if d == delta and k == kappa and abs(ww - w) < 1e-6:
                return i
        raise ValueError(f"Scenario ({delta}, {kappa}, {w}) not in grid")

    def get_scenario_label(self, idx: int) -> str:
        """Human-readable label for scenario index."""
        d, k, w = self._grid[idx]
        return f"d{d}_k{k}_w{w:.1f}"

    def __repr__(self) -> str:
        return (
            f"ScenarioSampler(K={self.n_scenarios}, "
            f"delta={self.config.delta_values}, "
            f"kappa={self.config.kappa_values}, "
            f"w={self.config.w_values}, "
            f"dro={self.config.use_group_dro})"
        )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== ScenarioSampler Self-Test ===\n")

    cfg = ScenarioConfig()
    sampler = ScenarioSampler(cfg)
    print(sampler)

    # Test grid size
    grid = sampler.full_grid()
    assert grid["delta_ms"].shape[0] == 36, f"Expected 36 scenarios, got {grid['delta_ms'].shape[0]}"
    print(f"[PASS] Grid size = {sampler.K}")

    # Test all combos present
    seen = set()
    for i in range(36):
        d = int(grid["delta_ms"][i].item())
        k = int(grid["kappa_ticks"][i].item())
        w = float(grid["w_spread"][i].item())
        seen.add((d, k, w))
    assert len(seen) == 36, f"Expected 36 unique combos, got {len(seen)}"
    print(f"[PASS] All 36 unique (delta, kappa, w) combos present")

    # Test DRO weight update
    losses = np.random.randn(36)
    sampler.update_dro_weights(losses)
    assert abs(sampler.dro_weights.sum() - 1.0) < 1e-6, "DRO weights should sum to 1"
    assert sampler.dro_weights.min() > 0, "DRO weights should be positive"
    print(f"[PASS] DRO weights updated, sum={sampler.dro_weights.sum():.6f}")

    # Test worst group gets higher weight after update
    losses_extreme = np.zeros(36)
    losses_extreme[0] = 10.0  # worst group
    sampler2 = ScenarioSampler(cfg)
    old_w0 = sampler2.dro_weights[0]
    sampler2.update_dro_weights(losses_extreme)
    assert sampler2.dro_weights[0] > old_w0, "Worst group should get higher weight"
    print(f"[PASS] Worst group weight increased: {old_w0:.4f} -> {sampler2.dro_weights[0]:.4f}")

    print("\n=== All ScenarioSampler tests passed ===")
