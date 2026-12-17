"""
Day 2: Fill Module — Market-order fill simulator with perturbation-dependent cost

Single source of truth for fills across training, backtesting, and paper trading.
All entries are market orders: p_fill = 1.0 always, cost varies with omega=(delta,kappa,w).

Cost model:
  entry_price = mid(t+delta) + dir * (spread(t+delta)/2 + kappa*tick + w*spread_0/2)
  exit_price  = mid(t+delta+hold) - dir * (spread/2 + kappa*tick + w*spread_0/2)
  pnl_ticks   = (exit - entry) * dir / tick - commission_ticks
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Perturbation:
    """Execution scenario parameters (omega)."""
    delta_ms: int      # latency delay: {0, 50, 100, 200}
    kappa_ticks: int   # queue position slippage: {0, 1, 2}
    w_spread: float    # spread cost multiplier: {0, 0.5, 1.0}


@dataclass
class FillResult:
    """Output of fill simulation for a single action."""
    fill_price: float
    execution_cost_ticks: float
    commission_ticks: float
    pnl_ticks: float
    action: int  # 0=buy, 1=sell, 2=no-trade


# ---------------------------------------------------------------------------
# Fill Module
# ---------------------------------------------------------------------------
class FillModule:
    """
    Market-order fill simulator for LRPT training and evaluation.

    Actions:
      0 = long_mkt  (buy at ask-side)
      1 = short_mkt (sell at bid-side)
      2 = no_trade  (PnL = no_trade_reward)

    All market orders fill with probability 1.0.
    Cost = kappa * tick_size + w * spread_0/2 + half_spread + commission_per_tick

    Used identically across:
      - Training (with Gumbel-Softmax action sampling)
      - Backtesting (with argmax action selection)
      - Paper trading (with argmax + fixed conservative omega)
    """

    def __init__(
        self,
        tick_size: float = 0.25,
        tick_value: float = 5.00,
        commission_per_side: float = 1.24,
        no_trade_reward: float = 0.0,
        snap_interval_ms: int = 100,
    ):
        self.tick_size = tick_size
        self.tick_value = tick_value
        # Commission in ticks (round-trip)
        self.commission_rt_ticks = (commission_per_side * 2) / tick_value
        self.no_trade_reward = no_trade_reward
        self.snap_interval_ms = snap_interval_ms

    def _delta_to_index_offset(self, delta_ms: int) -> int:
        """Convert latency delay in ms to snapshot index offset."""
        return max(delta_ms // self.snap_interval_ms, 0)

    # -------------------------------------------------------------------
    # Single-action evaluation (for backtest / paper)
    # -------------------------------------------------------------------
    def compute_fill(
        self,
        action: int,
        mid_series: np.ndarray,     # (T,) mid prices at 100ms intervals
        spread_series: np.ndarray,  # (T,) spread in ticks at 100ms intervals
        omega: Perturbation,
        hold_steps: int = 50,       # 5 seconds default hold
    ) -> FillResult:
        """
        Compute fill result for a single trade.

        Args:
            action: 0=buy, 1=sell, 2=no-trade
            mid_series: mid prices from decision time onward
            spread_series: spread in ticks from decision time onward
            omega: perturbation parameters
            hold_steps: number of 100ms steps to hold position

        Returns:
            FillResult with fill_price and pnl_ticks
        """
        if action == 2:  # no-trade
            return FillResult(
                fill_price=0.0,
                execution_cost_ticks=0.0,
                commission_ticks=0.0,
                pnl_ticks=self.no_trade_reward,
                action=2,
            )

        delta_idx = self._delta_to_index_offset(omega.delta_ms)
        entry_idx = min(delta_idx, len(mid_series) - 1)
        exit_idx = min(entry_idx + hold_steps, len(mid_series) - 1)

        mid_entry = mid_series[entry_idx]
        mid_exit = mid_series[exit_idx]
        spread_entry = spread_series[entry_idx] * self.tick_size
        spread_0 = spread_series[0] * self.tick_size

        # Direction: +1 for buy, -1 for sell
        direction = 1.0 if action == 0 else -1.0

        # Entry cost
        half_spread = spread_entry / 2.0
        kappa_cost = omega.kappa_ticks * self.tick_size
        w_cost = omega.w_spread * spread_0 / 2.0
        entry_slippage = half_spread + kappa_cost + w_cost

        entry_price = mid_entry + direction * entry_slippage

        # Exit cost (symmetric)
        spread_exit = spread_series[exit_idx] * self.tick_size
        exit_slippage = spread_exit / 2.0 + kappa_cost + w_cost
        exit_price = mid_exit - direction * exit_slippage

        # PnL in ticks
        raw_pnl_points = (exit_price - entry_price) * direction
        pnl_ticks = raw_pnl_points / self.tick_size - self.commission_rt_ticks

        execution_cost_ticks = (entry_slippage + exit_slippage) / self.tick_size

        return FillResult(
            fill_price=entry_price,
            execution_cost_ticks=execution_cost_ticks,
            commission_ticks=self.commission_rt_ticks,
            pnl_ticks=pnl_ticks,
            action=action,
        )

    # -------------------------------------------------------------------
    # Batch differentiable computation (for training)
    # -------------------------------------------------------------------
    def compute_fill_batch_torch(
        self,
        action_probs: torch.Tensor,     # (B, 3) soft action probs from Gumbel-Softmax
        mid_series: torch.Tensor,        # (B, T) mid prices at 100ms
        spread_series: torch.Tensor,     # (B, T) spread in ticks at 100ms
        omega_delta: torch.Tensor,       # (K,) or (B, K) delay in ms
        omega_kappa: torch.Tensor,       # (K,) or (B, K) queue slip in ticks
        omega_w: torch.Tensor,           # (K,) or (B, K) spread multiplier
        hold_steps: int = 50,
    ) -> torch.Tensor:
        """
        Batch differentiable fill computation for LRPT training.

        Uses soft action selection: PnL = sum_a(prob_a * pnl_a) for each scenario.

        Args:
            action_probs: (B, 3) Gumbel-Softmax probabilities [buy, sell, no-trade]
            mid_series: (B, T) mid prices from decision time
            spread_series: (B, T) spread in ticks
            omega_delta/kappa/w: (K,) perturbation values for K=36 scenarios
            hold_steps: position hold duration in 100ms steps

        Returns:
            pnl_ticks: (B, K) PnL in ticks for each sample x scenario
        """
        B = action_probs.shape[0]
        K = omega_delta.shape[0] if omega_delta.dim() == 1 else omega_delta.shape[1]
        T = mid_series.shape[1]
        device = action_probs.device

        # Ensure omega tensors are (K,) for broadcasting
        if omega_delta.dim() == 1:
            delta = omega_delta  # (K,)
            kappa = omega_kappa  # (K,)
            w = omega_w          # (K,)
        else:
            delta = omega_delta[0]  # assume same for all batch
            kappa = omega_kappa[0]
            w = omega_w[0]

        # Convert delta_ms to index offsets: (K,)
        delta_idx = (delta / self.snap_interval_ms).long().clamp(0, T - 1)
        exit_idx = (delta_idx + hold_steps).clamp(0, T - 1)

        # Gather entry and exit mid prices: (B, K)
        # mid_series: (B, T) -> expand for K scenarios
        mid_expanded = mid_series.unsqueeze(1).expand(B, K, T)  # (B, K, T)
        spread_expanded = spread_series.unsqueeze(1).expand(B, K, T)

        # Gather indices: (K,) -> (1, K, 1) -> (B, K, 1)
        entry_gather = delta_idx.unsqueeze(0).unsqueeze(-1).expand(B, K, 1)
        exit_gather = exit_idx.unsqueeze(0).unsqueeze(-1).expand(B, K, 1)

        mid_entry = mid_expanded.gather(2, entry_gather).squeeze(-1)      # (B, K)
        mid_exit = mid_expanded.gather(2, exit_gather).squeeze(-1)        # (B, K)
        spread_entry = spread_expanded.gather(2, entry_gather).squeeze(-1) * self.tick_size  # (B, K)
        spread_exit = spread_expanded.gather(2, exit_gather).squeeze(-1) * self.tick_size

        spread_0 = spread_series[:, 0:1] * self.tick_size  # (B, 1) -> broadcast to (B, K)

        # Cost components: (K,) broadcast to (B, K)
        kappa_cost = kappa.float() * self.tick_size   # (K,)
        w_cost = w.float() * spread_0 / 2.0           # (B, K)

        entry_slippage = spread_entry / 2.0 + kappa_cost.unsqueeze(0) + w_cost  # (B, K)
        exit_slippage = spread_exit / 2.0 + kappa_cost.unsqueeze(0) + w_cost    # (B, K)

        # PnL for buy (direction=+1)
        buy_entry = mid_entry + entry_slippage
        buy_exit = mid_exit - exit_slippage
        buy_pnl = (buy_exit - buy_entry) / self.tick_size - self.commission_rt_ticks  # (B, K)

        # PnL for sell (direction=-1)
        sell_entry = mid_entry - entry_slippage
        sell_exit = mid_exit + exit_slippage
        sell_pnl = (sell_entry - sell_exit) / self.tick_size - self.commission_rt_ticks  # (B, K)

        # PnL for no-trade
        nt_pnl = torch.full((B, K), self.no_trade_reward, device=device, dtype=mid_series.dtype)

        # Soft action weighting: PnL = p_buy * buy_pnl + p_sell * sell_pnl + p_nt * nt_pnl
        p_buy = action_probs[:, 0:1]   # (B, 1)
        p_sell = action_probs[:, 1:2]  # (B, 1)
        p_nt = action_probs[:, 2:3]    # (B, 1)

        pnl = p_buy * buy_pnl + p_sell * sell_pnl + p_nt * nt_pnl  # (B, K)

        return pnl

    # -------------------------------------------------------------------
    # Gumbel-Softmax action sampling
    # -------------------------------------------------------------------
    @staticmethod
    def gumbel_softmax_sample(
        logits: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
    ) -> torch.Tensor:
        """
        Sample actions using Gumbel-Softmax for differentiable discrete action selection.

        Args:
            logits: (B, 3) raw action logits [buy, sell, no-trade]
            tau: temperature (anneal from 2.0 -> 0.5 during training)
            hard: if True, use straight-through estimator

        Returns:
            action_probs: (B, 3) soft or hard action probabilities
        """
        return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== FillModule Self-Test ===\n")

    fm = FillModule()

    # Test 1: No-trade = zero PnL
    result = fm.compute_fill(
        action=2,
        mid_series=np.array([20000.0] * 100),
        spread_series=np.array([1.0] * 100),
        omega=Perturbation(delta_ms=0, kappa_ticks=0, w_spread=0),
    )
    assert result.pnl_ticks == 0.0, f"No-trade PnL should be 0, got {result.pnl_ticks}"
    print(f"[PASS] No-trade PnL = {result.pnl_ticks}")

    # Test 2: Cost monotonic in kappa
    pnls = []
    for k in [0, 1, 2]:
        r = fm.compute_fill(
            action=0,
            mid_series=np.linspace(20000, 20010, 100),  # upward trend
            spread_series=np.array([1.0] * 100),
            omega=Perturbation(delta_ms=0, kappa_ticks=k, w_spread=0),
        )
        pnls.append(r.pnl_ticks)
    assert pnls[0] >= pnls[1] >= pnls[2], f"PnL should decrease with kappa: {pnls}"
    print(f"[PASS] PnL monotonic in kappa: {[f'{p:.2f}' for p in pnls]}")

    # Test 3: Cost monotonic in w
    pnls_w = []
    for w in [0.0, 0.5, 1.0]:
        r = fm.compute_fill(
            action=0,
            mid_series=np.linspace(20000, 20010, 100),
            spread_series=np.array([1.0] * 100),
            omega=Perturbation(delta_ms=0, kappa_ticks=0, w_spread=w),
        )
        pnls_w.append(r.pnl_ticks)
    assert pnls_w[0] >= pnls_w[1] >= pnls_w[2], f"PnL should decrease with w: {pnls_w}"
    print(f"[PASS] PnL monotonic in w: {[f'{p:.2f}' for p in pnls_w]}")

    # Test 4: Gradient flow (batch)
    print("\n--- Batch Gradient Test ---")
    logits = torch.randn(4, 3, requires_grad=True)
    action_probs = FillModule.gumbel_softmax_sample(logits, tau=1.0)
    mid = torch.linspace(20000, 20010, 100).unsqueeze(0).expand(4, -1)
    spread = torch.ones(4, 100)
    omega_d = torch.tensor([0, 50, 100, 200], dtype=torch.float32)
    omega_k = torch.tensor([0, 0, 1, 1], dtype=torch.float32)
    omega_w_t = torch.tensor([0, 0.5, 0.5, 1.0], dtype=torch.float32)

    pnl = fm.compute_fill_batch_torch(
        action_probs=action_probs,
        mid_series=mid,
        spread_series=spread,
        omega_delta=omega_d,
        omega_kappa=omega_k,
        omega_w=omega_w_t,
    )
    loss = -pnl.mean()
    loss.backward()
    assert logits.grad is not None and not torch.isnan(logits.grad).any(), "Gradients should flow without NaN"
    print(f"[PASS] Gradients flow, shape={pnl.shape}, loss={loss.item():.4f}")
    print(f"       Grad norm: {logits.grad.norm().item():.6f}")

    print("\n=== All FillModule tests passed ===")
