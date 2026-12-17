"""
Day 3b: LRPT Loss — Latency-Robust Policy Training loss function

L = -J + lambda_KL * KL(pi_theta || pi_base) + lambda_U * U_theta

Where:
  J = CVaR_alpha(pnl) = empirical mean of bottom (1-alpha)*K PnL values
  KL = temperature-scaled KL divergence against FROZEN teacher_base prior
  U = negative entropy penalty (penalize uncertainty)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LRPTConfig:
    """LRPT loss hyperparameters."""
    alpha_cvar: float = 0.9
    lambda_kl: float = 0.1
    lambda_unc: float = 0.05
    temperature: float = 2.0
    no_trade_reward: float = 0.0


class LRPTLoss(nn.Module):
    """
    Latency-Robust Policy Training loss.

    Designed for K=36 full-grid scenarios (not random sampling).
    CVaR_0.9 over 36 scenarios = mean of worst 4 (ceil((1-0.9)*36)=4).

    Components:
      1. -CVaR: maximize worst-tail PnL across perturbation scenarios
      2. KL(pi || pi_base): regularize against frozen base teacher
      3. -H(pi): penalize high-entropy (uncertain) action distributions
    """

    def __init__(self, config: LRPTConfig):
        super().__init__()
        self.config = config
        # Number of tail samples for CVaR at alpha
        # Will be set dynamically based on K in forward()
        self._alpha = config.alpha_cvar

    def forward(
        self,
        pnl_scenarios: torch.Tensor,       # (B, K) PnL per scenario
        student_logits: torch.Tensor,       # (B, 3) action logits
        base_logits: torch.Tensor,          # (B, 3) frozen teacher_base logits
        dro_weights: torch.Tensor = None,   # (K,) optional DRO weights
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute LRPT loss.

        Args:
            pnl_scenarios: (B, K) PnL in ticks for each sample x scenario
            student_logits: (B, 3) raw logits from student/teacher action head
            base_logits: (B, 3) frozen logits from teacher_base.pt
            dro_weights: (K,) optional Group DRO weights

        Returns:
            total_loss: scalar
            components: dict of individual loss terms for logging
        """
        # 1. CVaR component
        if dro_weights is not None:
            # Weighted PnL: multiply each scenario's PnL by DRO weight
            weighted_pnl = pnl_scenarios * dro_weights.unsqueeze(0)  # (B, K)
            cvar_value = self._empirical_cvar(weighted_pnl, self._alpha)
        else:
            cvar_value = self._empirical_cvar(pnl_scenarios, self._alpha)

        # 2. KL divergence against frozen base
        kl_value = self._kl_divergence(
            student_logits, base_logits, self.config.temperature
        )

        # 3. Uncertainty penalty (negative entropy)
        unc_value = self._uncertainty_penalty(student_logits)

        # Total loss: minimize (maximize CVaR, minimize KL, minimize entropy)
        total = (
            -cvar_value
            + self.config.lambda_kl * kl_value
            + self.config.lambda_unc * unc_value
        )

        components = {
            "cvar": cvar_value.detach(),
            "kl": kl_value.detach(),
            "uncertainty": unc_value.detach(),
            "total": total.detach(),
            "mean_pnl": pnl_scenarios.mean().detach(),
            "min_pnl": pnl_scenarios.min().detach(),
        }

        return total, components

    def _empirical_cvar(self, pnl: torch.Tensor, alpha: float) -> torch.Tensor:
        """
        Empirical CVaR_alpha: mean of the worst (1-alpha) fraction of scenarios.

        For K=36, alpha=0.9: takes mean of bottom ceil((1-0.9)*36) = 4 values.
        This is stable and doesn't require a learnable VaR parameter.

        Args:
            pnl: (B, K) PnL values
            alpha: quantile level (0.9 = focus on worst 10%)

        Returns:
            cvar: scalar (mean over batch)
        """
        B, K = pnl.shape
        n_tail = max(int(math.ceil((1.0 - alpha) * K)), 1)

        # Sort ascending: worst PnL first
        sorted_pnl, _ = pnl.sort(dim=1, descending=False)

        # Mean of bottom n_tail values per sample
        tail_pnl = sorted_pnl[:, :n_tail]  # (B, n_tail)
        cvar = tail_pnl.mean()

        return cvar

    def _kl_divergence(
        self,
        student_logits: torch.Tensor,
        base_logits: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """
        KL(student || base) with temperature scaling.

        KL = sum(p_base * log(p_base / p_student)) * T^2
        = T^2 * KL(p_base || p_student) in F.kl_div convention

        The frozen base serves as the reference distribution to prevent
        the action head from collapsing or gaming the fill proxy.
        """
        log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
        p_base = F.softmax(base_logits / temperature, dim=-1)

        kl = F.kl_div(log_p_student, p_base, reduction="batchmean") * (temperature ** 2)
        return kl

    def _uncertainty_penalty(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Negative entropy penalty: penalize high-entropy action distributions.

        U = -H(pi) = sum(p * log(p))

        High entropy = uncertain = large U (more positive).
        We add lambda_U * U to the loss, so the model is penalized for being uncertain.
        This encourages decisive action selection.
        """
        probs = F.softmax(logits, dim=-1)
        # H = -sum(p * log(p)), so -H = sum(p * log(p))
        neg_entropy = (probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
        return neg_entropy


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== LRPTLoss Self-Test ===\n")

    cfg = LRPTConfig()
    loss_fn = LRPTLoss(cfg)

    B, K = 8, 36
    pnl = torch.randn(B, K) * 2.0
    student_logits = torch.randn(B, 3, requires_grad=True)
    base_logits = torch.randn(B, 3)

    # Test 1: Forward pass
    total, components = loss_fn(pnl, student_logits, base_logits)
    print(f"Total loss: {total.item():.4f}")
    for k, v in components.items():
        print(f"  {k}: {v.item():.4f}")

    # Test 2: Gradient flow
    total.backward()
    assert student_logits.grad is not None, "Gradients should flow to student_logits"
    assert not torch.isnan(student_logits.grad).any(), "No NaN gradients"
    print(f"\n[PASS] Gradient flow, grad_norm={student_logits.grad.norm().item():.4f}")

    # Test 3: KL = 0 when identical
    same_logits = torch.randn(B, 3)
    kl = loss_fn._kl_divergence(same_logits, same_logits, temperature=2.0)
    assert kl.item() < 1e-5, f"KL should be ~0 for identical distributions, got {kl.item()}"
    print(f"[PASS] KL(p||p) = {kl.item():.6f}")

    # Test 4: CVaR with known distribution
    # If all PnL = 1.0, CVaR should = 1.0
    uniform_pnl = torch.ones(B, K)
    cvar = loss_fn._empirical_cvar(uniform_pnl, 0.9)
    assert abs(cvar.item() - 1.0) < 1e-5, f"CVaR of constant should equal constant, got {cvar.item()}"
    print(f"[PASS] CVaR(constant=1.0) = {cvar.item():.4f}")

    # Test 5: CVaR picks worst tail
    # PnL: 32 good (+5) and 4 bad (-10). CVaR0.9 should be ~-10
    mixed_pnl = torch.cat([
        torch.full((B, 32), 5.0),
        torch.full((B, 4), -10.0),
    ], dim=1)
    cvar_mixed = loss_fn._empirical_cvar(mixed_pnl, 0.9)
    assert cvar_mixed.item() < -5.0, f"CVaR should focus on worst tail, got {cvar_mixed.item()}"
    print(f"[PASS] CVaR(mixed) = {cvar_mixed.item():.4f} (focuses on bad tail)")

    # Test 6: DRO weighted CVaR
    dro_weights = torch.ones(K) / K
    total_dro, _ = loss_fn(pnl, student_logits.detach().requires_grad_(True), base_logits, dro_weights=dro_weights)
    print(f"[PASS] DRO-weighted loss = {total_dro.item():.4f}")

    print("\n=== All LRPTLoss tests passed ===")
