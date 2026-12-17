"""
Integration test: validates the full LRPT pipeline end-to-end.

Creates a StudentModelLRPT with random weights, runs it through:
1. FillModule (cost computation across 36 scenarios)
2. LRPTLoss (CVaR + KL + entropy)
3. StressBacktester (backtest over synthetic data)
4. LRPTInferenceEngine (live inference simulation)
5. LRPTPaperDashboard (session stats generation)

No real data or trained models required.
"""
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.student_model import StudentModelLRPT
from lrpt.fill_module import FillModule, Perturbation
from lrpt.scenario_sampler import ScenarioSampler, ScenarioConfig
from lrpt.lrpt_loss import LRPTLoss, LRPTConfig
from lrpt.inference_engine_lrpt import LRPTInferenceEngine


def main():
    print("=" * 60)
    print(" LRPT Integration Test")
    print("=" * 60)
    n_passed = 0
    n_tests = 0

    # ---------------------------------------------------------------
    # Setup: Create temp model & config
    # ---------------------------------------------------------------
    tmpdir = tempfile.mkdtemp()
    model = StudentModelLRPT(input_dim=50, seq_len=60)
    model_path = os.path.join(tmpdir, "student_lrpt.pt")
    torch.save({"model_state_dict": model.state_dict()}, model_path)

    config = {
        "student": {"input_dim": 50, "seq_len": 60, "d_model": 64},
        "scenarios": {
            "delta_values": [0, 50, 100, 200],
            "kappa_values": [0, 1, 2],
            "w_values": [0.0, 0.5, 1.0],
            "use_group_dro": True,
            "dro_step_size": 0.01,
        },
        "gates": {
            "min_net_per_trade_ticks": 0.10,
            "min_cvar_09": -0.20,
            "max_latency_drop_pct": 0.30,
            "min_worst_session_pnl": 0.0,
            "max_calibration_error": 0.10,
        },
        "paper": {"default_omega": {"delta_ms": 100, "kappa_ticks": 1, "w_spread": 0.5}},
    }
    config_path = os.path.join(tmpdir, "lrpt.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    # ---------------------------------------------------------------
    # Test 1: FillModule batch + ScenarioSampler grid
    # ---------------------------------------------------------------
    n_tests += 1
    print("\n[Test 1] FillModule batch x 36 scenarios...")
    try:
        fm = FillModule()
        sampler = ScenarioSampler(ScenarioConfig())
        grid = sampler.full_grid()

        B = 8
        logits = torch.randn(B, 3, requires_grad=True)
        action_probs = FillModule.gumbel_softmax_sample(logits, tau=1.0)
        mid = torch.linspace(20000, 20010, 100).unsqueeze(0).expand(B, -1)
        spread = torch.ones(B, 100)

        pnl = fm.compute_fill_batch_torch(
            action_probs=action_probs,
            mid_series=mid,
            spread_series=spread,
            omega_delta=grid["delta_ms"],
            omega_kappa=grid["kappa_ticks"],
            omega_w=grid["w_spread"],
        )
        assert pnl.shape == (B, 36), f"Expected (8,36) got {pnl.shape}"
        loss = -pnl.mean()
        loss.backward()
        assert logits.grad is not None
        print(f"  PnL shape: {pnl.shape}, loss: {loss.item():.4f}")
        print("  [PASS]")
        n_passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")

    # ---------------------------------------------------------------
    # Test 2: LRPTLoss on batch PnL
    # ---------------------------------------------------------------
    n_tests += 1
    print("\n[Test 2] LRPTLoss on (B, 36) PnL...")
    try:
        loss_cfg = LRPTConfig(alpha_cvar=0.9, lambda_kl=0.1, lambda_unc=0.05)
        loss_fn = LRPTLoss(loss_cfg)
        logits2 = torch.randn(B, 3, requires_grad=True)
        teacher_logits = torch.randn(B, 3).detach()
        pnl_fake = torch.randn(B, 36, requires_grad=True)

        total_loss, components = loss_fn(pnl_fake, logits2, teacher_logits)
        total_loss.backward()
        assert logits2.grad is not None, "Gradients should flow to student logits"
        assert pnl_fake.grad is not None
        print(f"  total: {components['total'].item():.4f}, "
              f"cvar: {components['cvar'].item():.4f}, "
              f"kl: {components['kl'].item():.4f}")
        print("  [PASS]")
        n_passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")

    # ---------------------------------------------------------------
    # Test 3: StressBacktester on synthetic data
    # ---------------------------------------------------------------
    n_tests += 1
    print("\n[Test 3] StressBacktester on synthetic data...")
    try:
        from lrpt.backtest_stress import StressBacktester
        bt = StressBacktester(config_path=config_path, model_path=model_path)

        N = 500
        features = np.random.randn(N, 50).astype(np.float32)
        mids = np.linspace(20000, 20050, N).astype(np.float64)
        spreads = np.ones(N, dtype=np.float64)
        timestamps = np.arange(N, dtype=np.int64) * 1_000_000_000
        dates = np.array(["2025-01-02"] * N)

        results = bt.run_backtest(
            features=features,
            mid_series=mids,
            spread_series=spreads,
            timestamps_ns=timestamps,
            dates=dates,
            seq_len=60,
            fill_horizon=10,
            trade_interval=30,
        )
        gate = bt.check_gate(results)
        print(f"  Trades: {len(results['trades'])}")
        print(f"  Gate: {gate.passed} (net={gate.net_per_trade_ticks:+.3f}, "
              f"CVaR={gate.cvar_09:+.3f})")
        print("  [PASS]")
        n_passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")

    # ---------------------------------------------------------------
    # Test 4: InferenceEngine streaming
    # ---------------------------------------------------------------
    n_tests += 1
    print("\n[Test 4] InferenceEngine streaming (100 steps)...")
    try:
        engine = LRPTInferenceEngine(
            config_path=config_path,
            model_path=model_path,
            confidence_threshold=0.0,  # accept everything for test
        )
        engine.warmup(np.random.randn(60, 50).astype(np.float32))

        actions_seen = set()
        latencies = []
        for i in range(100):
            r = engine.update(
                features=np.random.randn(50).astype(np.float32),
                mid_price=20000.0 + i * 0.1,
                spread_ticks=1.0,
            )
            actions_seen.add(r.action)
            if r.latency_ms > 0:
                latencies.append(r.latency_ms)

        stats = engine.get_session_stats()
        bench = engine.benchmark_latency(n_iterations=50)
        print(f"  Actions seen: {actions_seen}")
        print(f"  Trades: {stats['n_trades']}, avg latency: {np.mean(latencies):.1f}ms")
        print(f"  Benchmark p99: {bench['p99_ms']:.1f}ms (<100ms: {bench['pass']})")
        assert bench["pass"], f"Latency p99 too high: {bench['p99_ms']:.1f}ms"
        print("  [PASS]")
        n_passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")

    # ---------------------------------------------------------------
    # Test 5: Dashboard session stats (no display)
    # ---------------------------------------------------------------
    n_tests += 1
    print("\n[Test 5] Dashboard session generation...")
    try:
        from lrpt.dashboard import LRPTPaperDashboard

        engine2 = LRPTInferenceEngine(
            config_path=config_path,
            model_path=model_path,
            confidence_threshold=0.0,
        )
        engine2.warmup(np.random.randn(60, 50).astype(np.float32))
        dashboard = LRPTPaperDashboard(engine2)

        for i in range(30):
            r = engine2.update(
                features=np.random.randn(50).astype(np.float32),
                mid_price=20000.0 + i * 0.25,
                spread_ticks=1.0,
            )
            dashboard.on_inference(r)
            if r.action != 2:
                engine2.record_fill(r.estimated_pnl_ticks)
                dashboard.on_fill(r.estimated_pnl_ticks)

        # Render without clearing screen
        rendered = dashboard.render()
        assert "P&L" in rendered
        assert "Latency" in rendered
        assert "Action Distribution" in rendered

        # Save session
        session_dir = os.path.join(tmpdir, "session_output")
        dashboard.save_session(session_dir)
        assert os.path.exists(os.path.join(session_dir, "session_stats.json"))
        assert os.path.exists(os.path.join(session_dir, "trade_log.json"))
        print(f"  Dashboard rendered: {len(rendered)} chars")
        print(f"  Session saved to {session_dir}")
        print("  [PASS]")
        n_passed += 1
    except Exception as e:
        print(f"  [FAIL] {e}")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    status = "ALL PASSED" if n_passed == n_tests else "SOME FAILED"
    print(f" Results: {n_passed}/{n_tests} passed — {status}")
    print("=" * 60)

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)

    return n_passed == n_tests


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
