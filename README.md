# Latency-robust policy training with a CVaR loss

## What it is

A training method I built in February and March 2026 for short-horizon Nasdaq-100 futures (NQ) trading decisions. Instead of training a model to predict returns and then hoping the predictions survive execution, the policy is trained directly on simulated trade PnL under a grid of execution scenarios: order latency, queue-position slippage and spread widening. The loss maximises the conditional value at risk (CVaR) of that PnL across scenarios, so the policy is pushed towards trades that still pay in the bad execution cases. I call it LRPT (latency-robust policy training).

It has two models: a causal transformer teacher on order-book features and a small CNN-LSTM student for low-latency inference, distilled from the teacher. The `scripts/live/` folder holds the inference servers that ran the student and a LightGBM model behind a TCP socket for a trading platform.

The LRPT stress gate failed. See "What I ran and what happened".

## Architecture

### Loss (`lrpt/lrpt_loss.py`, `lrpt/fill_module.py`, `lrpt/scenario_sampler.py`)

```
L = -CVaR_alpha(PnL over K scenarios) + lambda_KL * T^2 * KL(pi_base || pi_theta) + lambda_U * (-H(pi_theta))
```

- **Scenarios.** The full grid of `delta` (latency 0, 50, 100, 200 ms) x `kappa` (0, 1, 2 ticks of queue slippage) x `w` (0, 0.5, 1.0 times the initial spread as extra cost) = K = 36 scenarios for every sample, not a random subset. Optional Group DRO weights up-weight the worst-performing scenario groups (step 0.01, weights clipped to 0.1x to 10x).
- **Fills.** Every entry is a market order. `entry = mid(t+delta) + dir * (spread(t+delta)/2 + kappa*tick + w*spread0/2)`, the exit is the mirror image after the hold period, and PnL is in ticks after a commission of 0.496 ticks round trip.
- **Differentiable action.** The action logits (buy, sell, no trade) go through Gumbel-softmax (temperature annealed from 2.0 to 0.5 over 15 epochs). Scenario PnL is the probability-weighted sum over the three actions, so the gradient of CVaR reaches the policy.
- **CVaR.** Empirical: sort each sample's 36 PnLs and average the worst `ceil((1-alpha)*36)`. With `alpha` 0.9 that is the worst 4; the config I trained with uses `alpha` 0.7, the worst 11.
- **Regularisers.** Temperature-2 KL to a frozen copy of the supervised teacher (the "base" prior, weight 0.05 in the config) so the action head cannot collapse or game the fill model, and a negative-entropy penalty (0.05) for decisive actions. A no-trade reward of -0.05 discourages a policy that never trades.

### Teacher (`models/teacher_model.py`, `TeacherModelLRPT`)

`Linear(input_dim, 256)` scaled by sqrt(256), sinusoidal positional encoding, then `nn.TransformerEncoder` with 6 pre-norm layers, 8 heads of width 32, feed-forward 1024, dropout 0.1, and a causal (upper-triangular) attention mask. Sequence length 256 steps of 100 ms (25.6 s). Supervised heads on every position: 10 return-quantile logits, a stop-run logit (`256 -> 64 -> 1`) and 3 direction logits. Training is two-phase: first the supervised heads (saved as the base), then a small action head trained with the LRPT loss against the frozen base.

The action head `ActionHeadMLP` (`14 -> 32 -> 16 -> 3`, 1,059 parameters) deliberately does not see the encoder's hidden state. It takes only the detached softmax of the direction and quantile heads and the stop-run sigmoid. I made that change after finding that the 256-dimensional hidden state collapsed on out-of-time data while the relative head probabilities stayed meaningful.

Parameter count by arithmetic: **4.80 M** with the configured `input_dim` 152 (789,760 per encoder layer, 12 d^2 + 13 d), or 4.89 M with the 500-feature default. The docstring says about 6 M.

### Student (`models/student_model.py`, `StudentModelLRPT`)

Input `[B, 60, 50]`: 60 one-second bars of 50 top-of-book features. `Conv1d(50,32,k3) - BatchNorm - ReLU - Conv1d(32,64,k3) - BatchNorm - ReLU`, a single-layer LSTM with hidden size 64, the last step through a `Linear(64,32)` bottleneck with dropout 0.2, then heads matching the teacher (10 quantiles, stop-run, 3-class direction) and the same 14-input action head. **50,161 parameters**, which matches the count the inference server logged when it loaded the trained checkpoint. Distillation loss: `0.7 * T^2 * KL(teacher actions || student actions) + 0.2 * CE(direction labels) + 0.1 * LRPT loss` over the same 36 scenarios.

`lrpt/horizon_sweep.py` also has a one-layer `TinyTransformer` (`d_model` 32, 2 heads, feed-forward 64, pre-norm, about 10 k parameters) and a small MLP, compared against ridge regression by rank IC at several holding horizons.

### Inference servers (`scripts/live/`)

- `nq_inference_server.py`: loads a 10-minute and a 2-minute student, keeps the trading platform's reported position as the source of truth, applies `lrpt/production_policy.py` (a 10-minute core model and a 2-minute sidecar with daily trade and loss caps, session filters and an opposite-direction flatten rule) and a `SafetyBrakeManager` that halts trading on a falling rolling IC or a loss streak. Newline-delimited JSON over a localhost TCP socket.
- `nq_lgbm_server.py`: the same protocol with a LightGBM model on 37 streaming features from 100 ms bars, deciding every 100 bars. Logged inference latency was 0.7 to 0.9 ms per decision.
- `databento_lgbm_server.py`: the same, fed directly from a live market data stream.
- `deploy_nq_student.py`: the real-time 50-feature L1 calculator, the safety brakes and a stand-alone runner with paper and broker (Interactive Brokers API) modes.

## What I ran and what happened

I trained the teacher and student on NQ data from September 2025 and January 2026, with out-of-time splits between the two periods, and the student gate (`lrpt/student_oos_gate.py`) uses 8 trading days from February 2026. The student checkpoint that went into the server had a validation rank IC of 0.033 (logged when the server loaded it). That is a weak signal.

The LRPT stress backtest, scored against the gates in `configs/lrpt.yaml`, failed (`results/stress/gate_report.txt`):

- the policy traded 143 times in about 1.0 million decision points, almost always short;
- net PnL per trade was -47 ticks against a gate of +0.10;
- CVaR at 0.9 was -175 ticks against a gate of -0.20;
- calibration error was 58 % against a gate of 10 %;
- every one of the 36 execution scenarios lost money, from -29 ticks per trade with no latency or extra cost to -65 ticks at the worst.

So the CVaR objective did what it was asked, it made the policy trade very rarely, but the few trades it kept had no edge after costs. The production policy file records a short positive check on 8 February days (48 trades for the 10-minute model). Eight days is far too short to be evidence, and no later record of mine confirms it, so I do not count it as a result.

## Repository layout

```
lrpt/lrpt_loss.py            CVaR + KL + entropy loss, with self-tests
lrpt/fill_module.py          market-order fill model under latency, slippage and spread scenarios
lrpt/scenario_sampler.py     36-scenario grid and Group DRO weights
lrpt/teacher_trainer_lrpt.py two-phase teacher training
lrpt/student_trainer_lrpt.py teacher-to-student distillation with the LRPT term
lrpt/run_stress_backtest.py, backtest_stress.py   stress backtest and gates
lrpt/student_oos_gate.py     out-of-sample gate for the student
lrpt/production_policy.py    10-minute core plus 2-minute sidecar decision policy
lrpt/horizon_sweep.py        ridge vs MLP vs tiny transformer across horizons
lrpt/mbo_replayer.py         order-book state replay from MBO events
models/                      teacher (transformer) and student (CNN-LSTM)
configs/lrpt.yaml            loss, scenario, training, model and gate settings
results/stress/gate_report.txt   the failed stress gate
scripts/live/                TCP inference servers and the real-time feature calculator
```

## How to run

Python 3.10+, PyTorch, LightGBM, PyYAML, pandas, SciPy; see `requirements.txt`. Run from the repository root so that `lrpt`, `models` and `scripts` import as packages.

```
python lrpt/lrpt_loss.py                      # loss self-tests, no data needed
python lrpt/teacher_trainer_lrpt.py --config configs/lrpt.yaml --base-checkpoint <phase-1 teacher>
python scripts/live/nq_lgbm_server.py --port 5555 --model <lightgbm model file>
```

No data, checkpoints or model files are included. Training needs CME NQ market-by-order and top-of-book data, which is licensed and must be obtained from a market data vendor. The live servers read the data vendor key from the `DATABENTO_API_KEY` environment variable.

## Limitations

- The method did not produce a tradable policy; the stress gate failed on every criterion.
- Parameter counts are arithmetic from the definitions except the student's, which the server log confirms.
- The C# strategy on the trading-platform side of the TCP protocol is not included.
- The default config path in the trainers points at the project's old layout; pass `--config configs/lrpt.yaml`.
