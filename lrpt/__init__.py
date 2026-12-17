"""
LRPT - Latency-Robust Policy Training for NQ Futures with MBO Data

7-module system:
  mbo_replayer        - WorldState reconstruction from CME MBOFD
  fill_module         - Market-order fill sim with (delta, kappa, w) cost
  scenario_sampler    - Full omega grid + Group DRO weights
  lrpt_loss           - Empirical CVaR + KL(frozen prior) + entropy penalty
  teacher_trainer_lrpt - Two-phase teacher training
  student_trainer_lrpt - Student distillation with LRPT
  backtest_stress     - Omega-grid stress backtest + gate checks
  inference_engine_lrpt - Live student inference via FillModule
  dashboard           - Paper trading monitor
"""
