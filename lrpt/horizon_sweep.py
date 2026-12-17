#!/usr/bin/env python3
"""
Multi-horizon IC sweep -- find the optimal hold period.

Tests IC for Ridge, TinyMLP, and Transformer across:
  30s, 45s, 60s, 2min, 5min, 10min

Key question: does longer horizon produce enough IC*std to clear
the 0.496 tick RT commission?

Split: Sep+Jan_early (33 days) -> Jan_late (10 days)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr
from numpy.linalg import solve

REPO = Path(__file__).resolve().parents[1]
V2_DIR = REPO / 'data' / 'processed' / 'mbo_enriched_v2'

# -- Dates --
SEP = [f"2025090{d}" for d in range(1, 10)] + [f"2025091{d}" for d in range(0, 10)] + [
    "20250920", "20250921", "20250922", "20250923", "20250924",
    "20250925", "20250926", "20250929", "20250930"
]
JAN_EARLY = [f"2026010{d}" for d in [2, 5, 6, 7, 8, 9]] + [f"2026011{d}" for d in [2, 3, 4, 5, 6]]
JAN_LATE = [f"2026011{d}" for d in [9]] + [f"2026012{d}" for d in [0, 1, 2, 3, 6, 7, 8, 9]] + ["20260130"]

HORIZONS = {
    '30s':  'fwd_ret_30s',
    '45s':  'fwd_ret_45s',
    '60s':  'fwd_ret_60s',
    '2min': 'fwd_ret_2min',
    '5min': 'fwd_ret_5min',
    '10min': 'fwd_ret_10min',
}

COMMISSION_RT = 0.496  # ticks


def load_flat(dates, horizon_key, n_feat=42, subsample=50):
    """Load data as flat (N, n_feat) arrays."""
    feats, rets = [], []
    for date in sorted(dates):
        pt = V2_DIR / f'{date}.pt'
        if not pt.exists():
            continue
        d = torch.load(str(pt), map_location='cpu', weights_only=False)
        f = d['features'].numpy()[:, :n_feat]
        r = d.get(horizon_key)
        if r is None:
            continue
        r = r.numpy()
        f = np.clip(f, -10, 10)
        valid = ~np.isnan(r)
        f = f[valid][::subsample]
        r = r[valid][::subsample]
        feats.append(f)
        rets.append(r)
    if not feats:
        return np.array([]), np.array([])
    X = np.concatenate(feats).astype(np.float32)
    y = np.concatenate(rets).astype(np.float32)
    return X, y


def load_seq(dates, horizon_key, n_feat=42, seq_len=64, subsample=50):
    """Load data as sequences for temporal models."""
    all_X, all_y = [], []
    for date in sorted(dates):
        pt = V2_DIR / f'{date}.pt'
        if not pt.exists():
            continue
        d = torch.load(str(pt), map_location='cpu', weights_only=False)
        f = np.clip(d['features'].numpy()[:, :n_feat], -10, 10)
        r = d.get(horizon_key)
        if r is None:
            continue
        r = r.numpy()
        nan_mask = np.isnan(r)
        r[nan_mask] = 0.0
        for i in range(seq_len, len(f) - 300, subsample):
            if not nan_mask[i]:
                all_X.append(f[i - seq_len:i])
                all_y.append(r[i])
    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)
    return X, y


def compute_ic(pred, actual):
    valid = ~(np.isnan(pred) | np.isnan(actual))
    if valid.sum() < 100:
        return 0.0
    ic, _ = spearmanr(pred[valid], actual[valid])
    return ic


class TinyTransformer(nn.Module):
    def __init__(self, in_dim=42, d_model=32, nhead=2, num_layers=1, dropout=0.3):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.embed(x)
        h = self.encoder(h)
        return self.head(h[:, -1, :]).squeeze(-1)


class SmallMLP(nn.Module):
    def __init__(self, in_dim, hidden=16, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_nn(model, X_train, y_train, X_val, y_val, epochs=20, lr=1e-3, wd=0.01, batch=2048):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y_std = y_train.std()
    if y_std < 1e-6:
        return 0.0
    y_train_s = y_train / y_std
    y_val_s = y_val / y_std

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_s))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val_s))
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch * 2)

    best_ic = -1.0
    for ep in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                preds.append(model(xb).cpu().numpy())
                actuals.append(yb.numpy())
        preds = np.concatenate(preds)
        actuals = np.concatenate(actuals)
        ic = compute_ic(preds, actuals * y_std)
        if ic > best_ic:
            best_ic = ic

    return best_ic


def main():
    train_dates = SEP + JAN_EARLY
    val_dates = JAN_LATE

    print("=" * 90)
    print("  MULTI-HORIZON IC SWEEP -- Sep+Jan_early -> Jan_late")
    print("=" * 90)
    print(f"  Train: {len(train_dates)} dates | Val: {len(val_dates)} dates")
    print(f"  Commission RT: {COMMISSION_RT:.3f} ticks")
    print()

    results = {}

    for hname, hkey in HORIZONS.items():
        print(f"\n{'='*90}")
        print(f"  HORIZON: {hname} ({hkey})")
        print(f"{'='*90}")

        # Load flat data
        t0 = time.time()
        X_tr, y_tr = load_flat(train_dates, hkey, subsample=50)
        X_va, y_va = load_flat(val_dates, hkey, subsample=50)
        if len(X_tr) == 0 or len(X_va) == 0:
            print(f"  No data for {hname}, skipping")
            continue
        print(f"  Flat data: train={X_tr.shape}, val={X_va.shape} ({time.time()-t0:.1f}s)")
        print(f"  y_train: mean={y_tr.mean():.2f}, std={y_tr.std():.2f}")
        print(f"  y_val:   mean={y_va.mean():.2f}, std={y_va.std():.2f}")

        y_val_std = y_va.std()

        # Ridge
        alpha = 1.0
        XtX = X_tr.T @ X_tr + alpha * np.eye(X_tr.shape[1])
        Xty = X_tr.T @ y_tr
        w = solve(XtX, Xty)
        pred_val = X_va @ w
        ic_ridge = compute_ic(pred_val, y_va)
        print(f"  Ridge:       IC={ic_ridge:+.4f}")

        # TinyMLP
        mlp = SmallMLP(42, hidden=16, dropout=0.5)
        ic_mlp = train_nn(mlp, X_tr, y_tr, X_va, y_va, epochs=20, lr=1e-3, wd=0.05)
        print(f"  TinyMLP:     IC={ic_mlp:+.4f}")

        # Transformer (seq)
        t0 = time.time()
        X_seq_tr, y_seq_tr = load_seq(train_dates, hkey, seq_len=64, subsample=50)
        X_seq_va, y_seq_va = load_seq(val_dates, hkey, seq_len=64, subsample=50)
        print(f"  Seq data: train={X_seq_tr.shape}, val={X_seq_va.shape} ({time.time()-t0:.1f}s)")
        tf = TinyTransformer(42, d_model=32, nhead=2, num_layers=1, dropout=0.3)
        ic_tf = train_nn(tf, X_seq_tr, y_seq_tr, X_seq_va, y_seq_va, epochs=20, lr=3e-4, wd=0.01, batch=1024)
        print(f"  Transformer: IC={ic_tf:+.4f}")

        # Best IC for this horizon
        best_ic = max(ic_ridge, ic_mlp, ic_tf)
        best_model = ['Ridge', 'TinyMLP', 'Transformer'][[ic_ridge, ic_mlp, ic_tf].index(best_ic)]
        edge = best_ic * y_val_std
        net = edge - COMMISSION_RT

        results[hname] = {
            'ridge': ic_ridge, 'mlp': ic_mlp, 'tf': ic_tf,
            'best_ic': best_ic, 'best_model': best_model,
            'y_std': y_val_std, 'edge': edge, 'net': net,
        }

        sign = '+' if net > 0 else ''
        print(f"\n  >> BEST: {best_model} IC={best_ic:+.4f} * std={y_val_std:.1f} = {edge:.2f} ticks edge")
        print(f"  >> NET = {edge:.2f} - {COMMISSION_RT:.3f} = {sign}{net:.3f} ticks/trade")

    # Final summary
    print(f"\n\n{'='*90}")
    print("  SUMMARY: IC * std - commission = NET edge per trade")
    print(f"{'='*90}")
    print(f"  {'Horizon':<8} {'Ridge':>8} {'TinyMLP':>8} {'Transf':>8} {'Best':>8} {'Model':<12} {'y_std':>7} {'Edge':>7} {'NET':>8}")
    print(f"  {'-'*8:<8} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8} {'-'*12:<12} {'-'*7:>7} {'-'*7:>7} {'-'*8:>8}")

    for hname in HORIZONS:
        if hname not in results:
            continue
        r = results[hname]
        sign = '+' if r['net'] > 0 else ''
        profitable = ' <<<' if r['net'] > 0 else ''
        print(f"  {hname:<8} {r['ridge']:+.4f}  {r['mlp']:+.4f}  {r['tf']:+.4f}  {r['best_ic']:+.4f}  {r['best_model']:<12} {r['y_std']:7.1f} {r['edge']:7.2f} {sign}{r['net']:7.3f}{profitable}")

    print(f"\n  Commission RT = {COMMISSION_RT:.3f} ticks (breakeven threshold)")
    print(f"  Need: IC * y_std > {COMMISSION_RT:.3f}")
    print("=" * 90)


if __name__ == '__main__':
    main()
