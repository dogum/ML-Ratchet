"""Model arms for experiments/gpsquake-compare/:

Simulation-only learners (zero real training labels):
  1. GBDT (3-seed LightGBM -> pure-numpy mlratchet.gbm.TreeEnsemble, exact 0.0 parity)
     - gp_plus_gbdt: on 21 Physics-GP features (18 SVGP stats + 3 base logits), exact Physics-GP displacement
     - gbdt_classical: on 38 GP-free classical geodetic features, WLS physical anchor displacement
  2. Residual MLP (3-seed PyTorch MLP on 18 Physics-GP stats + skip from base_logits), exact Physics-GP displacement
  3. 1-D Dilated Multi-Scale ResNet CNN (3-seed PyTorch CNN reading raw 13-ch x 426-day sequence + 4 scalars),
     predicting 3-class logits AND scale-equivariant 3-D displacement + heteroscedastic sigma

Real-data dial arms (strictly dev-only, k=71, 5-fold stratified CV inside dev):
  4. dial_real_only_classical: L2 Multinomial Logistic Regression vs shallow GBDT on 38 classical features
  5. dial_sim_pretrain_dev_ft: L2-regularized linear residual on top of locked GPSQuake v1.0 logits + 18 GP stats

Uncertainty calibration:
  6. Global finite-sample split-conformal widening (exact match to models/gpsquake/training/exam.py)
  7. Regime-stratified MondrianConformal (mlratchet.calibrate.MondrianConformal, widen-only, shrink_k=10)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import cmp_paths as P

if str(P.GPSQUAKE_DIR) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_DIR))
if str(P.GPSQUAKE_TRAIN) not in sys.path:
    sys.path.insert(0, str(P.GPSQUAKE_TRAIN))

from gpsquake import CLASSES  # noqa: E402
from mlratchet.calibrate import MondrianConformal, ONE_SIGMA, stratum_coverage  # noqa: E402
from mlratchet.gbm import TreeEnsemble, from_lightgbm  # noqa: E402


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def pack_predictions(
    probs: np.ndarray,
    disp: np.ndarray,
    sig_raw: np.ndarray,
    widen_mm: np.ndarray | None = None,
    per_row_sig: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Pack array outputs into the exact dict list expected by metrics.py and exam.py."""
    n = len(probs)
    w = np.ones(3, dtype=np.float64) if widen_mm is None else np.asarray(widen_mm, dtype=np.float64)
    out = []
    for i in range(n):
        p = np.asarray(probs[i], dtype=np.float64)
        p = np.clip(p, 0.0, 1.0)
        p = p / max(float(np.sum(p)), 1e-12)
        d = np.asarray(disp[i], dtype=np.float64)
        s = np.asarray(per_row_sig[i], dtype=np.float64) if per_row_sig is not None else np.maximum(np.asarray(sig_raw[i], dtype=np.float64), 1e-3) * w
        h = float(np.hypot(d[0], d[1]))
        if h > 0.25:
            h_sig = float(np.sqrt((d[0] * s[0]) ** 2 + (d[1] * s[1]) ** 2) / h)
        else:
            h_sig = float(np.hypot(s[0], s[1]) / np.sqrt(2.0))
        cid = int(np.argmax(p))
        out.append({
            "label": CLASSES[cid],
            "class_id": cid,
            "probs": {"seasonal": float(p[0]), "earthquake": float(p[1]), "slow_slip": float(p[2])},
            "displacement_mm": d.tolist(),
            "displacement_sigma_mm": s.tolist(),
            "horiz_mm": h,
            "horiz_sigma_mm": h_sig,
        })
    return out


def bma_displacement(
    probs: np.ndarray,
    disp_eq: np.ndarray,
    sig_eq: np.ndarray,
    disp_sse: np.ndarray,
    sig_sse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact law-of-total-variance Bayesian Model Averaging across classes [0, eq, sse]."""
    p0 = probs[:, 0:1]
    p1 = probs[:, 1:2]
    p2 = probs[:, 2:3]
    disp = p1 * disp_eq + p2 * disp_sse
    var = (
        p0 * (disp ** 2)
        + p1 * (sig_eq ** 2 + (disp_eq - disp) ** 2)
        + p2 * (sig_sse ** 2 + (disp_sse - disp) ** 2)
    )
    sig = np.sqrt(np.maximum(var, 1e-6))
    return disp, sig


def fit_dev_widen_arrays(
    disp_dev: np.ndarray,
    sig_raw_dev: np.ndarray,
    dev_label: np.ndarray,
    dev_truth_mm: np.ndarray,
    dev_has_truth: np.ndarray,
    alpha: float = 0.6827,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact same finite-sample split-conformal widening rule as models/gpsquake/training/exam.py."""
    eq_idx = np.where((dev_label == 1) & dev_has_truth)[0]
    n_eq = len(eq_idx)
    z_raw = np.abs(disp_dev[eq_idx] - dev_truth_mm[eq_idx]) / np.maximum(sig_raw_dev[eq_idx], 1e-6)
    k_rank = min(n_eq, int(math.ceil((n_eq + 1) * alpha)))
    widen = np.ones(3, dtype=np.float64)
    loo_cov = np.zeros(3, dtype=np.float64)
    k_loo = min(n_eq - 1, int(math.ceil(n_eq * alpha)))

    for c in range(3):
        zs = np.sort(z_raw[:, c])
        widen[c] = max(1.0, round(float(zs[k_rank - 1]), 3))
        hits = 0
        for j in range(n_eq):
            other = np.sort(np.delete(z_raw[:, c], j))
            w_j = max(1.0, float(other[k_loo - 1]))
            if z_raw[j, c] <= w_j:
                hits += 1
        loo_cov[c] = hits / n_eq

    return widen, {
        "n_dev_eq": int(n_eq),
        "raw_dev_eq_cov_enu": [round(float(np.mean(z_raw[:, c] <= 1.0)), 4) for c in range(3)],
        "widen_mm": [round(float(w), 3) for w in widen],
        "loo_dev_eq_cov_enu": [round(float(v), 4) for v in loo_cov],
        "loo_dev_eq_cov_pooled": round(float(np.mean(loo_cov)), 4),
    }


# ---------------------------------------------------------------------------
# 1. Pure-NumPy 3-Seed LightGBM Multiclass Ensemble (mlratchet.gbm)
# ---------------------------------------------------------------------------

def train_lgb_multiclass_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    feature_names: tuple[str, ...],
    seeds: tuple[int, ...] = (101, 102, 103),
) -> tuple[list[TreeEnsemble], dict[str, Any]]:
    """Grid-search tree complexity strictly on frozen simulated val2, export 3-seed pure-numpy TreeEnsembles."""
    grid = [
        {"num_leaves": nl, "min_child_samples": mcs}
        for nl in (7, 15, 31)
        for mcs in (20, 40)
    ]

    best_cfg = None
    best_ll = float("inf")
    grid_log = []

    for cfg in grid:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.04,
            "num_leaves": cfg["num_leaves"],
            "min_child_samples": cfg["min_child_samples"],
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 1.0,
            "seed": seeds[0],
            "num_threads": 1,
            "verbose": -1,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=list(feature_names), free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=500,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        p_va = booster.predict(X_va, num_iteration=booster.best_iteration)
        ll = float(-np.mean(np.log(np.clip(p_va[np.arange(len(y_va)), y_va], 1e-12, 1.0))))
        grid_log.append({**cfg, "best_iter": int(booster.best_iteration), "val2_logloss": round(ll, 5)})
        if ll < best_ll:
            best_ll = ll
            best_cfg = dict(cfg)

    ensembles: list[TreeEnsemble] = []
    max_parity_diff = 0.0
    n_params_total = 0

    for sd in seeds:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.04,
            "num_leaves": best_cfg["num_leaves"],
            "min_child_samples": best_cfg["min_child_samples"],
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_lambda": 1.0,
            "seed": sd,
            "num_threads": 1,
            "verbose": -1,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=list(feature_names), free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
        booster = lgb.train(
            params,
            dtr,
            num_boost_round=500,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        # Export to pure-numpy TreeEnsemble using best_iteration only
        # Slice booster by refitting exact best_iteration so dump_model has exact trees
        best_it = max(int(booster.best_iteration), 1)
        booster_exact = lgb.train(params, dtr, num_boost_round=best_it)
        te = from_lightgbm(booster_exact, feature_names=feature_names)
        p_lgb = booster_exact.predict(X_va)
        p_np = te.predict(X_va)
        diff = float(np.max(np.abs(p_lgb - p_np)))
        max_parity_diff = max(max_parity_diff, diff)
        assert diff < 1e-10, f"LightGBM vs mlratchet.gbm parity failed: {diff}"
        ensembles.append(te)
        n_params_total += te.n_params

    info = {
        "best_cfg": best_cfg,
        "val2_single_logloss": round(best_ll, 5),
        "grid": grid_log,
        "n_seeds": len(seeds),
        "n_params_total": int(n_params_total),
        "lgb_vs_numpy_parity": max_parity_diff,
    }
    return ensembles, info


def predict_lgb_ensemble(ensembles: list[TreeEnsemble], X: np.ndarray) -> np.ndarray:
    probs = np.mean([te.predict(X) for te in ensembles], axis=0)
    probs = np.clip(probs, 0.0, 1.0)
    return probs / np.sum(probs, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 2. Residual MLP Readout on 18 Physics-GP Stats (gp_plus_mlp)
# ---------------------------------------------------------------------------

class ResidualMLPReadout(nn.Module):
    def __init__(self, in_dim: int = 18, hidden: int = 32, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )
        # Initialize final layer small so training starts near exact Physics-GP logits
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        return base_logits + self.net(x)


def train_gp_plus_mlp_ensemble(
    X_tr18: np.ndarray,
    bl_tr: np.ndarray,
    y_tr: np.ndarray,
    deq_tr: np.ndarray,
    dsse_tr: np.ndarray,
    tr_truth: np.ndarray,
    X_va18: np.ndarray,
    bl_va: np.ndarray,
    y_va: np.ndarray,
    seeds: tuple[int, ...] = (101, 102, 103),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train 3-seed residual MLP readout on 18 GP stats strictly on train2, select WD & epoch on val2."""
    mu = np.mean(X_tr18, axis=0)
    sd = np.maximum(np.std(X_tr18, axis=0), 1e-3)
    Z_tr = torch.from_numpy(((X_tr18 - mu) / sd).astype(np.float32))
    Z_va = torch.from_numpy(((X_va18 - mu) / sd).astype(np.float32))
    BL_tr = torch.from_numpy(bl_tr.astype(np.float32))
    BL_va = torch.from_numpy(bl_va.astype(np.float32))
    Y_tr = torch.from_numpy(y_tr.astype(np.int64))
    Y_va = torch.from_numpy(y_va.astype(np.int64))
    DEQ = torch.from_numpy(deq_tr.astype(np.float32))
    DSSE = torch.from_numpy(dsse_tr.astype(np.float32))
    YD = torch.from_numpy(tr_truth.astype(np.float32))
    d_scale = torch.clamp(torch.linalg.norm(YD, dim=1, keepdim=True), min=5.0)

    def _fit_one(wd: float, seed: int, epochs: int = 160):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ResidualMLPReadout(18, 32, 0.15)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_ll = float("inf")
        best_state = None
        n = len(y_tr)
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(n)
            for s in range(0, n, 128):
                idx = torch.from_numpy(perm[s : s + 128])
                logits = model(Z_tr[idx], BL_tr[idx])
                probs = torch.softmax(logits, dim=1)
                disp = probs[:, 1:2] * DEQ[idx] + probs[:, 2:3] * DSSE[idx]
                loss_cls = F.cross_entropy(logits, Y_tr[idx])
                loss_disp = F.smooth_l1_loss((disp - YD[idx]) / d_scale[idx], torch.zeros_like(YD[idx]), beta=0.25)
                loss = loss_cls + 0.5 * loss_disp
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                val_ll = float(F.cross_entropy(model(Z_va, BL_va), Y_va).item())
            if val_ll < best_ll:
                best_ll = val_ll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        return model, best_ll

    # Select weight decay strictly on val2 using seed 0
    wd_scores = {}
    for wd in (1e-3, 1e-2):
        _, ll = _fit_one(wd, seeds[0])
        wd_scores[str(wd)] = round(ll, 5)
    best_wd = float(min(wd_scores.items(), key=lambda kv: kv[1])[0])

    models = []
    val_lls = []
    for sd_i in seeds:
        m, ll = _fit_one(best_wd, sd_i)
        models.append(m)
        val_lls.append(round(ll, 5))

    n_params = sum(p.numel() for p in models[0].parameters()) * len(models)
    bundle = {"models": models, "mu": mu, "sd": sd}
    info = {
        "best_wd": best_wd,
        "wd_grid_val2_ll": wd_scores,
        "seed_val2_lls": val_lls,
        "n_params_total": int(n_params),
    }
    return bundle, info


def predict_gp_plus_mlp(bundle: dict[str, Any], X18: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
    Z = torch.from_numpy(((X18 - bundle["mu"]) / bundle["sd"]).astype(np.float32))
    BL = torch.from_numpy(base_logits.astype(np.float32))
    probs_list = []
    with torch.no_grad():
        for m in bundle["models"]:
            m.eval()
            probs_list.append(torch.softmax(m(Z, BL), dim=1).numpy().astype(np.float64))
    return np.mean(probs_list, axis=0)


# ---------------------------------------------------------------------------
# 3. End-to-End 1-D Dilated Multi-Scale ResNet CNN (cnn1d_raw)
# ---------------------------------------------------------------------------

class DilatedResBlock1D(nn.Module):
    """Standard dilated 1-D residual block (TCN/ResNet style, fast on CPU)."""

    def __init__(self, ch: int, dilation: int, dropout: float = 0.12):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.c1(x)))
        h = self.drop(h)
        return x + self.c2(h)


class GNSSResNet1D(nn.Module):
    """End-to-end 1-D dilated multi-scale ResNet CNN for 426-day GNSS records.

    Six dilated residual blocks with dilations [1, 2, 4, 8, 16, 32] (receptive field ~131 d)
    plus zone-aware temporal pooling over far-pre [-365,-46], near-pre [-45,-6],
    transition [-5,+10], post [+11,+60], and center [-3,+3].
    """

    def __init__(self, in_ch: int = 13, ch: int = 24, ctx_dim: int = 4, dropout: float = 0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(ch),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            DilatedResBlock1D(ch, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8, 16, 32)
        ])
        self.head_norm = nn.BatchNorm1d(ch)
        feat_dim = ch * 5 + ctx_dim
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )
        self.disp_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 6),  # [dE_norm, dN_norm, dU_norm, log_sigE_norm, log_sigN_norm, log_sigU_norm]
        )

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor, scale: torch.Tensor) -> dict[str, torch.Tensor]:
        # Indices on T_GRID = [-365..+60]: t = idx - 365
        # far-pre: [0:320] (-365..-46), near-pre: [320:360] (-45..-6),
        # transition: [360:376] (-5..+10), post: [376:426] (+11..+60), center: [362:369] (-3..+3)
        h = self.stem(x_seq)
        for blk in self.blocks:
            h = blk(h)
        h = F.gelu(self.head_norm(h))

        z_far = h[:, :, 0:320].mean(dim=2)
        z_npre = h[:, :, 320:360].mean(dim=2)
        z_tran = h[:, :, 360:376].mean(dim=2)
        z_post = h[:, :, 376:426].mean(dim=2)
        z_ctr = h[:, :, 362:369].mean(dim=2)
        pooled = torch.cat([z_far, z_npre, z_tran, z_post, z_ctr, x_ctx], dim=1)

        logits = self.cls_head(pooled)
        probs = torch.softmax(logits, dim=1)
        raw_d = self.disp_head(pooled)
        # Scale-equivariant displacement gated softly by (1 - P(seasonal))
        p_tect = 1.0 - probs[:, 0:1]
        disp_tect = raw_d[:, :3] * scale[:, None]
        disp = p_tect * disp_tect
        log_sig = torch.clamp(raw_d[:, 3:], -4.0, 2.5)
        sig = torch.clamp(torch.exp(log_sig) * scale[:, None], min=0.25)
        return {"logits": logits, "probs": probs, "disp": disp, "sig": sig}


def train_cnn1d_ensemble(
    X_seq_tr: np.ndarray,
    X_ctx_tr: np.ndarray,
    S_tr: np.ndarray,
    y_tr: np.ndarray,
    truth_tr: np.ndarray,
    X_seq_va: np.ndarray,
    X_ctx_va: np.ndarray,
    S_va: np.ndarray,
    y_va: np.ndarray,
    truth_va: np.ndarray,
    seeds: tuple[int, ...] = (101, 102, 103),
    epochs: int = 36,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    save_dir: Path | None = None,
) -> tuple[list[GNSSResNet1D], dict[str, Any]]:
    """Train 3-seed 1-D dilated ResNet CNN strictly on train2, selecting best checkpoint on val2."""
    torch.set_num_threads(2)

    S_tr_t = torch.from_numpy(S_tr.astype(np.float32))
    X_tr_t = torch.from_numpy(X_seq_tr.astype(np.float32))
    C_tr_t = torch.from_numpy(X_ctx_tr.astype(np.float32))
    Y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    D_tr_t = torch.from_numpy(truth_tr.astype(np.float32))
    dscale_tr = torch.clamp(torch.linalg.norm(D_tr_t, dim=1, keepdim=True), min=5.0)

    S_va_t = torch.from_numpy(S_va.astype(np.float32))
    X_va_t = torch.from_numpy(X_seq_va.astype(np.float32))
    C_va_t = torch.from_numpy(X_ctx_va.astype(np.float32))
    Y_va_t = torch.from_numpy(y_va.astype(np.int64))
    D_va_t = torch.from_numpy(truth_va.astype(np.float32))
    dscale_va = torch.clamp(torch.linalg.norm(D_va_t, dim=1, keepdim=True), min=5.0)

    models: list[GNSSResNet1D] = []
    seed_logs = []

    for sd in seeds:
        ckpt_path = (save_dir / f"cnn1d_seed{sd}.pt") if save_dir is not None else None
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        model = GNSSResNet1D(in_ch=13, ch=24, ctx_dim=4, dropout=0.12)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

        best_val_loss = float("inf")
        best_state = None
        best_ep = 0
        no_improve = 0
        patience = 10
        n = len(y_tr)

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = torch.from_numpy(perm[s : s + batch_size])
                out = model(X_tr_t[idx], C_tr_t[idx], S_tr_t[idx])
                loss_cls = F.cross_entropy(out["logits"], Y_tr_t[idx])
                rel = (out["disp"] - D_tr_t[idx]) / dscale_tr[idx]
                loss_disp = F.smooth_l1_loss(rel, torch.zeros_like(rel), beta=0.25)
                var_c = out["sig"] ** 2
                nll_c = 0.5 * (torch.log(var_c) + ((out["disp"] - D_tr_t[idx]) ** 2) / var_c)
                bw = var_c.detach().pow(0.5)
                loss_nll = torch.mean(bw * nll_c) / (torch.mean(bw) + 1e-6)
                loss = loss_cls + 2.0 * loss_disp + 0.08 * loss_nll
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate strictly on frozen val2
            model.eval()
            with torch.no_grad():
                vout = model(X_va_t, C_va_t, S_va_t)
                v_cls = float(F.cross_entropy(vout["logits"], Y_va_t).item())
                v_rel = (vout["disp"] - D_va_t) / dscale_va
                v_disp = float(F.smooth_l1_loss(v_rel, torch.zeros_like(v_rel), beta=0.25).item())
                v_tot = v_cls + 2.0 * v_disp
            if v_tot < best_val_loss:
                best_val_loss = v_tot
                best_ep = ep
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
            if ep == 1 or ep % 5 == 0 or ep == epochs or no_improve >= patience:
                print(
                    f"  [cnn1d seed={sd}] ep {ep:02d}/{epochs}  val2_tot={v_tot:.4f} (cls={v_cls:.4f}, disp={v_disp:.4f}) best={best_val_loss:.4f}@{best_ep}",
                    flush=True,
                )
            if no_improve >= patience:
                break

        model.load_state_dict(best_state)
        model.eval()
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_path)
        models.append(model)
        seed_logs.append({"seed": sd, "best_epoch": best_ep, "best_val2_loss": round(best_val_loss, 5)})

    n_per = sum(p.numel() for p in models[0].parameters())
    info = {
        "n_seeds": len(models),
        "n_params_per_member": int(n_per),
        "n_params_total": int(n_per * len(models)),
        "seeds": seed_logs,
    }
    return models, info


def predict_cnn1d_ensemble(
    models: list[GNSSResNet1D],
    X_seq: np.ndarray,
    X_ctx: np.ndarray,
    S: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ensemble (probs [N,3], disp_mm [N,3], sig_raw_mm [N,3]) combining aleatoric + epistemic variance."""
    X_t = torch.from_numpy(X_seq.astype(np.float32))
    C_t = torch.from_numpy(X_ctx.astype(np.float32))
    S_t = torch.from_numpy(S.astype(np.float32))
    ps, ds, ss = [], [], []
    with torch.no_grad():
        for m in models:
            m.eval()
            out = m(X_t, C_t, S_t)
            ps.append(out["probs"].numpy().astype(np.float64))
            ds.append(out["disp"].numpy().astype(np.float64))
            ss.append(out["sig"].numpy().astype(np.float64))
    p_arr = np.stack(ps, axis=0)
    d_arr = np.stack(ds, axis=0)
    s_arr = np.stack(ss, axis=0)
    probs = np.mean(p_arr, axis=0)
    disp = np.mean(d_arr, axis=0)
    var_tot = np.mean(s_arr ** 2 + (d_arr - disp[None, :, :]) ** 2, axis=0)
    return probs, disp, np.sqrt(np.maximum(var_tot, 1e-6))


# ---------------------------------------------------------------------------
# 4. Real-Data Dial Arms (k=71 Real Dev Labels ONLY; 5-fold stratified CV inside dev)
# ---------------------------------------------------------------------------

def train_dial_real_only_classical(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    feature_names: tuple[str, ...],
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dial Stop 6: real labels only (k=71 dev stations), zero simulations.

    Compares L2 Multinomial Logistic Regression (C grid) vs shallow LightGBM strictly via
    5-fold stratified CV log-loss inside dev (N=71), then refits the winning config on all 71 dev rows.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cands = []

    # Candidate family A: L2 Multinomial Logistic Regression
    for C in (0.03, 0.1, 0.3, 1.0, 3.0):
        oof = np.zeros((len(y_dev), 3), dtype=np.float64)
        for tr_i, va_i in skf.split(X_dev, y_dev):
            sc = StandardScaler().fit(X_dev[tr_i])
            clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
            clf.fit(sc.transform(X_dev[tr_i]), y_dev[tr_i])
            oof[va_i] = clf.predict_proba(sc.transform(X_dev[va_i]))
        ll = float(-np.mean(np.log(np.clip(oof[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
        cands.append({"family": "logreg", "C": C, "cv_logloss": round(ll, 5)})

    # Candidate family B: shallow LightGBM (strictly regularized for N=71)
    for nl, mcs in ((4, 8), (6, 10)):
        oof = np.zeros((len(y_dev), 3), dtype=np.float64)
        for tr_i, va_i in skf.split(X_dev, y_dev):
            params = {
                "objective": "multiclass", "num_class": 3, "learning_rate": 0.05,
                "num_leaves": nl, "min_child_samples": mcs, "reg_lambda": 2.0,
                "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8,
                "seed": seed, "num_threads": 1, "verbose": -1,
            }
            dtr = lgb.Dataset(X_dev[tr_i], label=y_dev[tr_i], feature_name=list(feature_names))
            b = lgb.train(params, dtr, num_boost_round=60)
            oof[va_i] = b.predict(X_dev[va_i])
        ll = float(-np.mean(np.log(np.clip(oof[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
        cands.append({"family": "lgb_shallow", "num_leaves": nl, "min_child_samples": mcs, "cv_logloss": round(ll, 5)})

    best = min(cands, key=lambda d: d["cv_logloss"])
    if best["family"] == "logreg":
        sc = StandardScaler().fit(X_dev)
        clf = LogisticRegression(C=best["C"], max_iter=1000, random_state=seed)
        clf.fit(sc.transform(X_dev), y_dev)
        model_obj = {"family": "logreg", "scaler": sc, "clf": clf}
    else:
        params = {
            "objective": "multiclass", "num_class": 3, "learning_rate": 0.05,
            "num_leaves": best["num_leaves"], "min_child_samples": best["min_child_samples"],
            "reg_lambda": 2.0, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8,
            "seed": seed, "num_threads": 1, "verbose": -1,
        }
        dtr = lgb.Dataset(X_dev, label=y_dev, feature_name=list(feature_names))
        te = from_lightgbm(lgb.train(params, dtr, num_boost_round=60), feature_names=feature_names)
        model_obj = {"family": "lgb_shallow", "tree": te}

    return model_obj, {"winner": best, "cv_grid": cands}


def predict_dial_real_only(model_obj: dict[str, Any], X: np.ndarray) -> np.ndarray:
    if model_obj["family"] == "logreg":
        return model_obj["clf"].predict_proba(model_obj["scaler"].transform(X))
    return model_obj["tree"].predict(X)


def train_dial_sim_pretrain_dev_ft(
    X_dev18: np.ndarray,
    v1_probs_dev: np.ndarray,
    y_dev: np.ndarray,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dial Stop 5: Sim-pretrained GPSQuake v1.0 + L2-regularized linear residual on k=71 dev labels.

    Fits logits = log(v1_probs) + W @ z_18 + b minimizing CE + 0.5/C * ||W||_F^2,
    selecting C strictly via 5-fold stratified CV log-loss inside dev (N=71).
    """
    from scipy.optimize import minimize

    log_p_v1 = np.log(np.clip(v1_probs_dev, 1e-7, 1.0))

    def _fit_offset_logreg(Z: np.ndarray, offset: np.ndarray, y: np.ndarray, C: float) -> tuple[np.ndarray, np.ndarray]:
        n, d = Z.shape
        reg = 1.0 / max(C, 1e-6)

        def _obj(theta):
            W = theta[: d * 3].reshape(d, 3)
            b = theta[d * 3 :]
            logits = offset + Z @ W + b[None, :]
            probs = _softmax_np(logits)
            ll = -np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0)))
            pen = 0.5 * (reg / n) * float(np.sum(W * W) + 0.1 * np.sum(b * b))
            # Exact gradient
            diff = probs.copy()
            diff[np.arange(n), y] -= 1.0
            diff /= n
            gW = Z.T @ diff + (reg / n) * W
            gb = np.sum(diff, axis=0) + 0.1 * (reg / n) * b
            return ll + pen, np.concatenate([gW.ravel(), gb])

        res = minimize(_obj, np.zeros(d * 3 + 3, dtype=np.float64), jac=True, method="L-BFGS-B")
        W = res.x[: d * 3].reshape(d, 3)
        b = res.x[d * 3 :]
        return W, b

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # Also include C=0.0 (zero fine-tuning = locked v1.0) in the diagnostic log for transparency
    v1_dev_ll = float(-np.mean(np.log(np.clip(v1_probs_dev[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
    cv_grid = [{"C": 0.0, "cv_logloss": round(v1_dev_ll, 5), "note": "zero fine-tuning (locked v1.0)"}]

    best_C = 0.1
    best_ll = float("inf")
    for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        oof = np.zeros((len(y_dev), 3), dtype=np.float64)
        for tr_i, va_i in skf.split(X_dev18, y_dev):
            sc = StandardScaler().fit(X_dev18[tr_i])
            W, b = _fit_offset_logreg(sc.transform(X_dev18[tr_i]), log_p_v1[tr_i], y_dev[tr_i], C)
            logits_va = log_p_v1[va_i] + sc.transform(X_dev18[va_i]) @ W + b[None, :]
            oof[va_i] = _softmax_np(logits_va)
        ll = float(-np.mean(np.log(np.clip(oof[np.arange(len(y_dev)), y_dev], 1e-12, 1.0))))
        cv_grid.append({"C": C, "cv_logloss": round(ll, 5)})
        if ll < best_ll:
            best_ll = ll
            best_C = C

    sc_full = StandardScaler().fit(X_dev18)
    W_full, b_full = _fit_offset_logreg(sc_full.transform(X_dev18), log_p_v1, y_dev, best_C)
    return (
        {"scaler": sc_full, "W": W_full, "b": b_full, "C": best_C},
        {"best_C": best_C, "best_cv_logloss": round(best_ll, 5), "v1_dev_logloss": round(v1_dev_ll, 5), "cv_grid": cv_grid},
    )


def predict_dial_sim_ft(model_obj: dict[str, Any], X18: np.ndarray, v1_probs: np.ndarray) -> np.ndarray:
    offset = np.log(np.clip(v1_probs, 1e-7, 1.0))
    Z = model_obj["scaler"].transform(X18)
    logits = offset + Z @ model_obj["W"] + model_obj["b"][None, :]
    return _softmax_np(logits)


# ---------------------------------------------------------------------------
# 5. Mondrian Conformal Calibration (strictly dev-fitted via mlratchet.calibrate)
# ---------------------------------------------------------------------------

def make_noise_strata(noise_scale: np.ndarray, thresh: float) -> np.ndarray:
    h_ns = np.hypot(noise_scale[:, 0], noise_scale[:, 1])
    return np.where(h_ns <= thresh, "low_noise", "high_noise")


def make_scale_strata(disp_mm: np.ndarray, thresh_mm: float = 20.0) -> np.ndarray:
    h = np.hypot(disp_mm[:, 0], disp_mm[:, 1])
    return np.where(h < thresh_mm, "small_lt20mm", "large_ge20mm")


def fit_mondrian_enu(
    disp_dev: np.ndarray,
    sig_raw_dev: np.ndarray,
    dev_label: np.ndarray,
    dev_truth_mm: np.ndarray,
    dev_has_truth: np.ndarray,
    strata_dev: np.ndarray,
    shrink_k: float = 10.0,
    min_n: int = 5,
) -> tuple[list[MondrianConformal], dict[str, Any]]:
    """Fit per-component widen-only MondrianConformal strictly on dev earthquakes, plus LOO check."""
    eq_idx = np.where((dev_label == 1) & dev_has_truth)[0]
    n_eq = len(eq_idx)
    res_eq = disp_dev[eq_idx] - dev_truth_mm[eq_idx]
    sig_eq = np.maximum(sig_raw_dev[eq_idx], 1e-6)
    st_eq = strata_dev[eq_idx]

    cals: list[MondrianConformal] = []
    loo_hits_by_c = []
    for c in range(3):
        cal = MondrianConformal.fit(
            res_eq[:, c], sig_eq[:, c], st_eq,
            target=ONE_SIGMA, widen_only=True, shrink_k=shrink_k, min_n=min_n,
        )
        cals.append(cal)
        # Exact LOO check on dev earthquakes
        hits = 0
        for j in range(n_eq):
            keep = np.arange(n_eq) != j
            cal_j = MondrianConformal.fit(
                res_eq[keep, c], sig_eq[keep, c], st_eq[keep],
                target=ONE_SIGMA, widen_only=True, shrink_k=shrink_k, min_n=min_n,
            )
            hw_j = float(cal_j.halfwidth(sig_eq[j:j + 1, c], st_eq[j:j + 1])[0])
            if abs(res_eq[j, c]) <= hw_j:
                hits += 1
        loo_hits_by_c.append(round(hits / n_eq, 4))

    diag = {
        "n_dev_eq": int(n_eq),
        "shrink_k": shrink_k,
        "min_n": min_n,
        "stratum_counts": cals[0].stratum_counts,
        "enu_global_factors": [round(c.global_factor, 3) for c in cals],
        "enu_stratum_factors": [{k: round(v, 3) for k, v in c.stratum_factors.items()} for c in cals],
        "enu_stratum_raw_factors": [{k: round(v, 3) for k, v in c.stratum_raw_factors.items()} for c in cals],
        "loo_dev_eq_cov_enu": loo_hits_by_c,
        "loo_dev_eq_cov_pooled": round(float(np.mean(loo_hits_by_c)), 4),
    }
    return cals, diag


def apply_mondrian_enu(cals: list[MondrianConformal], sig_raw: np.ndarray, strata: np.ndarray) -> np.ndarray:
    out = np.zeros_like(sig_raw, dtype=np.float64)
    for c in range(3):
        out[:, c] = cals[c].halfwidth(np.maximum(sig_raw[:, c], 1e-6), strata)
    return out
