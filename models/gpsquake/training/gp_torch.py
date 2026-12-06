"""Exact differentiable PyTorch implementation of the Physics-Kernel Gaussian Process
(and optional inducing-point Sparse GP readout) for training strictly on simulated banks.

PyTorch forward pass is mathematically identical to models/gpsquake/gpsquake.py (< 1e-6).
"""
from __future__ import annotations

import os
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(min(4, os.cpu_count() or 1))

_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from gpsquake import (
    EQ_INT_IS_CENTER,
    EQ_INT_TIMES,
    EQ_IS_CENTER,
    EQ_POST_TAUS,
    EQ_TIMES,
    RHO_UTC,
    SSE_TAUS,
    SSE_TIMES,
    TWO_PI,
    YEAR_DAYS,
    build_basis_matrix,
    compress_observations,
    default_textbook_params,
    predict_single,
)

M_MAX = 165
M_PRE_MAX = 82


def _inv_sigmoid_range(val: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    x = np.clip((np.asarray(val, dtype=np.float64) - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
    return np.log(x / (1.0 - x))


def _sigmoid_range(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


def _inv_log_range(val: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    lv = np.log(np.asarray(val, dtype=np.float64))
    return _inv_sigmoid_range(lv, np.log(lo), np.log(hi))


def _log_range(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.exp(_sigmoid_range(raw, float(np.log(lo)), float(np.log(hi))))


def pack_compressed_bank(
    bank: dict[str, np.ndarray],
    use_postseismic: bool = True,
    use_utc_marginal: bool = False,
    use_spike_guard: bool = False,
    spike_kappa: float = 5.5,
) -> dict[str, torch.Tensor]:
    """Pre-compress an entire simulated bank into padded PyTorch float64 tensors once."""
    t_grid = bank["t_grid"].astype(np.float64)
    y_all = bank["y"]
    s_all = bank["sig"]
    m_all = bank["mask"]
    n = len(y_all)

    n_eq = len(EQ_INT_TIMES) if use_utc_marginal else len(EQ_TIMES)
    n_utc = n_eq if use_utc_marginal else 0
    n_pt = len(EQ_POST_TAUS) if use_postseismic else 0
    n_sse = len(SSE_TIMES) * len(SSE_TAUS)
    p_cols = n_eq + n_utc + n_eq * n_pt + n_sse

    t_pad = np.zeros((n, M_MAX), dtype=np.float64)
    y_pad = np.zeros((n, M_MAX, 3), dtype=np.float64)
    v_pad = np.ones((n, M_MAX, 3), dtype=np.float64)
    c_pad = np.ones((n, M_MAX), dtype=np.float64)
    nmask = np.zeros((n, M_MAX), dtype=bool)
    pmask = np.zeros((n, M_PRE_MAX), dtype=bool)
    phi_pad = np.zeros((n, M_MAX, p_cols), dtype=np.float64)

    for i in range(n):
        mk = m_all[i]
        tn, yn, vo, cnt = compress_observations(
            t_grid[mk], y_all[i, mk], s_all[i, mk],
            use_spike_guard=use_spike_guard, spike_kappa=spike_kappa,
        )
        m = len(tn)
        assert m <= M_MAX, f"Compressed node count {m} exceeds M_MAX={M_MAX}"
        t_pad[i, :m] = tn
        y_pad[i, :m] = yn
        v_pad[i, :m] = vo
        c_pad[i, :m] = cnt
        nmask[i, :m] = True
        pre_n = int(np.sum(tn <= -25.0))
        assert pre_n <= M_PRE_MAX, f"Pre node count {pre_n} exceeds M_PRE_MAX={M_PRE_MAX}"
        pmask[i, :pre_n] = True
        phi_pad[i, :m, :] = build_basis_matrix(
            tn, use_postseismic=use_postseismic, use_utc_marginal=use_utc_marginal
        )["phi_all"]

    return {
        "t_nodes": torch.from_numpy(t_pad),
        "y_nodes": torch.from_numpy(y_pad),
        "var_obs": torch.from_numpy(v_pad),
        "counts": torch.from_numpy(c_pad),
        "node_mask": torch.from_numpy(nmask),
        "pre_mask": torch.from_numpy(pmask),
        "phi_all": torch.from_numpy(phi_pad),
        "label": torch.from_numpy(bank["label"].astype(np.int64)),
        "truth_mm": torch.from_numpy(bank["truth_mm"].astype(np.float64)),
    }


def _torch_rank2_woodbury(
    a00: torch.Tensor,
    a01: torch.Tensor,
    a11: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    tau1_sq: torch.Tensor,
    rho: torch.Tensor | float,
    r_sp: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact rank-2 Woodbury: returns (log_bf, mu0, var0) shaped [B, S, H]."""
    s00 = tau1_sq[None, :, None]
    s01 = s00 * (r_sp * rho)
    s11 = s00 * (rho * rho)

    m00 = 1.0 + s00 * a00[:, None, :] + s01 * a01[:, None, :]
    m01 = s00 * a01[:, None, :] + s01 * a11[:, None, :]
    m10 = s01 * a00[:, None, :] + s11 * a01[:, None, :]
    m11 = 1.0 + s01 * a01[:, None, :] + s11 * a11[:, None, :]

    det = torch.clamp(m00 * m11 - m01 * m10, min=1e-12)
    inv_det = 1.0 / det
    v00 = (m11 * s00 - m01 * s01) * inv_det
    v01 = (m11 * s01 - m01 * s11) * inv_det
    v11 = (-m10 * s01 + m00 * s11) * inv_det

    mu0 = v00 * q0[:, None, :] + v01 * q1[:, None, :]
    mu1 = v01 * q0[:, None, :] + v11 * q1[:, None, :]
    quad = q0[:, None, :] * mu0 + q1[:, None, :] * mu1
    log_bf = 0.5 * (quad - torch.log(det))
    return log_bf, mu0, torch.clamp(v00, min=0.0)


def _torch_rank3_woodbury(
    a00: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a11: torch.Tensor,
    a12: torch.Tensor,
    a22: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    tau1_sq: torch.Tensor,
    rho: torch.Tensor,
    r_sp: torch.Tensor,
    rho_utc: float = RHO_UTC,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact rank-3 Woodbury (step + postseismic + UTC day-0): returns (log_bf, mu0, var0)."""
    s00 = tau1_sq[None, :, None]
    s01 = s00 * (r_sp * rho)
    s11 = s00 * (rho * rho)
    s22 = s00 * (rho_utc * rho_utc)

    m00 = 1.0 + s00 * a00[:, None, :] + s01 * a01[:, None, :]
    m01 = s00 * a01[:, None, :] + s01 * a11[:, None, :]
    m02 = s00 * a02[:, None, :] + s01 * a12[:, None, :]
    m10 = s01 * a00[:, None, :] + s11 * a01[:, None, :]
    m11 = 1.0 + s01 * a01[:, None, :] + s11 * a11[:, None, :]
    m12 = s01 * a02[:, None, :] + s11 * a12[:, None, :]
    m20 = s22 * a02[:, None, :]
    m21 = s22 * a12[:, None, :]
    m22 = 1.0 + s22 * a22[:, None, :]

    c00 = m11 * m22 - m12 * m21
    c01 = -(m10 * m22 - m12 * m20)
    c02 = m10 * m21 - m11 * m20
    c10 = -(m01 * m22 - m02 * m21)
    c11 = m00 * m22 - m02 * m20
    c12 = -(m00 * m21 - m01 * m20)
    c20 = m01 * m12 - m02 * m11
    c21 = -(m00 * m12 - m02 * m10)
    c22 = m00 * m11 - m01 * m10

    det = torch.clamp(m00 * c00 + m01 * c01 + m02 * c02, min=1e-12)
    inv_det = 1.0 / det

    i00, i01, i02 = c00 * inv_det, c10 * inv_det, c20 * inv_det
    i10, i11, i12 = c01 * inv_det, c11 * inv_det, c21 * inv_det
    i22 = c22 * inv_det

    v00 = i00 * s00 + i01 * s01
    v01 = i00 * s01 + i01 * s11
    v02 = i02 * s22
    v11 = i10 * s01 + i11 * s11
    v12 = i12 * s22
    v22 = i22 * s22

    mu0 = v00 * q0[:, None, :] + v01 * q1[:, None, :] + v02 * q2[:, None, :]
    mu1 = v01 * q0[:, None, :] + v11 * q1[:, None, :] + v12 * q2[:, None, :]
    mu2 = v02 * q0[:, None, :] + v12 * q1[:, None, :] + v22 * q2[:, None, :]
    quad = q0[:, None, :] * mu0 + q1[:, None, :] * mu1 + q2[:, None, :] * mu2
    log_bf = 0.5 * (quad - torch.log(det))
    return log_bf, mu0, torch.clamp(v00, min=0.0)


class PhysicsKernelGPModule(nn.Module):
    """Differentiable Physics-Kernel Gaussian Process matching gpsquake.py exactly."""

    def __init__(self, init_params: dict[str, Any] | None = None):
        super().__init__()
        p = dict(default_textbook_params())
        if init_params is not None:
            p.update(init_params)

        self.version = str(p.get("version", "gp"))
        self.use_colored_kernel = bool(p.get("use_colored_kernel", True))
        self.use_quasi_periodic = bool(p.get("use_quasi_periodic", False))
        self.use_eb_noise_scale = bool(p.get("use_eb_noise_scale", True))
        self.use_postseismic = bool(p.get("use_postseismic", True))
        self.use_utc_marginal = bool(p.get("use_utc_marginal", False))
        self.post_min_scale_idx = int(p.get("post_min_scale_idx", 0))
        self.use_spike_guard = bool(p.get("use_spike_guard", False))
        self.spike_kappa = float(p.get("spike_kappa", 5.5))

        # Fixed diffuse offset/velocity priors
        self.register_buffer("sig_0", torch.tensor(p["sig_0"], dtype=torch.float64))
        self.register_buffer("sig_v", torch.tensor(p["sig_v"], dtype=torch.float64))
        eq_is_c = EQ_INT_IS_CENTER if self.use_utc_marginal else EQ_IS_CENTER
        eq_t = EQ_INT_TIMES if self.use_utc_marginal else EQ_TIMES
        self.register_buffer("eq_is_center", torch.tensor(eq_is_c, dtype=torch.bool))
        self.register_buffer("eq_times", torch.tensor(eq_t, dtype=torch.float64))

        # Learnable bounded background kernel hyperparameters (3 components: E, N, U)
        self.raw_sig_a1 = nn.Parameter(torch.tensor(_inv_log_range(p["sig_a1"], 1.0, 40.0), dtype=torch.float64))
        self.raw_sig_a2 = nn.Parameter(torch.tensor(_inv_log_range(p["sig_a2"], 0.4, 20.0), dtype=torch.float64))
        self.raw_ell_qp = nn.Parameter(torch.tensor(_inv_log_range(p["ell_qp"], 1.0, 25.0), dtype=torch.float64))
        self.raw_sig_fl1 = nn.Parameter(torch.tensor(_inv_log_range(p["sig_fl1"], 0.1, 12.0), dtype=torch.float64))
        self.raw_ell_fl1 = nn.Parameter(torch.tensor(_inv_log_range(p["ell_fl1"], 2.0, 35.0), dtype=torch.float64))
        self.raw_sig_fl2 = nn.Parameter(torch.tensor(_inv_log_range(p["sig_fl2"], 0.1, 12.0), dtype=torch.float64))
        self.raw_ell_fl2 = nn.Parameter(torch.tensor(_inv_log_range(p["ell_fl2"], 25.0, 160.0), dtype=torch.float64))
        self.raw_sig_rw = nn.Parameter(torch.tensor(_inv_log_range(p["sig_rw"], 0.1, 12.0), dtype=torch.float64))
        self.raw_ell_rw = nn.Parameter(torch.tensor(_inv_log_range(p["ell_rw"], 90.0, 600.0), dtype=torch.float64))
        self.raw_sig_floor = nn.Parameter(torch.tensor(_inv_log_range(p["sig_floor"], 0.1, 8.0), dtype=torch.float64))
        self.raw_alpha_obs = nn.Parameter(torch.tensor(_inv_log_range(p["alpha_obs"], 0.2, 4.5), dtype=torch.float64))
        self.raw_nu0 = nn.Parameter(torch.tensor(_inv_log_range(p["nu0"], 4.0, 120.0), dtype=torch.float64))

        # Earthquake tectonic scale-mixture priors
        eq_bounds = [(2.0, 15.0), (10.0, 65.0), (45.0, 260.0), (200.0, 1500.0)]
        self.eq_bounds = eq_bounds
        self.raw_tau_eq_h = nn.Parameter(torch.tensor(
            [float(_inv_log_range(p["tau_eq_h"][i], lo, hi)) for i, (lo, hi) in enumerate(eq_bounds)],
            dtype=torch.float64,
        ))
        self.eq_scale_logits = nn.Parameter(torch.tensor(p["eq_scale_logits"], dtype=torch.float64))
        self.raw_gamma_eq_u = nn.Parameter(torch.tensor(float(_inv_log_range(p["gamma_eq_u"], 0.1, 1.5)), dtype=torch.float64))
        self.raw_rho_post = nn.Parameter(torch.tensor(float(_inv_log_range(p["rho_post"], 0.05, 0.75)), dtype=torch.float64))
        self.raw_r_sp = nn.Parameter(torch.tensor(float(_inv_sigmoid_range(p["r_sp"], -0.2, 0.85)), dtype=torch.float64))
        self.logit_p_post = nn.Parameter(torch.tensor(float(p["logit_p_post"]), dtype=torch.float64))
        self.raw_log_eq_off = nn.Parameter(torch.tensor(float(_inv_sigmoid_range(p["log_eq_off_weight"], -7.0, 0.0)), dtype=torch.float64))

        # Slow-slip tectonic scale-mixture priors
        sse_bounds = [(1.5, 8.0), (4.0, 18.0), (10.0, 45.0)]
        self.sse_bounds = sse_bounds
        self.raw_tau_sse_h = nn.Parameter(torch.tensor(
            [float(_inv_log_range(p["tau_sse_h"][i], lo, hi)) for i, (lo, hi) in enumerate(sse_bounds)],
            dtype=torch.float64,
        ))
        self.sse_scale_logits = nn.Parameter(torch.tensor(p["sse_scale_logits"], dtype=torch.float64))
        self.raw_gamma_sse_u = nn.Parameter(torch.tensor(float(_inv_log_range(p["gamma_sse_u"], 0.05, 1.2)), dtype=torch.float64))
        self.sse_tau_logits = nn.Parameter(torch.tensor(p["sse_tau_logits"], dtype=torch.float64))

        # Class calibration (anchor seasonal prior at 0; learn eq & sse biases + BF temperature)
        self.class_lp_12 = nn.Parameter(torch.tensor(p["class_log_prior"][1:], dtype=torch.float64))
        self.raw_bf_temp = nn.Parameter(torch.tensor(float(_inv_log_range(p["bf_temp"], 0.25, 5.0)), dtype=torch.float64))

    def constrained_params(self) -> dict[str, torch.Tensor]:
        tau_eq_h = torch.stack([
            _log_range(self.raw_tau_eq_h[i], lo, hi) for i, (lo, hi) in enumerate(self.eq_bounds)
        ])
        tau_sse_h = torch.stack([
            _log_range(self.raw_tau_sse_h[i], lo, hi) for i, (lo, hi) in enumerate(self.sse_bounds)
        ])
        class_lp = torch.cat([torch.zeros(1, dtype=torch.float64), self.class_lp_12])
        return {
            "sig_a1": _log_range(self.raw_sig_a1, 1.0, 40.0),
            "sig_a2": _log_range(self.raw_sig_a2, 0.4, 20.0),
            "ell_qp": _log_range(self.raw_ell_qp, 1.0, 25.0),
            "sig_fl1": _log_range(self.raw_sig_fl1, 0.1, 12.0),
            "ell_fl1": _log_range(self.raw_ell_fl1, 2.0, 35.0),
            "sig_fl2": _log_range(self.raw_sig_fl2, 0.1, 12.0),
            "ell_fl2": _log_range(self.raw_ell_fl2, 25.0, 160.0),
            "sig_rw": _log_range(self.raw_sig_rw, 0.1, 12.0),
            "ell_rw": _log_range(self.raw_ell_rw, 90.0, 600.0),
            "sig_floor": _log_range(self.raw_sig_floor, 0.1, 8.0),
            "alpha_obs": _log_range(self.raw_alpha_obs, 0.2, 4.5),
            "nu0": _log_range(self.raw_nu0, 4.0, 120.0),
            "tau_eq_h": tau_eq_h,
            "eq_scale_logits": self.eq_scale_logits,
            "gamma_eq_u": _log_range(self.raw_gamma_eq_u, 0.1, 1.5),
            "rho_post": _log_range(self.raw_rho_post, 0.05, 0.75),
            "r_sp": _sigmoid_range(self.raw_r_sp, -0.2, 0.85),
            "logit_p_post": self.logit_p_post,
            "log_eq_off_weight": _sigmoid_range(self.raw_log_eq_off, -7.0, 0.0),
            "tau_sse_h": tau_sse_h,
            "sse_scale_logits": self.sse_scale_logits,
            "gamma_sse_u": _log_range(self.raw_gamma_sse_u, 0.05, 1.2),
            "sse_tau_logits": self.sse_tau_logits,
            "class_log_prior": class_lp,
            "bf_temp": _log_range(self.raw_bf_temp, 0.25, 5.0),
        }

    def export_numpy_params(self, widen_mm: np.ndarray | None = None) -> dict[str, Any]:
        with torch.no_grad():
            cp = self.constrained_params()
            out: dict[str, Any] = {
                "version": self.version,
                "use_colored_kernel": self.use_colored_kernel,
                "use_quasi_periodic": self.use_quasi_periodic,
                "use_eb_noise_scale": self.use_eb_noise_scale,
                "use_postseismic": self.use_postseismic,
                "use_utc_marginal": self.use_utc_marginal,
                "post_min_scale_idx": self.post_min_scale_idx,
                "use_spike_guard": self.use_spike_guard,
                "use_svgp_head": False,
                "spike_kappa": self.spike_kappa,
                "sig_0": self.sig_0.cpu().numpy().astype(np.float64),
                "sig_v": self.sig_v.cpu().numpy().astype(np.float64),
                "widen_mm": (
                    np.asarray(widen_mm, dtype=np.float64)
                    if widen_mm is not None
                    else np.ones(3, dtype=np.float64)
                ),
            }
            for k, v in cp.items():
                arr = v.cpu().numpy().astype(np.float64)
                out[k] = float(arr) if arr.ndim == 0 else arr
            return out

    def forward(
        self,
        t_nodes: torch.Tensor,
        y_nodes: torch.Tensor,
        var_obs: torch.Tensor,
        counts: torch.Tensor,
        node_mask: torch.Tensor,
        pre_mask: torch.Tensor,
        phi_all: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Batched exact Physics-Kernel GP forward pass over [B, M_MAX]."""
        B, M = t_nodes.shape
        device = t_nodes.device
        cp = self.constrained_params()

        u = t_nodes / YEAR_DAYS
        du = u[:, :, None] - u[:, None, :]  # [B, M, M]
        dt = torch.abs(t_nodes[:, :, None] - t_nodes[:, None, :])
        cos1 = torch.cos(TWO_PI * du)
        cos2 = torch.cos(2.0 * TWO_PI * du)
        u_outer = u[:, :, None] * u[:, None, :]

        pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
        eye_M = torch.eye(M, dtype=torch.float64, device=device)[None, :, :]
        eye_P = torch.eye(M_PRE_MAX, dtype=torch.float64, device=device)[None, :, :]
        pre_pair = pre_mask[:, :, None] & pre_mask[:, None, :]
        m_pre_cnt = pre_mask.sum(dim=1).to(torch.float64)  # [B]

        n_eq = len(EQ_INT_TIMES) if self.use_utc_marginal else len(EQ_TIMES)
        n_utc = n_eq if self.use_utc_marginal else 0
        n_pt = len(EQ_POST_TAUS) if self.use_postseismic else 0
        n_sse = len(SSE_TIMES) * len(SSE_TAUS)
        n_eq_s = 4
        n_sse_s = 3

        eq_scale_lw = F.log_softmax(cp["eq_scale_logits"], dim=0)
        eq_time_raw = torch.where(
            self.eq_is_center,
            torch.zeros(n_eq, dtype=torch.float64, device=device),
            cp["log_eq_off_weight"].expand(n_eq),
        )
        eq_time_lw = F.log_softmax(eq_time_raw, dim=0)

        if self.use_postseismic:
            p_post = torch.sigmoid(cp["logit_p_post"])
            lp_pure_val = torch.log(torch.clamp(1.0 - p_post, min=1e-6))
            lp_post_val = torch.log(torch.clamp(p_post, min=1e-6)) - float(np.log(n_pt))
            mask_post_s = torch.arange(n_eq_s, device=device) >= self.post_min_scale_idx
            log_w_pure_s = torch.where(mask_post_s, lp_pure_val, torch.zeros_like(lp_pure_val))
            log_w_post_s = torch.where(mask_post_s, lp_post_val, torch.full_like(lp_post_val, -1e9))
        else:
            log_w_pure_s = torch.zeros(n_eq_s, dtype=torch.float64, device=device)
            log_w_post_s = torch.full((n_eq_s,), -1e9, dtype=torch.float64, device=device)

        sse_scale_lw = F.log_softmax(cp["sse_scale_logits"], dim=0)
        sse_tau_lw = F.log_softmax(cp["sse_tau_logits"], dim=0)
        sse_grid_lw = (
            torch.full((len(SSE_TIMES), 1), -float(np.log(len(SSE_TIMES))), dtype=torch.float64, device=device)
            + sse_tau_lw[None, :]
        ).reshape(-1)

        lbf_eq_pure = torch.zeros((B, n_eq_s, n_eq), dtype=torch.float64, device=device)
        mu_eq_pure = []
        var_eq_pure = []

        if self.use_postseismic:
            lbf_eq_post = torch.zeros((B, n_eq_s, n_eq * n_pt), dtype=torch.float64, device=device)
            mu_eq_post_s = []
            var_eq_post_s = []
            step_rep = torch.repeat_interleave(torch.arange(n_eq, device=device), n_pt)
        else:
            lbf_eq_post = None
            mu_eq_post_s, var_eq_post_s = [], []

        lbf_sse = torch.zeros((B, n_sse_s, n_sse), dtype=torch.float64, device=device)
        mu_sse = []
        var_sse = []
        pre_nll_sum = torch.zeros(B, dtype=torch.float64, device=device)

        rho = cp["rho_post"]
        r_sp = cp["r_sp"]

        for c in range(3):
            k_seas = (cp["sig_a1"][c] ** 2) * cos1 + (cp["sig_a2"][c] ** 2) * cos2
            if self.use_quasi_periodic:
                k_seas = k_seas * torch.exp(-0.5 * (du / cp["ell_qp"][c]) ** 2)
            k_mean = (self.sig_0[c] ** 2) + (self.sig_v[c] ** 2) * u_outer + k_seas

            if self.use_colored_kernel:
                z_rw = (float(np.sqrt(3.0)) * dt) / cp["ell_rw"][c]
                k_color = (
                    (cp["sig_fl1"][c] ** 2) * torch.exp(-dt / cp["ell_fl1"][c])
                    + (cp["sig_fl2"][c] ** 2) * torch.exp(-dt / cp["ell_fl2"][c])
                    + (cp["sig_rw"][c] ** 2) * (1.0 + z_rw) * torch.exp(-z_rw)
                )
            else:
                k_color = torch.zeros_like(k_mean)

            dw = (cp["sig_floor"][c] ** 2) / counts + (cp["alpha_obs"][c] ** 2) * var_obs[:, :, c] + 1e-5

            # Pre-event block (exact Cholesky for EB noise scale + Type-II marginal likelihood anchor)
            k_pre_raw = k_mean[:, :M_PRE_MAX, :M_PRE_MAX] + k_color[:, :M_PRE_MAX, :M_PRE_MAX]
            k_pre_raw = k_pre_raw + torch.diag_embed(dw[:, :M_PRE_MAX])
            k_pre = torch.where(pre_pair, k_pre_raw, eye_P)
            L_pre = torch.linalg.cholesky(k_pre)
            y_pre = torch.where(pre_mask, y_nodes[:, :M_PRE_MAX, c], torch.zeros_like(y_nodes[:, :M_PRE_MAX, c]))
            alpha_pre = torch.linalg.solve_triangular(L_pre, y_pre.unsqueeze(-1), upper=False).squeeze(-1)
            quad_pre = torch.sum(alpha_pre * alpha_pre, dim=1)
            logdet_pre = 2.0 * torch.sum(torch.log(torch.diagonal(L_pre, dim1=1, dim2=2)), dim=1)
            # Negative log marginal likelihood per pre-event node (anchors generative GP calibration)
            pre_nll_sum = pre_nll_sum + 0.5 * (quad_pre + logdet_pre) / torch.clamp(m_pre_cnt, min=10.0)

            if self.use_eb_noise_scale:
                dof = torch.clamp(m_pre_cnt - 6.0, min=10.0)
                s2 = (cp["nu0"][c] + quad_pre) / (cp["nu0"][c] + dof)
                s2 = torch.where(m_pre_cnt >= 16.0, torch.clamp(s2, 0.25, 16.0), torch.ones_like(s2))
            else:
                s2 = torch.ones(B, dtype=torch.float64, device=device)

            k_tot_raw = k_mean + s2[:, None, None] * k_color + torch.diag_embed(s2[:, None] * dw)
            k_tot = torch.where(pair_mask, k_tot_raw, eye_M)
            L_c = torch.linalg.cholesky(k_tot)

            yc = torch.where(node_mask, y_nodes[:, :, c], torch.zeros_like(y_nodes[:, :, c]))
            rhs = torch.cat([yc.unsqueeze(-1), phi_all], dim=-1)  # [B, M, 1 + P]
            sol = torch.linalg.solve_triangular(L_c, rhs, upper=False)
            y_tilde = sol[:, :, 0]  # [B, M]
            W_all = sol[:, :, 1:]  # [B, M, P]

            W_step = W_all[:, :, :n_eq]
            W_utc = W_all[:, :, n_eq : n_eq + n_utc]
            W_post = W_all[:, :, n_eq + n_utc : n_eq + n_utc + n_eq * n_pt]
            W_sse = W_all[:, :, n_eq + n_utc + n_eq * n_pt :]

            tau_eq_c2 = (cp["tau_eq_h"] * (cp["gamma_eq_u"] if c == 2 else 1.0)) ** 2  # [S]
            tau_sse_c2 = (cp["tau_sse_h"] * (cp["gamma_sse_u"] if c == 2 else 1.0)) ** 2

            # 1a. Pure step (rank-1 legacy, or rank-2 with exact continuous UTC day-0)
            a_step = torch.sum(W_step * W_step, dim=1)  # [B, n_eq]
            q_step = torch.einsum("bmh,bm->bh", W_step, y_tilde)
            if self.use_utc_marginal:
                a_utc = torch.sum(W_utc * W_utc, dim=1)
                q_utc = torch.einsum("bmh,bm->bh", W_utc, y_tilde)
                a_su = torch.sum(W_step * W_utc, dim=1)
                lb1, m1, v1 = _torch_rank2_woodbury(a_step, a_su, a_utc, q_step, q_utc, tau_eq_c2, RHO_UTC, 0.0)
            else:
                denom = 1.0 + tau_eq_c2[None, :, None] * a_step[:, None, :]
                v1 = tau_eq_c2[None, :, None] / denom
                m1 = v1 * q_step[:, None, :]
                lb1 = 0.5 * (q_step[:, None, :] * m1 - torch.log(denom))
            lbf_eq_pure = lbf_eq_pure + lb1
            mu_eq_pure.append(m1)
            var_eq_pure.append(v1)

            # 1b. Step + postseismic log (rank-2 legacy, or rank-3 with UTC day-0)
            if self.use_postseismic:
                a00 = a_step[:, step_rep]
                q0 = q_step[:, step_rep]
                a11 = torch.sum(W_post * W_post, dim=1)
                q1 = torch.einsum("bmh,bm->bh", W_post, y_tilde)
                a01 = torch.sum(W_step[:, :, step_rep] * W_post, dim=1)
                if self.use_utc_marginal:
                    a22 = a_utc[:, step_rep]
                    q2 = q_utc[:, step_rep]
                    a02 = a_su[:, step_rep]
                    a12 = torch.sum(W_post * W_utc[:, :, step_rep], dim=1)
                    lb2, mu0, v00 = _torch_rank3_woodbury(
                        a00, a01, a02, a11, a12, a22, q0, q1, q2, tau_eq_c2, rho, r_sp, RHO_UTC
                    )
                else:
                    lb2, mu0, v00 = _torch_rank2_woodbury(a00, a01, a11, q0, q1, tau_eq_c2, rho, r_sp)
                lbf_eq_post = lbf_eq_post + lb2
                mu_eq_post_s.append(mu0)
                var_eq_post_s.append(v00)

            # 2. Slow-slip ramp (rank-1)
            a_sse = torch.sum(W_sse * W_sse, dim=1)
            q_sse = torch.einsum("bmh,bm->bh", W_sse, y_tilde)
            denom_s = 1.0 + tau_sse_c2[None, :, None] * a_sse[:, None, :]
            vs = tau_sse_c2[None, :, None] / denom_s
            ms = vs * q_sse[:, None, :]
            lbs = 0.5 * (q_sse[:, None, :] * ms - torch.log(denom_s))
            lbf_sse = lbf_sse + lbs
            mu_sse.append(ms)
            var_sse.append(vs)

        # Combine hypotheses via exact logsumexp
        lw_eq_pure = eq_scale_lw[:, None] + eq_time_lw[None, :] + log_w_pure_s[:, None]
        lp_eq_pure = (lbf_eq_pure + lw_eq_pure[None, :, :]).reshape(B, -1)

        mu_eq_pure_t = torch.stack(mu_eq_pure, dim=1).reshape(B, 3, -1)
        var_eq_pure_t = torch.stack(var_eq_pure, dim=1).reshape(B, 3, -1)

        if self.use_postseismic:
            eq_time_rep_lw = torch.repeat_interleave(eq_time_lw, n_pt)
            lw_eq_post = eq_scale_lw[:, None] + eq_time_rep_lw[None, :] + log_w_post_s[:, None]
            lp_eq_post = (lbf_eq_post + lw_eq_post[None, :, :]).reshape(B, -1)
            eq_all_lp = torch.cat([lp_eq_pure, lp_eq_post], dim=1)
            mu_eq_all = torch.cat([mu_eq_pure_t, torch.stack(mu_eq_post_s, dim=1).reshape(B, 3, -1)], dim=2)
            var_eq_all = torch.cat([var_eq_pure_t, torch.stack(var_eq_post_s, dim=1).reshape(B, 3, -1)], dim=2)
        else:
            eq_all_lp = lp_eq_pure
            mu_eq_all = mu_eq_pure_t
            var_eq_all = var_eq_pure_t

        log_bf_eq = torch.logsumexp(eq_all_lp, dim=1)  # [B]
        w_eq = torch.softmax(eq_all_lp, dim=1)  # [B, H_eq]
        disp_eq = torch.einsum("bch,bh->bc", mu_eq_all, w_eq)
        var_eq = torch.einsum("bch,bh->bc", var_eq_all + (mu_eq_all - disp_eq.unsqueeze(-1)) ** 2, w_eq)

        lw_sse = sse_scale_lw[:, None] + sse_grid_lw[None, :]
        sse_all_lp = (lbf_sse + lw_sse[None, :, :]).reshape(B, -1)
        log_bf_sse = torch.logsumexp(sse_all_lp, dim=1)
        w_sse = torch.softmax(sse_all_lp, dim=1)
        mu_sse_all = torch.stack(mu_sse, dim=1).reshape(B, 3, -1)
        var_sse_all = torch.stack(var_sse, dim=1).reshape(B, 3, -1)
        disp_sse = torch.einsum("bch,bh->bc", mu_sse_all, w_sse)
        var_sse_c = torch.einsum("bch,bh->bc", var_sse_all + (mu_sse_all - disp_sse.unsqueeze(-1)) ** 2, w_sse)

        inv_temp = 1.0 / cp["bf_temp"]
        bf_stack = torch.stack([torch.zeros_like(log_bf_eq), log_bf_eq, log_bf_sse], dim=1)
        logits = cp["class_log_prior"][None, :] + inv_temp * bf_stack
        probs = torch.softmax(logits, dim=1)

        p0, p1, p2 = probs[:, 0:1], probs[:, 1:2], probs[:, 2:3]
        disp_bma = p1 * disp_eq + p2 * disp_sse
        var_bma = (
            p0 * (disp_bma ** 2)
            + p1 * (var_eq + (disp_eq - disp_bma) ** 2)
            + p2 * (var_sse_c + (disp_sse - disp_bma) ** 2)
        )
        return {
            "logits": logits,
            "probs": probs,
            "disp": disp_bma,
            "var": torch.clamp(var_bma, min=1e-6),
            "pre_nll": pre_nll_sum / 3.0,
        }


def train_physics_gp(
    train_bank: dict[str, np.ndarray],
    init_params: dict[str, Any],
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 0.04,
    lml_weight: float = 0.35,
    prior_reg: float = 0.08,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit Physics-Kernel GP hyperparameters strictly on a simulated training bank."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PhysicsKernelGPModule(init_params)
    packed = pack_compressed_bank(
        train_bank,
        use_postseismic=model.use_postseismic,
        use_utc_marginal=model.use_utc_marginal,
        use_spike_guard=model.use_spike_guard,
        spike_kappa=model.spike_kappa,
    )
    n = len(packed["label"])

    # Freeze inactive kernel params cleanly
    if not model.use_colored_kernel:
        for nm in ("raw_sig_fl1", "raw_ell_fl1", "raw_sig_fl2", "raw_ell_fl2", "raw_sig_rw", "raw_ell_rw"):
            getattr(model, nm).requires_grad_(False)
    if not model.use_quasi_periodic:
        model.raw_ell_qp.requires_grad_(False)
    if not model.use_eb_noise_scale:
        model.raw_nu0.requires_grad_(False)
    if not model.use_postseismic:
        for nm in ("raw_rho_post", "raw_r_sp", "logit_p_post"):
            getattr(model, nm).requires_grad_(False)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_params = model.export_numpy_params()

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        tot_loss, tot_cls, tot_disp, tot_lml, nb = 0.0, 0.0, 0.0, 0.0, 0
        for s in range(0, n, batch_size):
            idx = torch.from_numpy(perm[s : s + batch_size])
            out = model(
                packed["t_nodes"][idx],
                packed["y_nodes"][idx],
                packed["var_obs"][idx],
                packed["counts"][idx],
                packed["node_mask"][idx],
                packed["pre_mask"][idx],
                packed["phi_all"][idx],
            )
            y_cls = packed["label"][idx]
            y_d = packed["truth_mm"][idx]

            loss_cls = F.cross_entropy(out["logits"], y_cls)
            # Scale-normalized displacement accuracy + gentle beta-NLL calibration loss
            d_scale = torch.clamp(torch.linalg.norm(y_d, dim=1, keepdim=True), min=5.0)
            rel_err = (out["disp"] - y_d) / d_scale
            loss_disp_mse = F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=0.25)
            # Gaussian NLL on displacement (weighted by stopgrad variance^0.5 -> beta-NLL 0.5)
            var_c = out["var"]
            nll_c = 0.5 * (torch.log(var_c) + ((out["disp"] - y_d) ** 2) / var_c)
            beta_w = var_c.detach().pow(0.5)
            loss_nll = torch.mean(beta_w * nll_c) / (torch.mean(beta_w) + 1e-6)
            loss_lml = torch.mean(torch.clamp(out["pre_nll"], max=15.0))
            # Gentle prior anchoring class log-priors near zero so Bayes factors carry class separation
            loss_prior = prior_reg * torch.sum(model.class_lp_12 ** 2)

            loss = loss_cls + 2.0 * loss_disp_mse + 0.08 * loss_nll + lml_weight * loss_lml + loss_prior

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item())
            tot_cls += float(loss_cls.item())
            tot_disp += float(loss_disp_mse.item())
            tot_lml += float(loss_lml.item())
            nb += 1
        sched.step()
        avg_loss = tot_loss / max(nb, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_params = model.export_numpy_params()
        if verbose and (ep == 1 or ep % 6 == 0 or ep == epochs):
            print(
                f"  [{model.version}] ep {ep:02d}/{epochs}  loss={avg_loss:.4f}  "
                f"cls={tot_cls/nb:.4f}  disp={tot_disp/nb:.4f}  pre_lml={tot_lml/nb:.4f}",
                flush=True,
            )

    return best_params


def train_svgp_readout(
    train_bank: dict[str, np.ndarray],
    base_params: dict[str, Any],
    n_inducing: int = 48,
    epochs: int = 120,
    lr: float = 0.03,
    rkhs_reg: float = 5e-3,
    classify_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit an ARD RBF-kernel Sparse GP (inducing-point RKHS/SVGP) readout over the 18
    Physics-GP sufficient statistics strictly on the simulated training bank."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Extract Physics-GP sufficient statistics + base logits & conditional displacements on train_bank
    t_grid = train_bank["t_grid"].astype(np.float64)
    y_all, s_all, m_all = train_bank["y"], train_bank["sig"], train_bank["mask"]
    n = len(y_all)

    feats = np.zeros((n, 18), dtype=np.float64)
    base_logits = np.zeros((n, 3), dtype=np.float64)
    d_eq_arr = np.zeros((n, 3), dtype=np.float64)
    d_sse_arr = np.zeros((n, 3), dtype=np.float64)

    # Use core Physics-GP without SVGP head
    bp = dict(base_params)
    bp["use_svgp_head"] = False

    for i in range(n):
        mk = m_all[i]
        res = predict_single(t_grid[mk], y_all[i, mk], s_all[i, mk], bp, return_curves=False, return_internals=True)
        base_logits[i] = res["_base_logits"]
        feats[i] = res["_svgp_feat"]
        d_eq_arr[i] = res["_disp_eq_mm"]
        d_sse_arr[i] = res["_disp_sse_mm"]

    x_mean = np.mean(feats, axis=0)
    x_std = np.maximum(np.std(feats, axis=0), 1e-3)
    X = torch.from_numpy((feats - x_mean) / x_std)
    BL = torch.from_numpy(base_logits)
    DEQ = torch.from_numpy(d_eq_arr)
    DSSE = torch.from_numpy(d_sse_arr)
    Y_cls = torch.from_numpy(train_bank["label"].astype(np.int64))
    Y_d = torch.from_numpy(train_bank["truth_mm"].astype(np.float64))

    # Initialize inducing points by stratified random draw from standardized features
    ind_idx = []
    for c in range(3):
        c_idx = np.where(train_bank["label"] == c)[0]
        ind_idx.extend(rng.choice(c_idx, size=n_inducing // 3, replace=False).tolist())
    Z = nn.Parameter(X[ind_idx].clone())
    raw_ell = nn.Parameter(torch.full((18,), float(np.log(2.5)), dtype=torch.float64))
    alpha_cls = nn.Parameter(torch.zeros((n_inducing, 3), dtype=torch.float64))
    b_cls = nn.Parameter(torch.zeros(3, dtype=torch.float64))
    alpha_disp = nn.Parameter(torch.zeros((n_inducing, 3), dtype=torch.float64))
    b_disp = nn.Parameter(torch.zeros(3, dtype=torch.float64))

    opt_params = [Z, raw_ell, alpha_cls, b_cls] if classify_only else [Z, raw_ell, alpha_cls, b_cls, alpha_disp, b_disp]
    opt = torch.optim.Adam(opt_params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    for ep in range(1, epochs + 1):
        ell = torch.clamp(torch.exp(raw_ell), 0.3, 20.0)
        # K_xz: [N, M_u]
        diff_xz = (X[:, None, :] - Z[None, :, :]) / ell[None, None, :]
        K_xz = torch.exp(-0.5 * torch.sum(diff_xz * diff_xz, dim=-1))
        # K_uu: [M_u, M_u] for exact RKHS GP prior norm alpha^T K_uu alpha
        diff_uu = (Z[:, None, :] - Z[None, :, :]) / ell[None, None, :]
        K_uu = torch.exp(-0.5 * torch.sum(diff_uu * diff_uu, dim=-1)) + 1e-4 * torch.eye(n_inducing, dtype=torch.float64)

        logits = BL + b_cls[None, :] + K_xz @ alpha_cls
        probs = torch.softmax(logits, dim=1)
        if classify_only:
            disp = probs[:, 1:2] * DEQ + probs[:, 2:3] * DSSE
            reg = rkhs_reg * torch.sum(alpha_cls * (K_uu @ alpha_cls))
        else:
            delta_s = torch.clamp(b_disp[None, :] + K_xz @ alpha_disp, -0.5, 0.5)
            mult = torch.exp(delta_s)
            disp = probs[:, 1:2] * (DEQ * mult) + probs[:, 2:3] * (DSSE * mult)
            reg = rkhs_reg * (
                torch.sum(alpha_cls * (K_uu @ alpha_cls)) + torch.sum(alpha_disp * (K_uu @ alpha_disp))
            )

        loss_cls = F.cross_entropy(logits, Y_cls)
        d_scale = torch.clamp(torch.linalg.norm(Y_d, dim=1, keepdim=True), min=5.0)
        loss_disp = F.smooth_l1_loss((disp - Y_d) / d_scale, torch.zeros_like(Y_d), beta=0.25)
        loss = loss_cls + (0.5 if classify_only else 1.5) * loss_disp + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    out = dict(bp)
    out["use_svgp_head"] = True
    out["svgp_x_mean"] = x_mean.astype(np.float64)
    out["svgp_x_std"] = x_std.astype(np.float64)
    out["svgp_Z"] = Z.detach().cpu().numpy().astype(np.float64)
    out["svgp_ell"] = torch.clamp(torch.exp(raw_ell), 0.3, 20.0).detach().cpu().numpy().astype(np.float64)
    out["svgp_alpha_cls"] = alpha_cls.detach().cpu().numpy().astype(np.float64)
    out["svgp_b_cls"] = b_cls.detach().cpu().numpy().astype(np.float64)
    out["svgp_alpha_disp"] = alpha_disp.detach().cpu().numpy().astype(np.float64)
    out["svgp_b_disp"] = b_disp.detach().cpu().numpy().astype(np.float64)
    return out

