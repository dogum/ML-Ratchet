"""Generate simulated GNSS training and frozen validation banks (p1, and later p2).

Zero real tectonic labels are ever used here:
  - p1_synth: pure-physics Okada (1985) signals + synthetic power-law colored noise + synthetic gaps.
  - p1: textbook Okada (1985) signals laid into REAL quiet NGL station backgrounds from
        work/noise_pool.npz (train_noise 170 stations for training; disjoint val_noise 30 stations
        for frozen validation).
  - p2: updated physics after the dev twin test (calibrated noise/glitches, postseismic ratios,
        Cascadia-range slow-slip amplitudes & durations, near-event gap clustering).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths as _P
from noise import T_GRID, T_LEN
from simulator import inject_tectonic_signal, synthesize_background


PHYSICS_CONFIGS = {
    # p1_synth: pure synthetic textbook physics (no real NGL backgrounds)
    "p1_synth": {
        "use_real_noise": False,
        "eq_min_horiz_mm": 3.0,
        "eq_max_horiz_mm": 1500.0,
        "eq_epoch_jitter_days": 1.5,
        "eq_partial_day": True,
        "postseismic_prob": 0.60,
        "post_ratio_min": 0.05,
        "post_ratio_max": 0.30,
        "sse_min_horiz_mm": 2.5,
        "sse_max_horiz_mm": 18.0,
        "sse_epoch_jitter_days": 12.0,
        "sse_tau_min": 4.0,
        "sse_tau_max": 24.0,
        "flicker_mult": 1.0,
        "rw_mult": 1.0,
        "seasonal_mult": 1.0,
        "seasonal_mod": 0.30,
        "gap_prob": 0.06,
        "spike_prob": 0.0,
    },
    # p1: textbook Okada signals laid into REAL quiet NGL backdrops (before seeing dev)
    "p1": {
        "use_real_noise": True,
        "eq_min_horiz_mm": 3.0,
        "eq_max_horiz_mm": 1500.0,
        "eq_epoch_jitter_days": 1.5,
        "eq_partial_day": True,
        "postseismic_prob": 0.60,
        "post_ratio_min": 0.05,
        "post_ratio_max": 0.30,
        "sse_min_horiz_mm": 2.5,
        "sse_max_horiz_mm": 18.0,
        "sse_epoch_jitter_days": 12.0,
        "sse_tau_min": 4.0,
        "sse_tau_max": 24.0,
        "extra_gap_near_eq_prob": 0.0,
        "spike_prob": 0.0,
    },
    # p2: calibrated from the dev twin test (Simeonof 2020 + Amatrice 2016 + 2010-2016 Cascadia ETS
    # + 25 dev quiet stations): real NGL quiet backdrops (1-5d blunders preserved) with noise-scale
    # diversity, occasional 1-day GNSS spikes, near-quake outages, wider postseismic ratio (up to 0.38),
    # and recurrent prior Cascadia-like ETS in the pre-event background [-360, -180] d.
    "p2": {
        "use_real_noise": True,
        "noise_scale_lo": 0.85,
        "noise_scale_hi": 1.25,
        "eq_min_horiz_mm": 3.0,
        "eq_max_horiz_mm": 1800.0,
        "eq_epoch_jitter_days": 1.5,
        "eq_partial_day": True,
        "postseismic_prob": 0.70,
        "post_ratio_min": 0.05,
        "post_ratio_max": 0.38,
        "sse_min_horiz_mm": 2.2,
        "sse_max_horiz_mm": 16.0,
        "sse_epoch_jitter_days": 14.0,
        "sse_tau_min": 4.5,
        "sse_tau_max": 26.0,
        "extra_gap_near_eq_prob": 0.12,
        "spike_prob": 0.003,
        "prior_sse_prob": 0.35,
    },
}


def _apply_synthetic_gaps(rng: np.random.Generator, gap_prob: float) -> np.ndarray:
    mask = np.ones(T_LEN, dtype=bool)
    # Random single-day dropouts
    mask &= rng.random(T_LEN) >= gap_prob
    # Occasional multi-day outage block
    if rng.random() < 0.30:
        start = int(rng.integers(0, T_LEN - 20))
        length = int(rng.integers(3, 25))
        mask[start : start + length] = False
    # Guarantee minimum completeness matching data pipeline
    if np.sum(mask & (T_GRID <= -15)) < 200:
        mask[:250] = True
    if np.sum(mask & (T_GRID >= 5)) < 25:
        mask[-40:] = True
    return mask


def _inject_real_world_perturbations(
    y: np.ndarray,
    sig: np.ndarray,
    mask: np.ndarray,
    cls: int,
    t_ev: float,
    rng: np.random.Generator,
    cfg: dict,
):
    """Optional p2 perturbations calibrated from dev twin tests (spikes, near-event outages, etc.)."""
    # 1. Occasional isolated 1-day GNSS radome/multipath spikes (if enabled in p2)
    spike_prob = float(cfg.get("spike_prob", 0.0))
    if spike_prob > 0.0:
        valid_idx = np.where(mask)[0]
        n_spikes = rng.binomial(len(valid_idx), spike_prob)
        if n_spikes > 0:
            chosen = rng.choice(valid_idx, size=n_spikes, replace=False)
            for idx in chosen:
                # 1-day outlier spike, heavier on vertical than horizontal
                y[idx, 0] += rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 18.0)
                y[idx, 1] += rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 18.0)
                y[idx, 2] += rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 45.0)

    # 2. Optional short outage right around a large earthquake (telemetry drop / site visit)
    eq_gap_prob = float(cfg.get("extra_gap_near_eq_prob", 0.0))
    if cls == 1 and eq_gap_prob > 0.0 and rng.random() < eq_gap_prob:
        g_len = int(rng.integers(1, 8))
        g_start = int(round(t_ev - T_GRID[0]))
        g_end = min(T_LEN, g_start + g_len)
        if g_start >= 0:
            mask[g_start:g_end] = False
            y[g_start:g_end, :] = 0.0

    # 3. Optional additional slow hydrologic / non-tectonic seasonal wander (for p2 if dev twins show it)
    extra_rw = float(cfg.get("extra_rw_mm", 0.0))
    if extra_rw > 0.0 and rng.random() < cfg.get("extra_rw_prob", 0.5):
        for c, mult in enumerate([1.0, 1.0, 2.5]):
            step_rw = rng.normal(0.0, extra_rw * mult / np.sqrt(365.25), size=T_LEN)
            rw = np.cumsum(step_rw)
            rw -= np.mean(rw)
            y[mask, c] += rw[mask]

    # 4. Optional earlier background Cascadia-like transient in [-365, -140] (recurrent ETS cycle on subduction stations)
    prior_sse_prob = float(cfg.get("prior_sse_prob", 0.0))
    if cls == 2 and prior_sse_prob > 0.0 and rng.random() < prior_sse_prob:
        from simulator import draw_okada_slow_slip_vector
        prev_vec, _ = draw_okada_slow_slip_vector(rng, cfg)
        t_prev = float(rng.uniform(-340.0, -150.0))
        tau_prev = float(rng.uniform(6.0, 18.0))
        ramp_prev = 0.5 * (1.0 + np.tanh((T_GRID - t_prev) / tau_prev))
        for c in range(3):
            y[mask, c] += prev_vec[c] * ramp_prev[mask]


def generate_bank(
    name: str,
    n_per_class: int,
    seed: int,
    cfg: dict,
    noise_y: np.ndarray | None = None,
    noise_sig: np.ndarray | None = None,
    noise_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Generate a balanced 3-class simulated bank of size 3 * n_per_class."""
    rng = np.random.default_rng(seed)
    n_total = 3 * n_per_class
    ys = np.zeros((n_total, T_LEN, 3), dtype=np.float32)
    sigs = np.ones((n_total, T_LEN, 3), dtype=np.float32)
    masks = np.zeros((n_total, T_LEN), dtype=bool)
    labels = np.zeros(n_total, dtype=np.int32)
    truth_mm = np.zeros((n_total, 3), dtype=np.float32)
    t_evs = np.zeros(n_total, dtype=np.float32)
    tau_sses = np.zeros(n_total, dtype=np.float32)
    post_mm = np.zeros((n_total, 3), dtype=np.float32)

    use_real = bool(cfg.get("use_real_noise", True))
    n_noise = len(noise_y) if noise_y is not None else 0

    k = 0
    for cls in (0, 1, 2):
        for _ in range(n_per_class):
            if use_real:
                j = int(rng.integers(0, n_noise))
                y_bg = noise_y[j].astype(np.float64, copy=True)  # (426, 3)
                sig_bg = noise_sig[j].astype(np.float64, copy=True)
                m_bg = noise_mask[j].copy()
                # Optional small amplitude scaling to widen station-noise diversity in p2
                n_scale_lo = float(cfg.get("noise_scale_lo", 1.0))
                n_scale_hi = float(cfg.get("noise_scale_hi", 1.0))
                if n_scale_hi > n_scale_lo:
                    sc = float(rng.uniform(n_scale_lo, n_scale_hi))
                    y_bg[m_bg] *= sc
                    sig_bg[m_bg] *= sc
            else:
                y3, s3 = synthesize_background(T_GRID, rng, cfg)
                y_bg = y3.T
                sig_bg = s3.T
                m_bg = _apply_synthetic_gaps(rng, float(cfg.get("gap_prob", 0.06)))
                y_bg[~m_bg] = 0.0

            # Inject physical tectonic signal strictly at valid days
            y_valid, truth = inject_tectonic_signal(
                T_GRID[m_bg], y_bg[m_bg].T, cls, rng, cfg
            )
            y_out = np.zeros((T_LEN, 3), dtype=np.float64)
            y_out[m_bg] = y_valid.T

            _inject_real_world_perturbations(
                y_out, sig_bg, m_bg, cls, float(truth["t_ev"]), rng, cfg
            )

            # Re-center by pre-event median (identical preprocessing to real windows!)
            pre = m_bg & (T_GRID <= -15.0)
            y_out[m_bg] -= np.median(y_out[pre], axis=0)
            y_out[~m_bg] = 0.0

            ys[k] = y_out.astype(np.float32)
            sigs[k] = sig_bg.astype(np.float32)
            masks[k] = m_bg
            labels[k] = cls
            truth_mm[k] = truth["offset_mm"].astype(np.float32)
            t_evs[k] = float(truth["t_ev"])
            tau_sses[k] = float(truth["tau_sse"])
            post_mm[k] = truth["postseismic_mm"].astype(np.float32)
            k += 1

    # Deterministic shuffle
    perm = rng.permutation(n_total)
    return {
        "t_grid": T_GRID.astype(np.float32),
        "y": ys[perm],
        "sig": sigs[perm],
        "mask": masks[perm],
        "label": labels[perm],
        "truth_mm": truth_mm[perm],
        "t_ev": t_evs[perm],
        "tau_sse": tau_sses[perm],
        "post_mm": post_mm[perm],
        "cfg_json": np.array(json.dumps(cfg)),
    }


def build_p1_banks():
    np_data = np.load(_P.work("noise_pool.npz"))
    tr_y, tr_s, tr_m = np_data["train_y"], np_data["train_sig"], np_data["train_mask"]
    va_y, va_s, va_m = np_data["val_y"], np_data["val_sig"], np_data["val_mask"]

    # 1. Pure synthetic bank (for r1 & r2 pure-physics rungs)
    b_tr_syn = generate_bank("train1_synth", n_per_class=600, seed=1001, cfg=PHYSICS_CONFIGS["p1_synth"])
    np.savez_compressed(_P.work("banks", "train1_synth.npz", mkdir=True), **b_tr_syn)

    # 2. p1 real-noise bank (train1 from train_noise, frozen val1 from disjoint val_noise)
    b_tr1 = generate_bank("train1", n_per_class=800, seed=1101, cfg=PHYSICS_CONFIGS["p1"],
                          noise_y=tr_y, noise_sig=tr_s, noise_mask=tr_m)
    b_va1 = generate_bank("val1", n_per_class=250, seed=2101, cfg=PHYSICS_CONFIGS["p1"],
                          noise_y=va_y, noise_sig=va_s, noise_mask=va_m)
    np.savez_compressed(_P.work("banks", "train1.npz", mkdir=True), **b_tr1)
    np.savez_compressed(_P.work("banks", "val1.npz", mkdir=True), **b_va1)

    for tag, b in [("train1_synth", b_tr_syn), ("train1", b_tr1), ("val1", b_va1)]:
        eq_h = np.hypot(b["truth_mm"][b["label"] == 1, 0], b["truth_mm"][b["label"] == 1, 1])
        ss_h = np.hypot(b["truth_mm"][b["label"] == 2, 0], b["truth_mm"][b["label"] == 2, 1])
        print(f"Built {tag}: N={len(b['label'])}  "
              f"eq_horiz median={np.median(eq_h):.1f}mm (p10={np.percentile(eq_h,10):.1f}, p90={np.percentile(eq_h,90):.1f})  "
              f"sse_horiz median={np.median(ss_h):.1f}mm (p10={np.percentile(ss_h,10):.1f}, p90={np.percentile(ss_h,90):.1f})")


def build_p2_banks():
    np_data = np.load(_P.work("noise_pool.npz"))
    tr_y, tr_s, tr_m = np_data["train_y"], np_data["train_sig"], np_data["train_mask"]
    va_y, va_s, va_m = np_data["val_y"], np_data["val_sig"], np_data["val_mask"]

    b_tr2 = generate_bank("train2", n_per_class=900, seed=1201, cfg=PHYSICS_CONFIGS["p2"],
                          noise_y=tr_y, noise_sig=tr_s, noise_mask=tr_m)
    b_va2 = generate_bank("val2", n_per_class=250, seed=2201, cfg=PHYSICS_CONFIGS["p2"],
                          noise_y=va_y, noise_sig=va_s, noise_mask=va_m)
    np.savez_compressed(_P.work("banks", "train2.npz", mkdir=True), **b_tr2)
    np.savez_compressed(_P.work("banks", "val2.npz", mkdir=True), **b_va2)

    for tag, b in [("train2", b_tr2), ("val2", b_va2)]:
        eq_h = np.hypot(b["truth_mm"][b["label"] == 1, 0], b["truth_mm"][b["label"] == 1, 1])
        ss_h = np.hypot(b["truth_mm"][b["label"] == 2, 0], b["truth_mm"][b["label"] == 2, 1])
        print(f"Built {tag}: N={len(b['label'])}  "
              f"eq_horiz median={np.median(eq_h):.1f}mm (p10={np.percentile(eq_h,10):.1f}, p90={np.percentile(eq_h,90):.1f})  "
              f"sse_horiz median={np.median(ss_h):.1f}mm (p10={np.percentile(ss_h,10):.1f}, p90={np.percentile(ss_h,90):.1f})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "p2":
        build_p2_banks()
    else:
        build_p1_banks()
