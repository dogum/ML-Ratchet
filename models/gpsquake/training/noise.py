"""Build real NGL background noise pool (train_noise / sim_val_noise, station-disjoint)
and extract the frozen real dev and exam [-365, +60] day windows into work/.

Strict hygiene:
  - Noise pool windows come ONLY from step-free global stations outside all exam/dev regions.
  - Real dev & exam windows are extracted strictly over [-365, +60] days (426 daily slots)
    with zero post-hoc signal filtering or data snooping.
  - Pre-event baseline subtraction uses only t in [-365, -15] days (translation invariant).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths as _P
from fetch_data import parse_tenv3

T_LO = -365
T_HI = 60
T_LEN = T_HI - T_LO + 1  # 426 daily slots: t = -365, -364, ..., +60
T_GRID = np.arange(T_LO, T_HI + 1, dtype=np.float64)


def extract_grid_window(series: dict[str, np.ndarray], mjd0: int):
    """Map an NGL series onto the fixed 426-day grid [-365, +60] centered at mjd0.

    Returns (y_mm [426, 3], sig_mm [426, 3], mask [426]) or None if completeness fails.
    y_mm is centered to zero pre-event median (t in [-365, -15]) per component.
    Missing slots hold 0.0 with mask=False.
    """
    mjd = series["mjd"]
    sel = (mjd >= mjd0 + T_LO) & (mjd <= mjd0 + T_HI)
    if not np.any(sel):
        return None
    idx = (mjd[sel] - (mjd0 + T_LO)).astype(np.int32)
    y = np.zeros((T_LEN, 3), dtype=np.float64)
    sig = np.ones((T_LEN, 3), dtype=np.float64)
    mask = np.zeros(T_LEN, dtype=bool)

    y[idx, :] = series["enu"][:, sel].T
    sig[idx, :] = np.clip(series["sig"][:, sel].T, 0.25, 50.0)
    mask[idx] = True

    pre_mask = mask & (T_GRID <= -15.0)
    post_mask = mask & (T_GRID >= 5.0)
    if int(np.sum(pre_mask)) < 200 or int(np.sum(post_mask)) < 25:
        return None

    # Center each component by its pre-event median (translation-invariant)
    med = np.median(y[pre_mask, :], axis=0)
    y[mask, :] -= med
    return y.astype(np.float32), sig.astype(np.float32), mask


def _is_unlogged_step(y: np.ndarray, mask: np.ndarray) -> bool:
    """Detect gross unlogged antenna swaps (>20 mm H or >45 mm V sudden jump) or sustained
    multi-week coordinate failures (>5 days >80 mm) in step-free noise-pool stations."""
    # Screen sustained (>5 day) gross archive failures (>80 mm), while keeping real 1-5d spikes
    n_gt80 = int(np.sum(np.any(np.abs(y) > 80.0, axis=1) & mask))
    if n_gt80 > 5:
        return True
    # Check local jump across [-60, -10] vs [+10, +60] AND maximum 15-day step anywhere in window
    t = T_GRID
    pre_loc = mask & (t >= -60) & (t <= -10)
    post_loc = mask & (t >= 10) & (t <= 60)
    if np.sum(pre_loc) >= 10 and np.sum(post_loc) >= 10:
        d = np.median(y[post_loc], axis=0) - np.median(y[pre_loc], axis=0)
        if np.hypot(d[0], d[1]) > 20.0 or abs(d[2]) > 45.0:
            return True
    # Also screen catastrophic multi-month jumps (>30 mm H) anywhere in [-300, +30]
    for c in range(-300, 31, 30):
        a = mask & (t >= c - 30) & (t < c)
        b = mask & (t > c) & (t <= c + 30)
        if np.sum(a) >= 10 and np.sum(b) >= 10:
            d = np.median(y[b], axis=0) - np.median(y[a], axis=0)
            if np.hypot(d[0], d[1]) > 25.0 or abs(d[2]) > 55.0:
                return True
    return False


def build_noise_windows(stations: list[str], stride_days: int = 365, max_per_sta: int = 8):
    """Harvest real quiet 426-day windows from step-free stations."""
    ys, sigs, masks, stas, mjds = [], [], [], [], []
    n_rejected = 0
    for sta in stations:
        p = _P.work("raw", "tenv3", f"{sta}.tenv3")
        if not os.path.exists(p):
            continue
        ser = parse_tenv3(p)
        m_min = int(ser["mjd"][0]) - T_LO + 30
        m_max = int(ser["mjd"][-1]) - T_HI - 30
        if m_max <= m_min:
            continue
        cands = list(range(m_min, m_max + 1, stride_days))
        if len(cands) > max_per_sta:
            # Spread evenly across station history
            idx = np.linspace(0, len(cands) - 1, max_per_sta).round().astype(int)
            cands = [cands[i] for i in idx]
        for m0 in cands:
            w = extract_grid_window(ser, m0)
            if w is None:
                continue
            y, sig, mask = w
            if _is_unlogged_step(y, mask):
                n_rejected += 1
                continue
            ys.append(y)
            sigs.append(sig)
            masks.append(mask)
            stas.append(sta)
            mjds.append(m0)
    return (
        np.asarray(ys, dtype=np.float32),
        np.asarray(sigs, dtype=np.float32),
        np.asarray(masks, dtype=bool),
        np.asarray(stas),
        np.asarray(mjds, dtype=np.int32),
        n_rejected,
    )


def pack_real_split(split_dict: dict):
    """Extract fixed-grid windows for all records in a real split (dev or exam)."""
    # Class IDs: 0 = seasonal, 1 = earthquake, 2 = slow_slip
    class_map = [("seasonal", 0), ("earthquake", 1), ("slow_slip", 2)]
    ys, sigs, masks, labels = [], [], [], []
    truth_mm, truth_sig_mm, has_truth = [], [], []
    meta = []

    cache: dict[str, dict] = {}
    for cname, cid in class_map:
        for rec in split_dict[cname]:
            sta = rec["station"]
            if sta not in cache:
                cache[sta] = parse_tenv3(_P.work("raw", "tenv3", f"{sta}.tenv3"))
            w = extract_grid_window(cache[sta], rec["mjd0"])
            assert w is not None, f"Failed completeness on frozen split item {sta} {rec['mjd0']}"
            y, sig, mask = w
            ys.append(y)
            sigs.append(sig)
            masks.append(mask)
            labels.append(cid)
            if "truth_mm" in rec and rec["truth_mm"] is not None:
                t_vec = [float("nan") if v is None else float(v) for v in rec["truth_mm"]]
                s_vec = (
                    [float("nan") if v is None else float(v) for v in rec["truth_sig_mm"]]
                    if "truth_sig_mm" in rec
                    else [0.0, 0.0, 0.0]
                )
                truth_mm.append(t_vec)
                truth_sig_mm.append(s_vec)
                has_truth.append(True)
            else:
                truth_mm.append([np.nan, np.nan, np.nan])
                truth_sig_mm.append([np.nan, np.nan, np.nan])
                has_truth.append(False)
            meta.append({
                "class_name": cname,
                "label": cid,
                "station": sta,
                "event": rec.get("event", rec.get("episode_id", cname)),
                "event_date": rec["event_date"],
                "mjd0": int(rec["mjd0"]),
                "lat": float(rec["lat"]),
                "lon": float(rec["lon"]),
                "source": rec.get("source", ""),
                "dist_to_tremor_km": rec.get("dist_to_tremor_km"),
                "span_p90_p10_days": rec.get("span_p90_p10_days"),
            })

    return {
        "y": np.asarray(ys, dtype=np.float32),
        "sig": np.asarray(sigs, dtype=np.float32),
        "mask": np.asarray(masks, dtype=bool),
        "label": np.asarray(labels, dtype=np.int32),
        "truth_mm": np.asarray(truth_mm, dtype=np.float32),
        "truth_sig_mm": np.asarray(truth_sig_mm, dtype=np.float32),
        "has_truth": np.asarray(has_truth, dtype=bool),
        "meta_json": np.array(json.dumps(meta)),
    }


def main():
    with open(os.path.join(_P.SRC, "splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)

    tr_y, tr_s, tr_m, tr_sta, tr_mjd, tr_rej = build_noise_windows(splits["noise_pool"]["train_stations"])
    va_y, va_s, va_m, va_sta, va_mjd, va_rej = build_noise_windows(splits["noise_pool"]["val_stations"])

    noise_path = _P.work("noise_pool.npz", mkdir=True)
    np.savez_compressed(
        noise_path,
        t_grid=T_GRID.astype(np.float32),
        train_y=tr_y, train_sig=tr_s, train_mask=tr_m, train_sta=tr_sta, train_mjd=tr_mjd,
        val_y=va_y, val_sig=va_s, val_mask=va_m, val_sta=va_sta, val_mjd=va_mjd,
    )
    print(f"Saved {noise_path}")
    print(f"  train_noise: {len(tr_y)} windows from {len(set(tr_sta.tolist()))} stations (screened {tr_rej} unlogged steps)")
    print(f"  val_noise  : {len(va_y)} windows from {len(set(va_sta.tolist()))} stations (screened {va_rej} unlogged steps)")

    # Print train_noise empirical diagnostics (white noise, seasonal amp, gap fraction)
    gap_frac = 1.0 - tr_m.mean(axis=1)
    # Day-to-day diff / sqrt(2) gives robust white-noise floor
    valid_pair = tr_m[:, 1:] & tr_m[:, :-1]
    diffs = (tr_y[:, 1:, :] - tr_y[:, :-1, :]) / np.sqrt(2.0)
    w_sig = [float(np.median(np.abs(diffs[:, :, c][valid_pair])) * 1.4826) for c in range(3)]
    med_formal = [float(np.median(tr_s[:, :, c][tr_m])) for c in range(3)]
    print(f"  train_noise gap frac: median={np.median(gap_frac):.3f}, p90={np.percentile(gap_frac, 90):.3f}, max={gap_frac.max():.3f}")
    print(f"  train_noise day-to-day MAD sigma (E,N,U mm): {[round(x, 2) for x in w_sig]}")
    print(f"  train_noise formal NGL sigma    (E,N,U mm): {[round(x, 2) for x in med_formal]}")

    # Build real dev and exam packs (print counts only — never inspect exam signals)
    dev_pack = pack_real_split(splits["dev"])
    exam_pack = pack_real_split(splits["exam"])
    real_path = _P.work("real_splits.npz", mkdir=True)
    np.savez_compressed(
        real_path,
        t_grid=T_GRID.astype(np.float32),
        **{f"dev_{k}": v for k, v in dev_pack.items()},
        **{f"exam_{k}": v for k, v in exam_pack.items()},
    )
    print(f"Saved {real_path}")
    print(f"  DEV  N={len(dev_pack['label'])} (seas={(dev_pack['label']==0).sum()}, eq={(dev_pack['label']==1).sum()}, sse={(dev_pack['label']==2).sum()})")
    print(f"  EXAM N={len(exam_pack['label'])} (seas={(exam_pack['label']==0).sum()}, eq={(exam_pack['label']==1).sum()}, sse={(exam_pack['label']==2).sum()})")


if __name__ == "__main__":
    main()
