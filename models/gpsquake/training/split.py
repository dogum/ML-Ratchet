"""Build frozen, zero-leakage station- and event-disjoint splits (splits.json, seed=20261205)
and download the required NGL IGS20 .tenv3 files into work/raw/tenv3/.

Splits are defined strictly from independent metadata and seismic catalogs — never from
inspecting GNSS displacements or model outputs:
  - Noise pool (for laying simulated signals into real quiet/seasonal GNSS backgrounds):
    disjoint global stations with zero entries in NGL steps.txt, split 85/15 by station
    into train_noise and sim_val_noise.
  - DEV split (small, used only for twin tests, simulator calibration, ratchet gate,
    and error-bar widening):
      * Earthquakes: 2020-07-22 Mw 7.8 Simeonof (Alaska) + 2016-08-24 Mw 6.0 Amatrice (Italy)
      * Slow slip:   2010-2016 Northern Cascadia ETS episodes (PNSN tremor >= 5,000),
                     on the dev subset of Cascadia stations
      * Seasonal:    25 disjoint global step-free stations
  - EXAM split (held out, scored ONCE at the end):
      * Earthquakes: 2024-01-01 Mw 7.5 Noto Peninsula (Japan, stratified draw of 100) +
                     2025-07-29 Mw 8.8 Kamchatka (Russia, all matched)
      * Slow slip:   2017-2024 Northern Cascadia ETS episodes (PNSN tremor >= 5,000),
                     on the held-out exam subset of Cascadia stations
      * Seasonal:    80 disjoint global step-free stations (including high-seasonal regions)
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths as _P
from fetch_data import (
    date_to_mjd,
    download_stations,
    extract_window,
    fetch_catalogs,
    load_dataholdings,
    load_steps,
    mjd_to_date,
    parse_tenv3,
)

SEED = 20261205
T_LO = -365
T_HI = 60
EQ_MIN_HORIZ_MM = 3.0


def _norm_lon(lon: float) -> float:
    return ((lon + 180.0) % 360.0) - 180.0


def _dist_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = (lat2 - lat1) * 111.195
    dlon = (((lon2 - lon1 + 180.0) % 360.0) - 180.0) * 111.195 * np.cos(np.radians(0.5 * (lat1 + lat2)))
    return float(np.hypot(dlat, dlon))


def _has_equip_step(steps_map: dict, sta: str, mjd0: int, lo: int = T_LO, hi: int = T_HI) -> bool:
    for m, code in steps_map.get(sta, []):
        if code == 1 and (mjd0 + lo <= m <= mjd0 + hi):
            return True
    return False


def _has_any_step(steps_map: dict, sta: str, mjd0: int, lo: int = T_LO, hi: int = T_HI) -> bool:
    for m, _ in steps_map.get(sta, []):
        if mjd0 + lo <= m <= mjd0 + hi:
            return True
    return False


def _in_excluded_region(lat: float, lon: float) -> bool:
    """Keep noise-pool and quiet-split stations outside the earthquake & Cascadia exam regions."""
    if 32.0 <= lat <= 42.0 and 130.0 <= lon <= 144.0:  # Japan Noto
        return True
    if 40.5 <= lat <= 44.5 and 10.5 <= lon <= 15.5:    # Central Italy Amatrice
        return True
    if 52.0 <= lat <= 61.0 and -169.0 <= lon <= -148.0:  # Alaska Simeonof
        return True
    if 49.0 <= lat <= 60.0 and 153.0 <= lon <= 170.0:  # Kamchatka
        return True
    if 45.0 <= lat <= 51.0 and -126.5 <= lon <= -120.5:  # Cascadia
        return True
    return False


def parse_earthquake_catalogs(dh: dict, steps: dict) -> dict[str, list[dict]]:
    """Parse all 4 independent CC-BY-4.0 coseismic offset tables and match to NGL stations."""
    dh_norm = {s: {**v, "lon": _norm_lon(v["lon"])} for s, v in dh.items()}
    eqs: dict[str, list[dict]] = {"simeonof_2020": [], "amatrice_2016": [], "noto_2024": [], "kamchatka_2025": []}

    # 1. 2020-07-22 Simeonof (Alaska, Mw 7.8) — Zenodo 6443632
    mjd_sim = date_to_mjd("2020-07-22")
    with open(_P.work("raw", "simeonof_offsets.txt"), "r", encoding="utf-8") as f:
        for line in f.read().splitlines()[1:]:
            p = line.split()
            if len(p) < 10:
                continue
            sta = p[7].split("_")[0]
            de, dn, du = float(p[2]), float(p[3]), float(p[8])
            se, sn, su = float(p[4]), float(p[5]), float(p[9])
            horiz = float(np.hypot(de, dn))
            if sta in dh_norm and horiz >= EQ_MIN_HORIZ_MM:
                v = dh_norm[sta]
                if v["beg_mjd"] <= mjd_sim - 300 and v["end_mjd"] >= mjd_sim + 45 and not _has_equip_step(steps, sta, mjd_sim):
                    eqs["simeonof_2020"].append({
                        "event": "simeonof_2020", "event_date": "2020-07-22", "mjd0": mjd_sim,
                        "mw": 7.8, "station": sta, "lat": v["lat"], "lon": v["lon"],
                        "truth_mm": [de, dn, du], "truth_sig_mm": [se, sn, su], "truth_horiz_mm": horiz,
                        "source": "Xiao et al. 2021 (Zenodo 6443632)",
                    })

    # 2. 2016-08-24 Amatrice (Central Italy, Mw 6.0) — Zenodo 7129160
    mjd_am = date_to_mjd("2016-08-24")
    with open(_P.work("raw", "amatrice_offsets.dat"), "r", encoding="utf-8", errors="replace") as f:
        for line in f.read().splitlines()[2:]:
            p = line.split()
            if len(p) < 10:
                continue
            sta = p[0]
            de, se, dn, sn, du, su = float(p[4]), float(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9])
            horiz = float(np.hypot(de, dn))
            if sta in dh_norm and horiz >= EQ_MIN_HORIZ_MM:
                v = dh_norm[sta]
                if v["beg_mjd"] <= mjd_am - 300 and v["end_mjd"] >= mjd_am + 45 and not _has_equip_step(steps, sta, mjd_am):
                    eqs["amatrice_2016"].append({
                        "event": "amatrice_2016", "event_date": "2016-08-24", "mjd0": mjd_am,
                        "mw": 6.0, "station": sta, "lat": v["lat"], "lon": v["lon"],
                        "truth_mm": [de, dn, du], "truth_sig_mm": [se, sn, su], "truth_horiz_mm": horiz,
                        "source": "INGV/RING Combined GPS v4R (Zenodo 7129160)",
                    })

    # 3. 2024-01-01 Noto Peninsula (Japan, Mw 7.5) — Zenodo 15479300
    mjd_noto = date_to_mjd("2024-01-01")
    ngl_jp = [(k, v["lat"], v["lon"], v) for k, v in dh_norm.items()
              if 31.0 < v["lat"] < 44.0 and 130.0 < v["lon"] < 145.0
              and v["beg_mjd"] <= mjd_noto - 300 and v["end_mjd"] >= mjd_noto + 45]
    seen_jp = set()
    with open(_P.work("raw", "noto_coseismic.txt"), "r", encoding="utf-8", errors="replace") as f:
        for line in f.read().splitlines()[1:]:
            p = line.split()
            if len(p) < 9:
                continue
            lon, lat = float(p[0]), float(p[1])
            de, dn, du = float(p[2]) * 10.0, float(p[3]) * 10.0, float(p[4]) * 10.0
            se, sn, su = float(p[5]) * 10.0, float(p[6]) * 10.0, float(p[7]) * 10.0
            horiz = float(np.hypot(de, dn))
            if horiz < EQ_MIN_HORIZ_MM:
                continue
            best = min(ngl_jp, key=lambda x: (x[1] - lat) ** 2 + (x[2] - lon) ** 2)
            if (best[1] - lat) ** 2 + (best[2] - lon) ** 2 < 0.005 ** 2:
                sta = best[0]
                if sta in seen_jp or _has_equip_step(steps, sta, mjd_noto):
                    continue
                seen_jp.add(sta)
                eqs["noto_2024"].append({
                    "event": "noto_2024", "event_date": "2024-01-01", "mjd0": mjd_noto,
                    "mw": 7.5, "station": sta, "lat": best[1], "lon": best[2],
                    "truth_mm": [de, dn, du], "truth_sig_mm": [se, sn, su], "truth_horiz_mm": horiz,
                    "source": "GEONET F5 Noto Coseismic (Zenodo 15479300)",
                })

    # 4. 2025-07-29 Kamchatka (Russia, Mw 8.8) — Zenodo 20129865
    # Match by geographic coordinates (< 0.015 deg, ~1.5 km) rather than raw 4-char ID
    # because KAMNET regional codes collide with unrelated global IGS/NGL stations
    # (e.g. ELIZ in Canada, KLU1 in Poland, NIKL in Belgium, SKCH in Korea, SKR1 in Canada).
    mjd_kam = date_to_mjd("2025-07-29")
    ngl_kam = [(k, v["lat"], v["lon"], v) for k, v in dh_norm.items()
               if 42.0 < v["lat"] < 62.0 and 135.0 < v["lon"] < 170.0
               and v["beg_mjd"] <= mjd_kam - 300 and v["end_mjd"] >= mjd_kam + 45]
    seen_kam: dict[str, tuple[float, dict]] = {}
    with open(_P.work("raw", "kamchatka_coseismic.csv"), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            site = row["site"].strip()
            lat, lon = float(row["lat_deg_rounded"]), float(row["lon_deg_rounded"])
            de, dn = float(row["east_mm"]), float(row["north_mm"])
            du = float(row["up_mm"]) if row["up_mm"] != "NA" else None
            se, sn = float(row["sigma_east_mm"]), float(row["sigma_north_mm"])
            su = float(row["sigma_up_mm"]) if row["sigma_up_mm"] != "NA" else None
            horiz = float(np.hypot(de, dn))
            if horiz < EQ_MIN_HORIZ_MM or not ngl_kam:
                continue
            best = min(ngl_kam, key=lambda x: (x[1] - lat) ** 2 + (x[2] - lon) ** 2)
            d2 = (best[1] - lat) ** 2 + (best[2] - lon) ** 2
            if d2 < 0.015 ** 2:
                sta = best[0]
                if _has_equip_step(steps, sta, mjd_kam):
                    continue
                rec = {
                    "event": "kamchatka_2025", "event_date": "2025-07-29", "mjd0": mjd_kam,
                    "mw": 8.8, "station": sta, "catalog_site": site,
                    "lat": best[1], "lon": best[2],
                    "truth_mm": [de, dn, du], "truth_sig_mm": [se, sn, su], "truth_horiz_mm": horiz,
                    "source": "Vladimirova et al. 2025 (Zenodo 20129865)",
                }
                # Prefer exact code match when co-located receivers map to one NGL ID, else closest
                score = (-1.0 if site == sta else 0.0) + d2
                if sta not in seen_kam or score < seen_kam[sta][0]:
                    seen_kam[sta] = (score, rec)
    eqs["kamchatka_2025"] = [v[1] for _, v in sorted(seen_kam.items())]

    return eqs


def detect_cascadia_ets_episodes() -> list[dict]:
    """Identify major Northern Cascadia ETS episodes strictly from PNSN seismic tremor (no GNSS)."""
    mjds, lats, lons = [], [], []
    with open(_P.work("raw", "tremor_2010_2025.csv"), "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) < 4 or not row[0].strip():
                continue
            lat, lon = float(row[0]), float(row[1])
            if 46.5 <= lat <= 49.8 and -125.5 <= lon <= -121.5:
                mjds.append(date_to_mjd(row[3].strip()[:10]))
                lats.append(lat)
                lons.append(lon)
    mjds_a = np.asarray(mjds, dtype=np.int32)
    lats_a = np.asarray(lats, dtype=np.float64)
    lons_a = np.asarray(lons, dtype=np.float64)

    m0, m1 = int(mjds_a.min()), int(mjds_a.max())
    counts = np.bincount(mjds_a - m0, minlength=m1 - m0 + 1)
    smooth = np.convolve(counts, np.ones(15) / 15.0, mode="same")

    episodes = []
    used = np.zeros_like(smooth, dtype=bool)
    while True:
        cand = np.where(~used, smooth, -1.0)
        idx = int(np.argmax(cand))
        if cand[idx] < 60.0:
            break
        peak_mjd = m0 + idx
        sel = np.abs(mjds_a - peak_mjd) <= 25
        n_ev = int(np.sum(sel))
        if n_ev >= 5000:
            q10, q50, q90 = np.percentile(mjds_a[sel], [10, 50, 90])
            c_mjd = int(round(q50))
            episodes.append({
                "episode_id": f"ets_{mjd_to_date(c_mjd)}",
                "mjd0": c_mjd,
                "date": mjd_to_date(c_mjd),
                "year": int(mjd_to_date(c_mjd)[:4]),
                "tremor_count": n_ev,
                "span_p90_p10_days": round(float(q90 - q10), 1),
                "lat": round(float(np.median(lats_a[sel])), 3),
                "lon": round(float(np.median(lons_a[sel])), 3),
            })
        used[max(0, idx - 150):min(len(used), idx + 150)] = True

    episodes.sort(key=lambda e: e["mjd0"])
    # Exclude 2025-10-05 since post-window +60d is close to archive end; keep 2010..2024 cleanly
    return [e for e in episodes if 2010 <= e["year"] <= 2024]


def _stratified_sample_noto(items: list[dict], n_total: int, rng: np.random.Generator) -> list[dict]:
    """Fixed-seed stratified sample across displacement-magnitude strata (never cherry-picked)."""
    strata = [
        [x for x in items if 3.0 <= x["truth_horiz_mm"] < 8.0],
        [x for x in items if 8.0 <= x["truth_horiz_mm"] < 25.0],
        [x for x in items if 25.0 <= x["truth_horiz_mm"] < 100.0],
        [x for x in items if x["truth_horiz_mm"] >= 100.0],
    ]
    # Take all from small top stratum if fewer than target, divide remainder across lower strata
    targets = [30, 30, 25, 15]
    chosen = []
    for bucket, k in zip(strata, targets):
        bucket_sorted = sorted(bucket, key=lambda x: x["station"])
        idx = rng.choice(len(bucket_sorted), size=min(k, len(bucket_sorted)), replace=False)
        chosen.extend(bucket_sorted[i] for i in sorted(idx))
    # Fill up to n_total from remaining if any bucket was short
    if len(chosen) < n_total:
        used = {x["station"] for x in chosen}
        rem = sorted([x for x in items if x["station"] not in used], key=lambda x: x["station"])
        need = min(n_total - len(chosen), len(rem))
        idx = rng.choice(len(rem), size=need, replace=False)
        chosen.extend(rem[i] for i in sorted(idx))
    return sorted(chosen, key=lambda x: x["station"])


def _verify_window_completeness(path: str, mjd0: int) -> bool:
    """Check only data availability (no signal inspection): >=200 pre days, >=25 post days."""
    ser = parse_tenv3(path)
    win = extract_window(ser, mjd0, half_days=365)
    if win is None:
        return False
    t, _, _ = win
    n_pre = int(np.sum((t >= T_LO) & (t <= -15)))
    n_post = int(np.sum((t >= 5) & (t <= T_HI)))
    return n_pre >= 200 and n_post >= 25


def main():
    rng = np.random.default_rng(SEED)
    fetch_catalogs()
    dh = load_dataholdings(_P.work("raw", "DataHoldings.txt"))
    steps = load_steps(_P.work("raw", "steps.txt"))
    dh_norm = {s: {**v, "lon": _norm_lon(v["lon"])} for s, v in dh.items()}

    eqs = parse_earthquake_catalogs(dh, steps)
    for k, v in eqs.items():
        print(f"Earthquake catalog {k}: {len(v)} candidate NGL stations (>= {EQ_MIN_HORIZ_MM} mm)")

    episodes = detect_cascadia_ets_episodes()
    print(f"Major Cascadia ETS episodes (2010-2024, >=5000 tremors): {len(episodes)}")
    for e in episodes:
        print(f"  {e['episode_id']} tremors={e['tremor_count']} span={e['span_p90_p10_days']}d center=({e['lat']},{e['lon']})")

    # Split Northern Cascadia stations disjointly: 35% dev, 65% exam
    cas_stas = sorted([
        s for s, v in dh_norm.items()
        if 46.8 <= v["lat"] <= 49.8 and -125.5 <= v["lon"] <= -121.8
        and v["num_sol"] >= 2200
    ])
    perm_cas = rng.permutation(len(cas_stas))
    n_cas_dev = int(0.35 * len(cas_stas))
    cas_dev_stas = sorted(cas_stas[i] for i in perm_cas[:n_cas_dev])
    cas_exam_stas = sorted(cas_stas[i] for i in perm_cas[n_cas_dev:])

    # Pair dev episodes (2010-2016) with dev Cascadia stations within 85 km of tremor centroid
    def build_ets_candidates(ep_list, sta_list, max_dist_km=85.0):
        cands = []
        for ep in ep_list:
            m0 = ep["mjd0"]
            for sta in sta_list:
                v = dh_norm[sta]
                d = _dist_km(ep["lat"], ep["lon"], v["lat"], v["lon"])
                if d <= max_dist_km and v["beg_mjd"] <= m0 - 300 and v["end_mjd"] >= m0 + 45:
                    if not _has_any_step(steps, sta, m0):
                        cands.append({
                            "episode_id": ep["episode_id"], "event_date": ep["date"], "mjd0": m0,
                            "station": sta, "lat": v["lat"], "lon": v["lon"],
                            "dist_to_tremor_km": round(d, 1),
                            "tremor_count": ep["tremor_count"],
                            "span_p90_p10_days": ep["span_p90_p10_days"],
                            "source": "PNSN Tremor via CRESCENT (Zenodo 24205435)",
                        })
        return cands

    dev_ets_all = build_ets_candidates([e for e in episodes if e["year"] <= 2016], cas_dev_stas)
    exam_ets_all = build_ets_candidates([e for e in episodes if e["year"] >= 2017], cas_exam_stas)
    print(f"Cascadia ETS candidates: dev={len(dev_ets_all)} (2010-2016), exam={len(exam_ets_all)} (2017-2024)")

    # Subsample ETS cleanly by fixed seed so each episode is balanced
    def sample_ets(cands, n_target):
        if len(cands) <= n_target:
            return cands
        idx = sorted(rng.choice(len(cands), size=n_target, replace=False))
        return [cands[i] for i in idx]

    dev_ets_cand = sample_ets(dev_ets_all, 35)
    exam_ets_cand = sample_ets(exam_ets_all, 90)

    # Select globally distributed step-free stations (zero entries in steps.txt, outside excluded regions)
    clean_global = sorted([
        s for s, v in dh_norm.items()
        if s not in steps and v["num_sol"] >= 3200
        and v["beg_mjd"] <= date_to_mjd("2015-01-01")
        and v["end_mjd"] >= date_to_mjd("2023-06-01")
        and not _in_excluded_region(v["lat"], v["lon"])
    ])
    print(f"Clean global step-free long-running NGL stations: {len(clean_global)}")
    perm_g = rng.permutation(len(clean_global))
    noise_pool_cand = [clean_global[i] for i in perm_g[:200]]
    dev_seas_cand = [clean_global[i] for i in perm_g[200:240]]
    exam_seas_cand = [clean_global[i] for i in perm_g[240:340]]

    # Sample Noto exam candidates (130 so after completeness check we keep exact 100)
    noto_cand = _stratified_sample_noto(eqs["noto_2024"], 130, rng)

    # Download all required NGL .tenv3 files in parallel
    all_stas = (
        [x["station"] for x in eqs["simeonof_2020"]]
        + [x["station"] for x in eqs["amatrice_2016"]]
        + [x["station"] for x in noto_cand]
        + [x["station"] for x in eqs["kamchatka_2025"]]
        + [x["station"] for x in dev_ets_cand]
        + [x["station"] for x in exam_ets_cand]
        + noise_pool_cand + dev_seas_cand + exam_seas_cand
    )
    print(f"Downloading {len(set(all_stas))} unique NGL IGS20 .tenv3 files...", flush=True)
    paths = download_stations(all_stas, max_workers=10)
    print(f"Downloaded/verified {len(paths)} / {len(set(all_stas))} .tenv3 files.")

    # Filter strictly by completeness (never looking at signal values)
    dev_eq = [x for x in eqs["simeonof_2020"] + eqs["amatrice_2016"]
              if x["station"] in paths and _verify_window_completeness(paths[x["station"]], x["mjd0"])]
    exam_noto = [x for x in noto_cand if x["station"] in paths and _verify_window_completeness(paths[x["station"]], x["mjd0"])]
    exam_noto = _stratified_sample_noto(exam_noto, min(100, len(exam_noto)), rng)
    exam_kam = [x for x in eqs["kamchatka_2025"] if x["station"] in paths and _verify_window_completeness(paths[x["station"]], x["mjd0"])]
    exam_eq = exam_noto + exam_kam

    dev_ets = [x for x in dev_ets_cand if x["station"] in paths and _verify_window_completeness(paths[x["station"]], x["mjd0"])][:25]
    exam_ets = [x for x in exam_ets_cand if x["station"] in paths and _verify_window_completeness(paths[x["station"]], x["mjd0"])][:70]

    def build_seasonal_records(sta_list, n_target):
        recs = []
        for sta in sta_list:
            if sta not in paths:
                continue
            v = dh_norm[sta]
            lo = max(v["beg_mjd"] + 400, date_to_mjd("2012-06-01"))
            hi = min(v["end_mjd"] - 100, date_to_mjd("2024-06-01"))
            if hi <= lo + 30:
                continue
            m0 = int(rng.integers(lo, hi))
            if _verify_window_completeness(paths[sta], m0):
                recs.append({
                    "event": "seasonal_quiet", "event_date": mjd_to_date(m0), "mjd0": m0,
                    "station": sta, "lat": v["lat"], "lon": v["lon"],
                    "truth_mm": [0.0, 0.0, 0.0], "truth_horiz_mm": 0.0,
                    "source": "NGL step-free quiet station",
                })
            if len(recs) >= n_target:
                break
        return recs

    dev_seas = build_seasonal_records(dev_seas_cand, 25)
    exam_seas = build_seasonal_records(exam_seas_cand, 80)

    # Split noise pool stations 85/15 by station
    noise_ok = [s for s in noise_pool_cand if s in paths]
    n_tr_noise = int(0.85 * len(noise_ok))
    train_noise_stas = sorted(noise_ok[:n_tr_noise])
    val_noise_stas = sorted(noise_ok[n_tr_noise:])

    # Verify strict station disjointness across ALL groups
    sets = {
        "train_noise": set(train_noise_stas),
        "val_noise": set(val_noise_stas),
        "dev_eq": {x["station"] for x in dev_eq},
        "dev_ets": {x["station"] for x in dev_ets},
        "dev_seas": {x["station"] for x in dev_seas},
        "exam_eq": {x["station"] for x in exam_eq},
        "exam_ets": {x["station"] for x in exam_ets},
        "exam_seas": {x["station"] for x in exam_seas},
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sets[names[i]] & sets[names[j]]
            assert not inter, f"Station overlap between {names[i]} and {names[j]}: {inter}"

    splits = {
        "seed": SEED,
        "window_days": [T_LO, T_HI],
        "eq_min_horiz_mm": EQ_MIN_HORIZ_MM,
        "noise_pool": {
            "train_stations": train_noise_stas,
            "val_stations": val_noise_stas,
        },
        "dev": {
            "earthquake": dev_eq,
            "slow_slip": dev_ets,
            "seasonal": dev_seas,
        },
        "exam": {
            "earthquake": exam_eq,
            "slow_slip": exam_ets,
            "seasonal": exam_seas,
        },
    }
    out_path = os.path.join(_P.SRC, "splits.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print("\n=== FROZEN SPLITS SUMMARY (ZERO STATION/EVENT OVERLAP VERIFIED) ===")
    print(f"Noise pool: train={len(train_noise_stas)} stations, sim_val={len(val_noise_stas)} stations")
    print(f"DEV : earthquake={len(dev_eq)} (Simeonof {sum(x['event']=='simeonof_2020' for x in dev_eq)}, Amatrice {sum(x['event']=='amatrice_2016' for x in dev_eq)}), slow_slip={len(dev_ets)}, seasonal={len(dev_seas)}  [total={len(dev_eq)+len(dev_ets)+len(dev_seas)}]")
    print(f"EXAM: earthquake={len(exam_eq)} (Noto {sum(x['event']=='noto_2024' for x in exam_eq)}, Kamchatka {sum(x['event']=='kamchatka_2025' for x in exam_eq)}), slow_slip={len(exam_ets)}, seasonal={len(exam_seas)}  [total={len(exam_eq)+len(exam_ets)+len(exam_seas)}]")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
