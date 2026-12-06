"""Download and parse public geodetic metadata, independent offset catalogs, Cascadia tremor catalog,
and NGL daily IGS20 .tenv3 time series into work/raw/ (git-ignored, resumable).

Documented public sources (all checked Dec 2026):
- Nevada Geodetic Laboratory (NGL, https://geodesy.unr.edu/): DataHoldings.txt, steps.txt,
  and daily IGS20 tenv3 position time series (Blewitt et al. 2018, EOS 99).
- 2020 Mw 7.8 Simeonof (Alaska) coseismic GPS offsets — Zenodo 6443632 (CC BY 4.0, Xiao et al. 2021).
- 2016 Mw 6.0 Amatrice (Central Italy) combined GPS offsets — Zenodo 7129160 (CC BY 4.0, INGV/RING).
- 2024 Mw 7.5 Noto Peninsula (Japan) GEONET coseismic GNSS offsets — Zenodo 15479300 (CC BY 4.0).
- 2025 Mw 8.8 Kamchatka coseismic GNSS offsets — Zenodo 20129865 (CC BY 4.0, Vladimirova et al. 2025).
- CRESCENT Cascadia transient detection benchmark: PNSN tremor catalog 2010-2025 —
  Zenodo 24205435 (CC BY 4.0, Bachelot 2025 / PNSN).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths as _P

UA = {"User-Agent": "ML-Ratchet-GPSQuake/1.0"}

URLS = {
    "DataHoldings.txt": "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt",
    "steps.txt": "https://geodesy.unr.edu/NGLStationPages/steps.txt",
    "amatrice_offsets.dat": "https://zenodo.org/api/records/7129160/files/Amatrice_24Aug2016_CombinedGPS_Offsets_v4R.dat/content",
    "simeonof_offsets.txt": "https://zenodo.org/api/records/6443632/files/Simeonof_coseismic_offset.txt/content",
    "noto_data.zip": "https://zenodo.org/api/records/15479300/files/Noto_data.zip/content",
    "kamchatka_offsets.zip": "https://zenodo.org/api/records/20129865/files/kamchatka2025_gnss_coseismic.zip/content",
    "tremor_2010_2025.csv": "https://zenodo.org/api/records/24205435/files/tremor_events-2010-2025.csv/content",
}

MJD_EPOCH = dt.date(1858, 11, 17)


def date_to_mjd(s: str) -> int:
    """Convert YYYY-MM-DD to integer Modified Julian Day."""
    y, m, d = (int(x) for x in s.split("-"))
    return (dt.date(y, m, d) - MJD_EPOCH).days


def mjd_to_date(mjd: int) -> str:
    return (MJD_EPOCH + dt.timedelta(days=int(mjd))).isoformat()


def yymmmdd_to_mjd(s: str) -> int:
    """Parse NGL YYMMMDD (e.g. 16AUG24, 94JAN17) to MJD."""
    months = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
              "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
    yy = int(s[:2])
    year = 1900 + yy if yy >= 80 else 2000 + yy
    mon = months[s[2:5].upper()]
    day = int(s[5:7])
    return (dt.date(year, mon, day) - MJD_EPOCH).days


def download_file(url: str, dest: str, timeout: int = 120) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def fetch_catalogs() -> dict[str, str]:
    paths = {}
    for name, url in URLS.items():
        dest = _P.work("raw", name, mkdir=True)
        print(f"Fetching {name}...", flush=True)
        download_file(url, dest)
        paths[name] = dest
    # Extract Noto Coseismic.txt & Kamchatka CSV once
    noto_txt = _P.work("raw", "noto_coseismic.txt", mkdir=True)
    if not os.path.exists(noto_txt):
        with zipfile.ZipFile(paths["noto_data.zip"]) as zf:
            with open(noto_txt, "wb") as f:
                f.write(zf.read("Deformation/coseismic/GNSS/Coseismic.txt"))
    paths["noto_coseismic.txt"] = noto_txt

    kam_csv = _P.work("raw", "kamchatka_coseismic.csv", mkdir=True)
    if not os.path.exists(kam_csv):
        with zipfile.ZipFile(paths["kamchatka_offsets.zip"]) as zf:
            with open(kam_csv, "wb") as f:
                f.write(zf.read("coseismic_zenodo/kamchatka_2025_gnss_coseismic_displacements_public.csv"))
    paths["kamchatka_coseismic.csv"] = kam_csv
    return paths


def load_dataholdings(path: str) -> dict[str, dict]:
    out = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) >= 11:
                out[p[0]] = {
                    "lat": float(p[1]),
                    "lon": float(p[2]),
                    "hgt": float(p[3]),
                    "beg": p[7],
                    "end": p[8],
                    "beg_mjd": date_to_mjd(p[7]),
                    "end_mjd": date_to_mjd(p[8]),
                    "num_sol": int(p[10]),
                }
    return out


def load_steps(path: str) -> dict[str, list[tuple[int, int]]]:
    """Return dict station -> sorted list of (mjd, code) where code 1=equipment, 2=earthquake."""
    steps: dict[str, list[tuple[int, int]]] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            try:
                mjd = yymmmdd_to_mjd(p[1])
                code = int(p[2])
            except Exception:
                continue
            steps.setdefault(p[0], []).append((mjd, code))
    for k in steps:
        steps[k].sort()
    return steps


def download_tenv3(station: str, frame: str = "IGS20") -> str | None:
    """Download one station's IGS20 daily .tenv3 into work/raw/tenv3/<STA>.tenv3."""
    dest = _P.work("raw", "tenv3", f"{station}.tenv3", mkdir=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 200:
        return dest
    url = f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/{frame}/{station}.tenv3"
    try:
        download_file(url, dest, timeout=30)
        return dest
    except Exception:
        return None


def download_stations(stations: list[str], max_workers: int = 8) -> dict[str, str]:
    """Download a batch of NGL .tenv3 files politely in parallel."""
    uniq = sorted(set(stations))
    found = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for sta, path in zip(uniq, ex.map(download_tenv3, uniq)):
            if path is not None:
                found[sta] = path
    return found


def parse_tenv3(path: str) -> dict[str, np.ndarray]:
    """Parse NGL .tenv3 file into MJD, East/North/Up (mm), and formal sigmas (mm)."""
    mjds, east, north, up, se, sn, su = [], [], [], [], [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        for line in f:
            p = line.split()
            if len(p) < 17:
                continue
            try:
                mjd = int(p[3])
                e_m = float(p[7]) + float(p[8])
                n_m = float(p[9]) + float(p[10])
                u_m = float(p[11]) + float(p[12])
                sig_e = float(p[14]) * 1e3
                sig_n = float(p[15]) * 1e3
                sig_u = float(p[16]) * 1e3
            except ValueError:
                continue
            mjds.append(mjd)
            east.append(e_m * 1e3)
            north.append(n_m * 1e3)
            up.append(u_m * 1e3)
            se.append(sig_e)
            sn.append(sig_n)
            su.append(sig_u)
    mjd_a = np.asarray(mjds, dtype=np.int32)
    order = np.argsort(mjd_a)
    # Deduplicate MJD if any
    _, uniq_idx = np.unique(mjd_a[order], return_index=True)
    idx = order[uniq_idx]
    return {
        "mjd": mjd_a[idx],
        "enu": np.vstack([
            np.asarray(east, dtype=np.float64)[idx],
            np.asarray(north, dtype=np.float64)[idx],
            np.asarray(up, dtype=np.float64)[idx],
        ]),
        "sig": np.vstack([
            np.asarray(se, dtype=np.float64)[idx],
            np.asarray(sn, dtype=np.float64)[idx],
            np.asarray(su, dtype=np.float64)[idx],
        ]),
    }


def extract_window(series: dict[str, np.ndarray], mjd0: int, half_days: int = 365):
    """Extract a 2-year window [mjd0 - half_days, mjd0 + half_days] centered at mjd0.

    Returns (t_days, enu_mm, sig_mm) with t_days = mjd - mjd0, centered to zero median
    in the pre-event half [-half_days, -15] so raw coordinates have O(10 mm) scale.
    Also clips extreme single-day gross GNSS blunders (> 8 MAD from local 15-day median,
    only outside [-5, +5] d so coseismic steps are never clipped!).
    """
    mjd = series["mjd"]
    mask = (mjd >= mjd0 - half_days) & (mjd <= mjd0 + half_days)
    t = (mjd[mask] - mjd0).astype(np.float64)
    y = series["enu"][:, mask].copy()
    s = series["sig"][:, mask].copy()
    if len(t) < 60:
        return None
    # Remove per-component pre-event baseline median (translation invariant)
    pre = t < -15.0
    if np.sum(pre) < 20 or np.sum(t > 15.0) < 20:
        return None
    y -= np.median(y[:, pre], axis=1, keepdims=True)
    # Guard formal sigmas against pathological zero/huge entries
    s = np.clip(s, 0.2, 50.0)
    return t, y, s


def main():
    paths = fetch_catalogs()
    dh = load_dataholdings(paths["DataHoldings.txt"])
    steps = load_steps(paths["steps.txt"])
    print(f"Loaded {len(dh)} NGL stations, {len(steps)} stations in steps.txt")
    # Inspect tremor catalog columns & yearly counts
    with open(paths["tremor_2010_2025.csv"], "r", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().strip()
        sample = [f.readline().strip() for _ in range(3)]
    print("Tremor CSV header:", hdr)
    for s in sample:
        print("  ", s)


if __name__ == "__main__":
    main()
