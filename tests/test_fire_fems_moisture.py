"""FEMS 10-h stick check (shared/fire/checks/check_fems_moisture.py, 11 Dec 2026): the split rule, the FEMS and
gridMET fetchers' parsing, the check's pieces, and the whole check on a synthetic data root. No downloads: the real
FEMS samples and gridMET live under $ML_RATCHET_FIRE (git-ignored); the one test that reads the shipped result JSON
needs no data either."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
FIRE = ROOT / "shared" / "fire"
SCRIPTS = FIRE / "data" / "scripts"
CHECKS = FIRE / "checks"
for p in (FIRE / "firesim", FIRE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FL = _load("fems_lib", SCRIPTS / "fems_lib.py")
CK = _load("check_fems_moisture", CHECKS / "check_fems_moisture.py")
SPLITS = json.loads((FIRE / "data" / "proc" / "splits.json").read_text())

SAMPLE_HEAD = ('"Sample Id","Date-Time (ex. 2024-01-26T00:00:00+00:00)","Site Name","SiteId","Fuel Type","Category",'
               '"Sub-Category","Method","Sample Avg Value","Sample Status"')
SITE_HEAD = ("Site ID,Site Name,Latitude,Longitude,Elevation,Remarks,Agency Landowner,Aspect,Created Date,Area Name,"
             "Group Name,State,Status,Slope")
D2010 = pd.date_range("2010-01-15", "2010-03-30", freq="5D")           # 15 dates, 4 inside the 30-day spin-up
D2025 = pd.date_range("2025-01-10", "2025-03-30", freq="4D")           # 20 dates, 6 inside the 30-day spin-up


# ---------------------------------------------------------------- the split rule
def test_exam_years_come_from_the_frozen_splits():
    assert FL.exam_years(SPLITS) == list(range(2012, 2025))
    assert FL.non_exam_years(1995, 2026, SPLITS) == list(range(1995, 2012)) + [2025, 2026]


def test_split_rule_widens_when_the_splits_do():
    s = json.loads(json.dumps(SPLITS))
    s["fires"]["exam"] = s["fires"]["exam"] + ["CA3966012280920270817"]      # an exam fire in 2027
    s["wsts"]["fire_x"] = {"year": 2030, "split": "exam"}
    s["firesize"]["universe"] = "FPA-FOD CONUS 2008-2020"
    ex = FL.exam_years(s)
    assert {2008, 2009, 2010, 2011, 2027, 2030} <= set(ex)
    assert set(range(2012, 2023)) <= set(ex)                                 # Globe-LFMC exam years always count


def test_split_filter_keeps_only_non_exam_years():
    d = pd.DataFrame({"date": pd.to_datetime(["2011-12-31", "2012-01-01", "2018-07-01", "2024-12-31",
                                              "2025-01-01", "1995-06-01"])})
    kept, n = FL.split_filter(d, splits=SPLITS)
    assert n == 3
    assert list(kept.date.dt.year) == [2011, 2025, 1995]


def test_gridmet_fetcher_refuses_exam_years_without_touching_the_network():
    pytest.importorskip("requests")
    pytest.importorskip("h5py")
    G = _load("fetch_gridmet_fems", SCRIPTS / "fetch_gridmet_fems.py")
    assert G.main(["2015"]) == 2
    assert G.main(["2011", "2024"]) == 2


def test_gridmet_cell_index_matches_the_grid():
    pytest.importorskip("requests")
    pytest.importorskip("h5py")
    G = _load("fetch_gridmet_fems", SCRIPTS / "fetch_gridmet_fems.py")
    lat = 49.4 - np.arange(585) / 24.0                       # gridMET's axes (THREDDS: lat[200] = 41.0667)
    lon = -124.7666666333333 + np.arange(1386) / 24.0
    i, j = G.cell_index(lat, lon, [41.0667, 41.0667 + 0.015, 49.9, 20.0], [-112.2667, -112.2667 - 0.019, -60, -130])
    assert list(i) == [200, 200, 0, 584] and list(j) == [300, 300, 1385, 0]


# ---------------------------------------------------------------- the FEMS fetcher's table
def _fake_raw(raw: Path):
    """Two sites; legacy (date-only, 05:00Z) and 2025-style (timed, decimals, methods) rows; one exam-year row."""
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "sites.csv").write_text(
        SITE_HEAD + "\n"
        '"11","Wasatch Bench","39.5","-111.5","5000","a\nmultiline remark","USFS","S","2010-01-01T05:00Z","Great Basin",'
        '"Manti","Utah","Active","10"\n'
        '"22","Boise Front","43.6","-116.0","3280","","BLM","","2010-01-01T05:00Z","Great Basin","Boise","Idaho",'
        '"Active","0"\n')
    rows, k = [], 1
    for site in ("11", "22"):
        for day in D2010:
            for ft in ("10-Hour", "100-Hour", "1-Hour"):
                rows.append((2010, f'"{k}","{day:%Y-%m-%d}T05:00Z","x","{site}","{ft}","Dead","","",'
                                   f'{8 + (k % 7)}.0,"Submitted"'))
                k += 1
        rows.append((2015, f'"{k}","2015-07-01T05:00Z","x","{site}","10-Hour","Dead","","",9.0,"Submitted"'))
        k += 1
        for day in D2025:
            rows.append((2025, f'"{k}","{day:%Y-%m-%d}T18:00Z","x","{site}","10-Hour","Dead","Lower","Gravimetric",'
                               f'{7.5 + (k % 5) * 0.37:.2f},"Submitted"'))
            k += 1
        rows.append((2025, f'"{k}","2025-03-02T12:00Z","x","{site}","10-Hour","Dead","","Moisture Probe",8.0,'
                           '"Submitted"'))
        k += 1
        rows.append((2025, f'"{k}","2025-03-03T12:00Z","x","{site}","10-Hour","Dead","","Gravimetric",0.0,'
                           '"Submitted"'))
        k += 1
        rows.append((2025, f'"{k}","2025-03-04T12:00Z","x","{site}","Duff","Dead","","",40.0,"Submitted"'))
        k += 1
    for y in (2010, 2015, 2025):
        (raw / f"dead_{y}.csv").write_text(SAMPLE_HEAD + "\n" + "\n".join(r for yy, r in rows if yy == y) + "\n")
    (raw / "dead_2011.csv").write_text(SAMPLE_HEAD + "\n")                 # an empty year, as FEMS returns it


def _point_fems_at(root: Path, monkeypatch):
    for k, v in dict(RAW=f"{root}/data/raw/fems", PROC=f"{root}/data/proc/fems",
                     SAMPLES=f"{root}/data/proc/fems/dead_samples.parquet", SITES=f"{root}/data/proc/fems/sites.parquet",
                     GRIDMET=f"{root}/data/proc/fems/gridmet").items():
        monkeypatch.setattr(FL, k, v)
    os.makedirs(FL.PROC, exist_ok=True)


def test_fems_table_is_parsed_and_joined(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    _fake_raw(tmp_path / "data" / "raw" / "fems")
    _point_fems_at(tmp_path, monkeypatch)
    FF = _load("fetch_fems", SCRIPTS / "fetch_fems.py")
    FF.build()
    d = pd.read_parquet(FL.SAMPLES)
    assert len(d) == d.sample_id.nunique() == 2 * (len(D2010) * 3 + 1 + len(D2025) + 3)
    assert set(d.cls.dropna()) == {"1h", "10h", "100h"} and d.cls.isna().sum() == 2       # duff has no class
    old = d[d.date.dt.year == 2010]
    assert (old.hour == 5).all() and (old.date == old.date.dt.normalize()).all()
    new = d[(d.date.dt.year == 2025) & d.method.eq("Gravimetric")]
    assert (new.hour.isin([12, 18])).all() and (new.value % 1 != 0).any()
    s = d.drop_duplicates("site_id").set_index("site_id")
    assert s.loc[11, "lat"] == 39.5 and s.loc[22, "lon"] == -116.0 and s.loc[11, "state"] == "Utah"
    assert s.loc[22, "elev_m"] == pytest.approx(3280 * 0.3048)              # FEMS gives feet


# ---------------------------------------------------------------- the check's pieces
def test_qc_drops_probes_and_impossible_values():
    d = pd.DataFrame(dict(method=["", "Gravimetric", "Moisture Probe", "", "", ""],
                          value=[8.0, 12.5, 9.0, 0.0, 75.0, np.nan], lat=[40.0] * 6, lon=[-110.0] * 6))
    kept, c = CK.qc(d)
    assert list(kept.value) == [8.0, 12.5]
    assert c == dict(probe=1, out_of_range=3, no_coordinates=0)


def test_stats_are_model_minus_stick():
    s = CK.stats([5.0, 7.0, 9.0, np.nan], [6.0, 8.0, 12.0, 3.0])
    assert s["n"] == 3 and s["bias"] == pytest.approx(-5 / 3, abs=1e-3)
    assert s["mae"] == pytest.approx(5 / 3, abs=1e-3) and s["rmse"] == pytest.approx(np.sqrt(11 / 3), abs=1e-3)
    assert CK.stats([], [])["n"] == 0


def test_local_solar_time_and_run_plan():
    assert CK.lst_to_utc("2010-07-01", -105.0, 13.0) == pd.Timestamp("2010-07-01 20:00", tz="UTC")
    S = pd.DataFrame({"date": pd.to_datetime(["1995-06-01", "1996-06-01", "2011-06-01", "2025-06-01"])})
    non_exam = set(FL.non_exam_years(1990, 2026, SPLITS))
    plan = CK.run_plan(S, {1995, 1996, 2011, 2025}, non_exam)
    by = {y: (s, d) for y, s, d in plan}
    assert by[1996] == (pd.Timestamp("1995-12-01"), pd.Timestamp("1995-12-01"))     # spun up on 1995's December
    assert by[1995] == (pd.Timestamp("1995-01-01"), pd.Timestamp("1995-01-31"))     # no 1994 weather: drop 30 days
    assert by[2011][0] == pd.Timestamp("2011-01-01")                                # 2010 not fetched here
    assert by[2025] == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-31"))     # 2024 is an exam year


# ---------------------------------------------------------------- the whole check on a synthetic data root
def _fake_gridmet(root: Path, sites):
    out = root / "data" / "proc" / "fems" / "gridmet"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for y in (2010, 2025):
        days = pd.date_range(f"{y}-01-01", f"{y}-03-31", freq="D")
        n = len(days)
        rows = []
        for sid in sites:
            t = 5 + 6 * np.sin(np.arange(n) / 9.0)
            rows.append(pd.DataFrame(dict(site_id=sid, date=days, tmmn=t - 7, tmmx=t + 8, rmin=20 + 10 * rng.random(n),
                                          rmax=70 + 20 * rng.random(n), vs=2 + rng.random(n),
                                          pr=np.where(rng.random(n) < 0.1, 6.0, 0.0), srad=150 + 50 * rng.random(n),
                                          fm100=9 + 3 * rng.random(n))))
        pd.concat(rows).to_parquet(out / f"gridmet_{y}.parquet")


def test_whole_check_on_a_synthetic_data_root(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    pytest.importorskip("scipy")
    _fake_raw(tmp_path / "data" / "raw" / "fems")
    _point_fems_at(tmp_path, monkeypatch)
    _load("fetch_fems", SCRIPTS / "fetch_fems.py").build()
    _fake_gridmet(tmp_path, [11, 22])
    env = dict(os.environ, ML_RATCHET_FIRE=str(tmp_path), FIRESIM_CHECKS_OUT=str(tmp_path), FEMS_WORKERS="1",
               OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "check_fems_moisture.py"], cwd=CHECKS, env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "fems_moisture.json").read_text())
    c = res["counts"]["10h"]
    assert c["fems_total"] == 2 * (len(D2010) + 1 + len(D2025) + 2) and c["dropped_exam_years"] == 2
    assert c["dropped_probe"] == 2 and c["dropped_out_of_range"] == 2
    # both runs start on 1 Jan (no 2009 weather here; 2024 is an exam year), so samples before 31 Jan are dropped
    n_spin = sum(d < pd.Timestamp(d.year, 1, 31) for d in list(D2010) + list(D2025))
    assert n_spin == 4 + 6 and c["dropped_spinup_or_no_weather"] == 2 * n_spin
    assert c["used"] == c["after_split_and_qc"] - c["dropped_spinup_or_no_weather"] > 0
    assert c["years"] == [2010, 2025]
    h = res["headline"]["10h"]
    assert h["firesim"]["n"] == h["gridmet_fm100"]["n"] == c["used"]
    assert 1.0 < h["firesim"]["mean_model"] < 45.0
    assert len(res["firesim_10h_bias_and_rmse_by_lst_hour"]["bias"]) == 24
    assert (tmp_path / "checks" / "out" / "fems_moisture_samples.parquet").exists()


def test_check_says_what_is_missing_without_data(tmp_path):
    env = dict(os.environ, ML_RATCHET_FIRE=str(tmp_path), FIRESIM_CHECKS_OUT=str(tmp_path))
    r = subprocess.run([sys.executable, "check_fems_moisture.py"], cwd=CHECKS, env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 2 and "fetch_fems.py" in r.stdout
    assert not (tmp_path / "fems_moisture.json").exists()


# ---------------------------------------------------------------- the shipped result obeys the split rule
def test_shipped_result_uses_only_non_exam_years_and_adds_up():
    f = CHECKS / "fems_moisture.json"
    if not f.exists():
        pytest.skip("checks/fems_moisture.json not written yet")
    res = json.loads(f.read_text())
    exam = set(FL.exam_years(SPLITS))
    for cls, c in res["counts"].items():
        assert not set(c["years"]) & exam, cls
        drops = sum(v for k, v in c.items() if k.startswith("dropped_"))
        assert c["fems_total"] - drops == c["used"], cls
        assert res["headline"][cls]["firesim"]["n"] == res["headline"][cls]["gridmet_fm100"]["n"] == c["used"]
