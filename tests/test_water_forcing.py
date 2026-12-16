"""Water-forcing switch: CAMELS Daymet/NLDAS in the WaterData contract (watersim.camels_forcing), default off.

Synthetic files and a stand-in WaterData only, except the last test, which reads one DEV basin's downloaded files in
non-exam years and skips when they are not on disk (data/scripts/fetch_camels_forcing.py fetches them).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WATER = ROOT / "shared" / "water"
for p in (WATER / "watersim", WATER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
pd = pytest.importorskip("pandas")

from watersim import camels_forcing as cf  # noqa: E402
from watersim import realdata  # noqa: E402
from watersim.pet import net_radiation  # noqa: E402

GAUGE = "12345678"
BASIN = "camels_" + GAUGE
HEAD = "Year Mnth Day Hr dayl(s) prcp(mm/day) srad(W/m2) swe(mm) tmax(C) tmin(C) vp(Pa)"


def _raw(seed=0, start="1980-01-01", end="2014-12-31", dtr=True):
    idx = pd.date_range(start, end, freq="D")
    r = np.random.default_rng(seed)
    doy = idx.dayofyear.to_numpy()
    tmean = 10 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25) + r.normal(0, 3, len(idx))
    rng_t = r.uniform(4, 14, len(idx)) if dtr else np.zeros(len(idx))
    return pd.DataFrame({"dayl": 43200 + 14000 * np.sin(2 * np.pi * (doy - 80) / 365.25),
                         "prcp": np.round(r.gamma(0.5, 6, len(idx)) * (r.random(len(idx)) < 0.4), 2),
                         "srad": r.uniform(80, 400, len(idx)), "swe": 0.0,
                         "tmax": tmean + rng_t / 2, "tmin": tmean - rng_t / 2,
                         "vp": r.uniform(300, 1500, len(idx))}, index=idx)


def _write(root: Path, source: str, raw: pd.DataFrame, lat=46.5, elev=812.0, area=345.6e6, gauge=GAUGE):
    d = root / "data" / "raw" / "camels_forcing" / source / "17"
    d.mkdir(parents=True, exist_ok=True)
    lines = [f"  {lat:.2f}", f" {elev:.2f}", f" {area:.0f}", HEAD]
    for t, v in raw.iterrows():
        lines.append(f"{t.year} {t.month:02d} {t.day:02d} 12\t{v.dayl:.2f}\t{v.prcp:.2f}\t{v.srad:.2f}\t{v.swe:.2f}"
                     f"\t{v.tmax:.2f}\t{v.tmin:.2f}\t{v.vp:.2f}")
    p = d / cf.FILE[source].format(g=gauge)
    p.write_text("\n".join(lines) + "\n")
    return p


def _era5(seed=1, start="1951-01-01", end="2023-12-30"):
    idx = pd.date_range(start, end, freq="D")
    r = np.random.default_rng(seed)
    t = 8 + 10 * np.sin(2 * np.pi * (idx.dayofyear.to_numpy() - 110) / 365.25)
    df = pd.DataFrame({"P": r.gamma(0.5, 6, len(idx)), "T_mean": t, "T_min": t - r.uniform(2, 8, len(idx)),
                       "T_max": t + r.uniform(2, 8, len(idx)), "SRAD": r.uniform(10, 300, len(idx)),
                       "vp": r.uniform(300, 1500, len(idx)), "wind": r.uniform(0.2, 6, len(idx)),
                       "PET": r.uniform(0, 6, len(idx)), "LRAD_net": -r.uniform(20, 90, len(idx)),
                       "pressure": 92.0}, index=idx).astype(np.float32)
    df.index.name = "date"
    return df


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_RATCHET_WATER", str(tmp_path))
    monkeypatch.delenv("WATERSHED_ROOT", raising=False)
    cf._read_cached.cache_clear()
    _write(tmp_path, "daymet", _raw(0).round(2))
    _write(tmp_path, "nldas", _raw(5, dtr=False).round(2))
    yield tmp_path
    cf._read_cached.cache_clear()


# ------------------------------------------------------------------------------------------------ reading
def test_parse_reads_header_columns_and_leap_days(root):
    raw, head = cf.read_raw(BASIN, "daymet")
    assert head == {"lat": 46.5, "elev_m": 812.0, "area_m2": 345.6e6}
    assert list(raw.columns) == cf.RAW_COLUMNS and raw.index.name == "date"
    assert raw.index[0] == pd.Timestamp("1980-01-01") and raw.index[-1] == pd.Timestamp("2014-12-31")
    assert pd.Timestamp("1984-02-29") in raw.index and len(raw) == 12784
    assert cf.available("daymet") == [BASIN] and cf.available("nldas") == [BASIN]
    with pytest.raises(FileNotFoundError):
        cf.read_raw("camels_87654321", "daymet")
    with pytest.raises(ValueError):
        cf.path("camels_123", "daymet")
    with pytest.raises(ValueError):
        cf.path(BASIN, "maurer")


# ------------------------------------------------------------------------------------------------ PET
def _caravan_pm(T, Td, u10, rn_sw, rn_lw, p):
    """Caravan code/pet.py (_preprocess_inputs + _calculate_pm_pet_daily), transcribed line by line."""
    u2 = np.sqrt(u10 ** 2) * 4.87 / (np.log(67.8 * 10 - 5.42))
    rn = (rn_sw + rn_lw) * 3600 * 24 / 1e6
    lmbda, cp, eps = 2.45, 1.013e-3, 0.622
    gamma = cp * p / (eps * lmbda)
    svp = 0.6108 * np.exp((17.27 * T) / (T + 237.3))
    delta = 4098.0 * svp / (T + 237.3) ** 2
    avp = 0.6108 * np.exp((17.27 * Td) / (Td + 237.3))
    num = 0.408 * delta * (rn - 0) + gamma * (900 / (T + 273)) * u2 * (svp - avp)
    return np.clip(num / (delta + gamma * (1 + 0.34 * u2)), 0, None)


def test_pet_is_caravans_penman_monteith():
    r = np.random.default_rng(3)
    n = 5000
    T = r.uniform(-25, 38, n)
    Td = T - r.uniform(0, 20, n)
    u10, sw, lw, p = r.uniform(0, 12, n), r.uniform(0, 350, n), -r.uniform(0, 120, n), r.uniform(60, 103, n)
    ea = 0.6108 * np.exp(17.27 * Td / (Td + 237.3))
    ours = cf.pet_fao56_caravan(T, ea, (sw + lw) * 0.0864, u10 * cf.WIND_2M_FACTOR, p)
    np.testing.assert_allclose(ours, _caravan_pm(T, Td, u10, sw, lw, p), rtol=1e-12, atol=1e-12)
    assert abs(cf.FAO56_DEFAULT_WIND10 * cf.WIND_2M_FACTOR - 2.0) < 1e-12


# ------------------------------------------------------------------------------------------------ mapping
def test_to_contract_units_and_radiation():
    raw = _raw(2, "2000-01-01", "2001-12-31")
    head = {"lat": 40.0, "elev_m": 1500.0, "area_m2": 1e8}
    w = np.linspace(0.5, 5, len(raw))
    lw = -np.linspace(30, 80, len(raw))
    df = cf.to_contract(raw, head, w, extras=True, lrad_net=lw)
    assert list(df.columns) == cf.CONTRACT + cf.EXTRAS and (df.dtypes == np.float32).all()
    rs = raw.srad * raw.dayl / 86400
    np.testing.assert_allclose(df.SRAD, (1 - 0.23) * rs, rtol=1e-6)
    np.testing.assert_allclose(df.SRAD_in, rs, rtol=1e-6)
    np.testing.assert_allclose(df.T_mean, (raw.tmax + raw.tmin) / 2, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(df.P, raw.prcp, rtol=1e-6)
    np.testing.assert_allclose(df.vp, raw.vp, rtol=1e-6)
    np.testing.assert_allclose(df.wind, w, rtol=1e-6)
    np.testing.assert_allclose(df.LRAD_net, lw, rtol=1e-6)
    np.testing.assert_allclose(df.pressure, 101.3 * ((293 - 0.0065 * 1500) / 293) ** 5.26, rtol=1e-6)
    tm = ((raw.tmax + raw.tmin) / 2).to_numpy()
    pet = cf.pet_fao56_caravan(tm, raw.vp.to_numpy() / 1000, ((1 - 0.23) * rs.to_numpy() + lw) * 0.0864,
                               w * cf.WIND_2M_FACTOR, df.pressure.to_numpy(float))
    np.testing.assert_allclose(df.PET, pet, rtol=1e-5, atol=1e-6)
    fao = cf.to_contract(raw, head, 2.0, extras=True)                     # net longwave from FAO-56 eq. 39
    rn = net_radiation(raw.tmax.to_numpy(), raw.tmin.to_numpy(), rs.to_numpy(), raw.vp.to_numpy(), 40.0,
                       raw.index.dayofyear.to_numpy(), 1500.0)
    np.testing.assert_allclose((fao.SRAD + fao.LRAD_net).to_numpy(float) * 0.0864, rn, rtol=1e-5, atol=1e-4)
    assert (fao.wind == 2.0).all() and (fao.PET >= 0).all()


def test_forcing_swaps_dtr_and_window(root):
    e = _era5()
    al = cf.forcing(BASIN, "1985-01-01", "1986-12-31", source="daymet", era5=e)
    raw, _ = cf.read_raw(BASIN, "daymet")
    idx = al.index
    np.testing.assert_allclose(al.P, raw.prcp.loc[idx], rtol=1e-6)
    np.testing.assert_array_equal(al.wind, e.wind.loc[idx])
    assert not np.allclose(al.PET, e.PET.loc[idx])
    pt = cf.forcing(BASIN, "1985-01-01", "1986-12-31", source="daymet", swap="PT", era5=e)
    for c in ("SRAD", "vp", "wind", "PET"):
        np.testing.assert_array_equal(pt[c], e[c].loc[idx])
    for c in ("P", "T_mean", "T_min", "T_max"):
        np.testing.assert_array_equal(pt[c], al[c])
    p_only = cf.forcing(BASIN, "1985-01-01", "1986-12-31", source="daymet", swap="P", era5=e)
    np.testing.assert_array_equal(p_only.P, al.P)
    for c in ("T_mean", "T_min", "T_max", "SRAD", "vp", "wind", "PET"):
        np.testing.assert_array_equal(p_only[c], e[c].loc[idx])
    assert list(pt.columns) == cf.CONTRACT and list(p_only.columns) == cf.CONTRACT
    # NLDAS-like file: no diurnal range. 'auto' keeps the file's mean and takes ERA5-Land's range.
    rn, _ = cf.read_raw(BASIN, "nldas")
    assert not cf.has_dtr(rn) and cf.has_dtr(raw)
    nl = cf.forcing(BASIN, "1985-01-01", "1986-12-31", source="nldas", era5=e)
    np.testing.assert_allclose(nl.T_mean, rn.tmax.loc[idx], atol=1e-4)
    np.testing.assert_allclose(nl.T_max - nl.T_min, (e.T_max - e.T_min).loc[idx], atol=1e-4)
    keep = cf.forcing(BASIN, "1985-01-01", "1986-12-31", source="nldas", era5=e, dtr="source")
    assert (keep.T_max == keep.T_min).all()
    assert cf.meta(BASIN, "nldas")["diurnal_range"].startswith("era5land")
    assert cf.meta(BASIN, "daymet")["diurnal_range"].startswith("source")
    # the record ends 2014-12-31; asking past it is an error, not a silent cut
    with pytest.raises(ValueError, match="outside the CAMELS forcing record"):
        cf.forcing(BASIN, "2014-10-01", "2015-09-30", source="daymet", era5=e)
    with pytest.raises(ValueError):
        cf.forcing(BASIN, source="daymet", era5=e, swap="T")
    with pytest.raises(ValueError):
        cf.forcing(BASIN, source="daymet", era5=e, lw="era5")
    with pytest.raises(ValueError):
        cf.forcing(BASIN, source="daymet", era5=e, dtr="none")
    const = cf.forcing(BASIN, "1985-01-01", "1985-12-31", source="daymet", wind=cf.FAO56_DEFAULT_WIND10,
                       lw="fao56", era5=None)                              # needs no ERA5-Land at all
    assert np.isfinite(const.to_numpy()).all()


def test_swapped_restores_the_loader(root):
    e = _era5()
    calls = []

    def era5_loader(b, start=None, end=None, extras=True):
        calls.append(extras)
        return (e if extras else e[cf.CONTRACT]).loc[start:end]

    wd = types.SimpleNamespace(forcing=era5_loader)
    with cf.swapped(wd, "daymet") as patched:
        f = wd.forcing(BASIN, "1990-01-01", "1990-12-31")
        assert wd.forcing is patched and f.index[0] == pd.Timestamp("1990-01-01")
        np.testing.assert_allclose(f.P, cf.read_raw(BASIN, "daymet")[0].prcp.loc["1990"], rtol=1e-6)
    assert wd.forcing is era5_loader and calls == [True]


# ------------------------------------------------------------------------------------------------ realdata switch
def _fake_wd(e):
    return types.SimpleNamespace(basins=lambda region="camels", split=None: [BASIN, "camels_00000002"],
                                 forcing=lambda b, start=None, end=None, extras=True:
                                 (e if extras else e[cf.CONTRACT]).loc[start:end],
                                 forcing_meta=lambda b: {"basin_id": b, "source": "stand-in ERA5-Land"})


def test_realdata_default_path_unchanged(root, monkeypatch):
    """forcing='era5land' (the default) is the v1.0/1.1 code path: nonexam_forcing returns WaterData's frame itself,
    and random_forcing draws the same windows and frames with and without the keyword. The draws' fingerprint was
    taken from the committed realdata.py before the switch (experiments/water-forcing/check_default_identical.py
    compares the two codes on 914 outputs)."""
    e = _era5()
    fake = _fake_wd(e)
    monkeypatch.setattr(realdata, "_wd", lambda: fake)
    df, meta = realdata.nonexam_forcing(BASIN, "2000-10-01", "2008-09-30")
    pd.testing.assert_frame_equal(df, e.loc["2000-10-01":"2008-09-30"])
    assert meta == {"basin_id": BASIN, "source": "stand-in ERA5-Land"}
    h = hashlib.sha256()
    for seed in range(24):
        a = realdata.random_forcing(seed, years=6)
        b = realdata.random_forcing(seed, years=6, forcing="era5land")
        pd.testing.assert_frame_equal(a[0], b[0])
        assert a[1:] == b[1:]
        h.update(json.dumps(a[2], sort_keys=True).encode())
    assert h.hexdigest() == PINNED_DRAWS
    with pytest.raises(ValueError):
        realdata.nonexam_forcing(BASIN, "2000-10-01", "2008-09-30", forcing="maurer")


PINNED_DRAWS = "b48f3040f552cfd69473317e76bf8c9f81a965370f7667a6c7e6e381623283be"   # from HEAD 53c5193, before the switch


def test_realdata_camels_switch_keeps_the_exam_guard(root, monkeypatch):
    e = _era5()
    fake = _fake_wd(e)
    monkeypatch.setattr(realdata, "_wd", lambda: fake)
    df, meta = realdata.nonexam_forcing(BASIN, "2000-10-01", "2008-09-30", forcing="daymet")
    assert list(df.columns) == cf.CONTRACT and df.index[0] == pd.Timestamp("2000-10-01")
    assert meta["basin_id"] == BASIN and meta["from_source"] == cf.SWAPS["all"] and "CAMELS" in meta["source"]
    with pytest.raises(PermissionError):
        realdata.nonexam_forcing(BASIN, "1995-01-01", "1996-01-01", forcing="daymet")
    with pytest.raises(PermissionError):
        realdata.nonexam_forcing(BASIN, "2014-01-01", "2016-01-01", forcing="nldas")
    free = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in realdata.free_windows()]
    for seed in range(12):
        f, m, info = realdata.random_forcing(seed, years=4, forcing="daymet", swap="PT", exact_years=True)
        s0, s1 = pd.Timestamp(info["start"]), pd.Timestamp(info["end"])
        assert info["basin_id"] == BASIN                         # the only basin with a CAMELS file
        assert pd.Timestamp("1980-01-01") <= s0 and s1 <= pd.Timestamp("2014-12-31")
        assert any(a <= s0 and s1 <= b for a, b in free)
        np.testing.assert_array_equal(f.PET, e.PET.loc[s0:s1])  # swap='PT' keeps ERA5-Land PET
    with pytest.raises(ValueError, match="region 'camels' only"):
        realdata.random_forcing(0, region="camelsgb", forcing="daymet")


def test_build_stage_is_optional():
    spec = importlib.util.spec_from_file_location("water_build", WATER / "data" / "build.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    assert b.STAGES == ['caravan', 'nwis', 'nwm', 'snotel', 'reservoirs', 'cdec', 'gr4j', 'baselines', 'verify']
    assert b.OPTIONAL == ['camels_forcing'] and 'camels_forcing' in b.FUNCS and 'camels_forcing' in b.DOWNLOADS


# ------------------------------------------------------------------------------------------------ real files (dev)
def test_downloaded_files_on_a_dev_basin():
    """One DEV basin's downloaded files, water years 1981-1988 only (no exam basin, no exam window)."""
    data = Path(cf.data_root())
    sp = json.loads((WATER / "data" / "proc" / "splits.json").read_text())["camels_us"]
    b = sp["dev"][0]
    assert b not in sp["exam"]
    man = data / "data" / "raw" / "camels_forcing" / "MANIFEST.json"
    if not man.exists():
        pytest.skip("CAMELS forcing not downloaded (data/scripts/fetch_camels_forcing.py)")
    cf._read_cached.cache_clear()
    m = json.loads(man.read_text())
    for src in cf.SOURCES:
        p = Path(cf.path(b, src))
        rel = p.relative_to(data / "data" / "raw" / "camels_forcing").as_posix()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == m["files"][rel]["sha256"]
        raw, head = cf.read_raw(b, src)
        assert raw.index[0] == pd.Timestamp("1980-01-01") and raw.index[-1] == pd.Timestamp("2014-12-31")
        assert len(raw) == len(pd.date_range("1980-01-01", "2014-12-31"))
        w = raw.loc["1980-10-01":"1988-09-30"]
        assert w.notna().all().all() and (w.prcp >= 0).all() and w.tmin.between(-50, 40).all()
        assert (w.tmax >= w.tmin).all() and (w.dayl > 0).all() and (w.vp > 0).all()
        assert cf.has_dtr(w) == (src == "daymet")             # CAMELS NLDAS: tmax == tmin every day
