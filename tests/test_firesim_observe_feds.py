"""FireSim's merged FEDS perimeter emulator (firesim.feds, opt-in through observe(..., feds=...); 11 Dec 2026).

FireCast and FireDetective each built a FEDS-like emulator (HANDOFF section 4 item 6). The merged one must reproduce
each, bit for bit, with that model's preset, on synthetic burn-time grids seen through FireSim's VIIRS emulator. The
models' own emulator files are loaded by path (they are numpy/scipy only) and are not modified. Fast; no data."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
FIRE = ROOT / "shared" / "fire"
for p in (FIRE / "firesim", FIRE):                                   # as tests/test_fire.py does
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import firesim as fs  # noqa: E402
from firesim import feds as F  # noqa: E402

FC_SRC = ROOT / "models" / "firecast" / "training" / "src" / "feds_emu.py"
FD_SRC = ROOT / "models" / "firedetective" / "training" / "feats.py"
FC_CAL = json.loads((ROOT / "models" / "firecast" / "training" / "results" / "calib_feds.json").read_text())["best"]
FD_CAL = json.loads((ROOT / "models" / "firedetective" / "training" / "results" / "calib_feds.json").read_text())["best"]
LAT, LON = 39.0, -120.6
X0, Y1 = -2_101_515.0, 2_034_975.0                                  # a FireData-style grid corner (15 + 90 k m)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FC = _load("_firecast_feds_emu", FC_SRC)
FD = _load("_firedetective_feats", FD_SRC)


# ---------------------------------------------------------------- synthetic burn-time grids
def burn_grid(n, res, seed, ign=None, hours=96.0, t_ign=2.0, head_mmin=6.0):
    """A simulate()-like output: an elliptical, wind-driven fire on a heterogeneous landscape with an unburnable
    patch, arrival times in hours since start (NaN = unburned by the end)."""
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter
    yy, xx = np.mgrid[:n, :n].astype(float)
    r0, c0 = ign if ign is not None else (n * rng.uniform(0.35, 0.65), n * rng.uniform(0.35, 0.65))
    th = rng.uniform(0, 2 * np.pi)                                   # spread direction
    dx, dy = (xx - c0) * res, (r0 - yy) * res
    a = dx * np.sin(th) + dy * np.cos(th)                            # along the head direction, m
    b = -dx * np.cos(th) + dy * np.sin(th)
    lw = rng.uniform(1.5, 3.5)
    ros = head_mmin * np.exp(0.5 * gaussian_filter(rng.standard_normal((n, n)), 3) * 3)   # m/min
    d_eff = np.hypot(np.where(a > 0, a, 2.5 * a) / 1.0, b * lw)      # backing 2.5x slower, flanks lw x slower
    arr = t_ign + d_eff / (ros * 60.0)
    lake = np.hypot(yy - (r0 + rng.uniform(-8, 8)), xx - (c0 + rng.uniform(-8, 8))) < rng.uniform(2, 5)
    arr[lake] = np.nan
    arr[arr > hours] = np.nan
    start = pd.Timestamp("2020-08-14 18:00", tz="UTC")
    end = start + pd.Timedelta(hours=hours)
    hpa = rng.uniform(4000, 14000, (n, n))
    meta = dict(res_m=res, lat=LAT, lon=LON, transform=(X0, res, 0.0, Y1, 0.0, -res))
    return dict(arrival_time=arr, rasters=dict(ros=ros, heat_per_area=hpa), meta=meta, start=start, end=end,
                fuel_raster=np.full((n, n), 102))


def snpp_passes(out, seed):
    return [o for o in fs.satellite.nominal_overpasses(out["start"], out["end"], LAT, LON, "viirs", rng=seed)
            if o[1] == "S-NPP"]


def observed(out, seed, **kw):
    return fs.observe(out, "viirs", overpasses=snpp_passes(out, seed), rng=seed, lat=LAT, lon=LON, **kw)


# ---------------------------------------------------------------- each model's own step binning (copied verbatim)
def firecast_key(tp, lon):
    """models/firecast/training/src/simbank.py: S-NPP pass -> (local day, 'AM'|'PM') or None."""
    lt = (tp + pd.Timedelta(hours=lon / 15.0)).tz_convert(None)
    h = lt.hour + lt.minute / 60.0
    if 10.0 <= h <= 17.0:
        return (lt.normalize(), "PM")
    if h >= 22.0 or h <= 5.0:
        return ((lt + pd.Timedelta(hours=3)).normalize(), "AM")
    return None


def firedetective_key(t, lon):
    """models/firedetective/training/simbank.py: pass -> (local day of the bin, is_day)."""
    lt = pd.Timestamp(t).tz_convert(None) + pd.Timedelta(hours=lon / 15.0)
    isday = 6 <= lt.hour < 18
    return (lt.normalize() if isday or lt.hour >= 18 else lt.normalize() - pd.Timedelta(days=1), isday)


def firecast_steps(ob, lon):
    ops = list(ob["overpasses"]["time"])
    keys = {}
    for t in ops:
        k = firecast_key(t, lon)
        if k is not None:
            keys.setdefault(k, []).append(t)
    order = sorted(keys, key=lambda k: (k[0], k[1] == "PM"))
    det = ob["detections"]
    return [det[det.time.isin(keys[k])] for k in order], order


def firedetective_steps(ob, lon):
    ops = list(ob["overpasses"]["time"])
    bins = {}
    for t in ops:
        bins.setdefault(firedetective_key(t, lon), []).append(t)
    order = sorted(bins, key=lambda k: (k[0], not k[1]))
    det = ob["detections"]
    det = det[det.true_fire] if len(det) else det
    steps = [det[det.time.isin(bins[k])] if len(det) else det for k in order]
    em_in = [dict(x=d.x.values if len(d) else np.zeros(0), y=d.y.values if len(d) else np.zeros(0),
                  ds=d.pix_km_scan.values if len(d) else np.zeros(0), dt=d.pix_km_track.values if len(d) else np.zeros(0))
             for d in steps]
    return em_in, order


def fc_points(steps, shape):
    return [FC.points_raster(d.row.values if len(d) else [], d.col.values if len(d) else [], shape) for d in steps]


def same(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    assert a.shape == b.shape
    assert np.array_equal(a, b), f"{int((a != b).sum())} cells differ"


# ---------------------------------------------------------------- presets are the models' calibrated values
def test_presets_are_the_shipped_calibrations():
    fc, fd = F.PRESETS["firecast"], F.PRESETS["firedetective"]
    assert (fc["buffer_m"], fc["close_m"], fc["line_m"]) == (FC_CAL["b_m"], FC_CAL["a_m"], FC_CAL["d_m"])
    assert (FC_CAL["b_m"], FC_CAL["a_m"], FC_CAL["d_m"]) == (190.0, 1000.0, 500.0)   # not feds_emu.DEFAULT
    assert fd["close_m"] == FD.FEDS_PARAMS["close_cells"] * FD.RES == FD_CAL["close_cells"] * 180.0 == 540.0
    assert fd["pixel_scale"] == FD.FEDS_PARAMS["shrink"] == FD_CAL["shrink"] == 1.0
    assert F.DEFAULT_PRESET == "firecast" and F.options() == fc


def test_options_are_checked():
    with pytest.raises(ValueError):
        F.options("feds_v9")
    with pytest.raises(TypeError):
        F.options(close_cells=3)
    with pytest.raises(ValueError):
        F.options(footprint="hexagon")


# ---------------------------------------------------------------- FireCast's emulator
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_firecast_preset_reproduces_feds_emu(seed):
    """Masks and fire lines equal feds_emu.sequence() with the shipped calibration, at FireCast's 90 m grid."""
    n = 96
    out = burn_grid(n, 90.0, seed, ign=(5.0, 50.0) if seed == 3 else None, t_ign=16.0)   # seed 3 reaches the edge
    ob = observed(out, seed)
    steps, keys = firecast_steps(ob, LON)
    assert len(steps) >= 6 and sum(len(d) for d in steps) > 20 and any(len(d) == 0 for d in steps)
    pts = fc_points(steps, (n, n))
    want_m, want_l = FC.sequence(pts, (n, n), 90.0, FC_CAL)
    for got in (F.perimeters(steps, (n, n), 90.0, preset="firecast"),          # detection tables
                F.perimeters(pts, (n, n), 90.0)):                              # point rasters, default preset
        for k in range(len(steps)):
            same(got["masks"][k], want_m[k])
            same(got["lines"][k], want_l[k])
    if seed == 3:
        assert want_m[-1][0].any()


@pytest.mark.parametrize("b,a,d", [(b, a, 750.0) for b in (150.0, 190.0, 250.0) for a in (0.0, 300.0, 600.0, 1000.0,
                                                                                          1500.0)]
                         + [(190.0, 1000.0, d) for d in (375.0, 500.0, 1000.0, 1500.0)])
def test_firecast_calibration_grid_maps_onto_merged_options(b, a, d):
    """Every point of FireCast's dev calibration grid is one setting of the merged emulator."""
    n = 64
    out = burn_grid(n, 90.0, 11, hours=60.0, head_mmin=4.0)
    steps, _ = firecast_steps(observed(out, 11), LON)
    pts = fc_points(steps, (n, n))
    want_m, want_l = FC.sequence(pts, (n, n), 90.0, dict(b_m=b, a_m=a, d_m=d))
    got = F.perimeters(pts, (n, n), 90.0, preset="firecast", buffer_m=b, close_m=a, line_m=d)
    for k in range(len(pts)):
        same(got["masks"][k], want_m[k])
        same(got["lines"][k], want_l[k])


def test_firecast_continuation_from_an_observed_perimeter():
    """twin.py: E.sequence([pts_am, pts_pm], ..., init_mask=now) ('hull' mode)."""
    n = 80
    out = burn_grid(n, 90.0, 5)
    arr = out["arrival_time"]
    now = np.isfinite(arr) & (arr <= 30.0)
    steps, _ = firecast_steps(observed(out, 5), LON)
    pts = fc_points(steps, (n, n))[-2:]
    want_m, want_l = FC.sequence(pts, (n, n), 90.0, FC_CAL, init_mask=now)
    got = F.perimeters(pts, (n, n), 90.0, preset="firecast", init_mask=now)
    for k in range(2):
        same(got["masks"][k], want_m[k])
        same(got["lines"][k], want_l[k])


# ---------------------------------------------------------------- FireDetective's emulator
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_firedetective_preset_reproduces_feds_emulate(seed):
    """Masks equal feats.feds_emulate() with FEDS_PARAMS at FireDetective's 180 m grid (pixel footprints from x/y and
    the scan-angle pixel sizes); no fire line."""
    n = 56
    out = burn_grid(n, 180.0, seed, ign=(3.0, 28.0) if seed == 3 else None, head_mmin=9.0)
    ob = observed(out, seed)
    em_in, _ = firedetective_steps(ob, LON)
    assert len(em_in) >= 6 and sum(len(e["x"]) for e in em_in) > 20
    assert len({round(v, 3) for e in em_in for v in e["ds"]}) > 1              # pixel sizes vary with scan angle
    want = FD.feds_emulate((n, n), X0, Y1, 180.0, em_in)
    got = F.perimeters(em_in, (n, n), 180.0, x0=X0, y1=Y1, preset="firedetective")
    assert got["lines"] is None
    same(got["masks"], want)


@pytest.mark.parametrize("cells,shrink", [(c, s) for c in (0, 1, 2, 3, 4) for s in (0.5, 0.75, 1.0)])
def test_firedetective_calibration_grid_maps_onto_merged_options(cells, shrink):
    """Every point of FireDetective's dev calibration grid: close_cells c at 180 m is close_m = 180 c."""
    n = 48
    out = burn_grid(n, 180.0, 12, hours=60.0, head_mmin=9.0)
    em_in, _ = firedetective_steps(observed(out, 12), LON)
    want = FD.feds_emulate((n, n), X0, Y1, 180.0, em_in, dict(close_cells=cells, shrink=shrink))
    got = F.perimeters(em_in, (n, n), 180.0, x0=X0, y1=Y1, preset="firedetective", close_m=180.0 * cells,
                       pixel_scale=shrink)
    same(got["masks"], want)


def test_firedetective_continuation_from_an_observed_perimeter():
    """twin.py: feats.feds_emulate(...) | m0 ('union' mode)."""
    n = 56
    out = burn_grid(n, 180.0, 4, head_mmin=9.0)
    arr = out["arrival_time"]
    m0 = np.isfinite(arr) & (arr <= 20.0)
    em_in, _ = firedetective_steps(observed(out, 4), LON)
    want = FD.feds_emulate((n, n), X0, Y1, 180.0, em_in) | m0[None]
    got = F.perimeters(em_in, (n, n), 180.0, x0=X0, y1=Y1, preset="firedetective", init_mask=m0)
    same(got["masks"], want)


def test_pixel_footprint_clips_at_the_grid_edge_like_feats():
    """Detections straddling or beyond every edge, all pixel sizes."""
    rng = np.random.default_rng(0)
    n, res = 20, 180.0
    x = X0 + rng.uniform(-600, n * res + 600, 400)
    y = Y1 - rng.uniform(-600, n * res + 600, 400)
    ds, dt = rng.uniform(0.375, 0.79, 400), rng.uniform(0.375, 0.75, 400)
    for s in (0.5, 0.75, 1.0):
        same(F.pixel_footprint((n, n), X0, Y1, res, x, y, ds, dt, s), FD.stamp_pixels((n, n), X0, Y1, res, x, y, ds, dt, s))


# ---------------------------------------------------------------- through observe(), and the default unchanged
def test_observe_default_is_unchanged_and_feds_draws_no_random_numbers():
    out = burn_grid(64, 90.0, 7)
    plain = observed(out, 7)
    again = observed(out, 7, feds=None)
    with_feds = observed(out, 7, feds=True)
    assert set(plain) == set(again) == {"detections", "overpasses"}
    pd.testing.assert_frame_equal(plain["detections"], again["detections"])
    pd.testing.assert_frame_equal(plain["detections"], with_feds["detections"])
    pd.testing.assert_frame_equal(plain["overpasses"], with_feds["overpasses"])
    assert with_feds["feds"]["options"] == F.PRESETS["firecast"]


@pytest.mark.parametrize("seed", [1, 2])
def test_observe_feds_matches_each_model_pipeline(seed):
    # FireCast: 90 m, its half-day window, every detection kept
    n = 80
    out = burn_grid(n, 90.0, seed)
    ob = observed(out, seed, feds="firecast")
    steps, keys = firecast_steps(ob, LON)
    want_m, want_l = FC.sequence(fc_points(steps, (n, n)), (n, n), 90.0, FC_CAL)
    assert [lb for lb in ob["feds"]["labels"]] == [k[0] + pd.Timedelta(hours=12 if k[1] == "PM" else 0) for k in keys]
    same(ob["feds"]["masks"], np.array(want_m))
    same(ob["feds"]["lines"], np.array(want_l))
    # FireDetective: 180 m, its day/night bins, true detections only, x/y from the grid transform
    n = 48
    out = burn_grid(n, 180.0, seed, head_mmin=9.0)
    ob = observed(out, seed, feds={"preset": "firedetective"})
    em_in, keys = firedetective_steps(ob, LON)
    same(ob["feds"]["masks"], FD.feds_emulate((n, n), X0, Y1, 180.0, em_in))
    assert ob["feds"]["labels"] == [k[0] + pd.Timedelta(hours=12) if k[1] else k[0] + pd.Timedelta(days=1)
                                    for k in keys]


# ---------------------------------------------------------------- half-day windows
def test_half_day_windows_match_each_model():
    times = pd.date_range("2021-07-01", periods=3 * 24 * 60 // 7, freq="7min", tz="UTC")
    for lon in (-124.2, -112.5, -97.5, -80.0):
        for t in times:
            k = firecast_key(t, lon)
            want = None if k is None else k[0] + pd.Timedelta(hours=12 if k[1] == "PM" else 0)
            assert F.half_day_label(t, lon, "firecast") == want
            k = firedetective_key(t, lon)
            want = k[0] + (pd.Timedelta(hours=12) if k[1] else pd.Timedelta(days=1))
            assert F.half_day_label(t, lon, "firedetective") == want


def test_both_windows_agree_on_snpp_passes():
    """The two windows differ only for passes at local 05-10 h or 17-22 h; S-NPP passes near 01:30 and 13:30."""
    start = pd.Timestamp("2021-07-01", tz="UTC")
    for lat, lon in ((33.0, -117.0), (39.0, -120.6), (46.5, -114.0), (35.0, -84.0)):
        for t, sat, _ in fs.satellite.nominal_overpasses(start, start + pd.Timedelta(days=20), lat, lon, "viirs", rng=0):
            if sat == "S-NPP":
                assert F.half_day_label(t, lon, "firecast") == F.half_day_label(t, lon, "firedetective")


# ---------------------------------------------------------------- basic physics of the product
@pytest.mark.parametrize("preset,res", [("firecast", 90.0), ("firedetective", 180.0)])
def test_perimeters_only_grow_and_start_after_ignition(preset, res):
    """No detection and no perimeter before ignition; perimeters never shrink; each detection's centre cell is
    inside its step's perimeter; fire lines lie on the perimeter's edge."""
    n = 64 if res == 90.0 else 40
    t_ign = 40.0
    out = burn_grid(n, res, 9, hours=110.0, t_ign=t_ign, head_mmin=6.0 if res == 90.0 else 9.0)
    ob = observed(out, 9, params=dict(false_rate=0.0), feds=preset)
    det, P = ob["detections"], ob["feds"]
    t_h = (det.time - out["start"]) / pd.Timedelta(hours=1)
    assert len(det) > 0 and (t_h >= t_ign).all()
    masks = P["masks"]
    assert masks.shape[0] == len(P["labels"]) >= 8
    area = masks.reshape(len(masks), -1).sum(1)
    assert np.all(np.diff(area) >= 0) and all(np.all(masks[k] <= masks[k + 1]) for k in range(len(masks) - 1))
    first = next(k for k, ts in enumerate(P["times"]) if det.time.isin(ts).any())
    assert first > 0 and not masks[:first].any() and masks[first].any()
    for k, ts in enumerate(P["times"]):
        d = det[det.time.isin(ts)]
        r = np.round(d.row.values).astype(int)
        c = np.round(d.col.values).astype(int)
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        assert masks[k][r[ok], c[ok]].all()
    if P["lines"] is not None:
        assert all(np.all(P["lines"][k] <= F.boundary(masks[k])) for k in range(len(masks)))
        assert P["lines"].any()


def test_hull_and_union_agree_without_an_initial_perimeter():
    n = 64
    out = burn_grid(n, 90.0, 6)
    steps, _ = firecast_steps(observed(out, 6), LON)
    a = F.perimeters(steps, (n, n), 90.0, init_mode="hull")
    b = F.perimeters(steps, (n, n), 90.0, init_mode="union")
    same(a["masks"], b["masks"])


# ================================================================ persistence (DRAFT, off by default, not calibrated)
from firesim import persistence as PS  # noqa: E402

P_LON = -110.0
P_START = pd.Timestamp("2020-08-01 18:00", tz="UTC")


@pytest.fixture(scope="module")
def grass():
    """41 x 41 flat GR2 grass at 90 m, no canopy, generated dry-summer weather with a 2 m/s mean wind."""
    ls = fs.generate_landscape((41, 41), 90.0, kind="parametric", region="great_basin", rng=1)
    ls["fuel"][:] = 102
    ls["slope"][:] = 0
    ls["cc"][:] = 0
    ls.meta["lon"] = P_LON
    w = fs.generate_weather(P_START - pd.Timedelta(hours=72), hours=200, climate="west_dry_summer", lon=P_LON, rng=3,
                            wind=2.0)
    return ls, w


def prun(grass, hours=24, persistence=None, rng=0, **kw):
    ls, w = grass
    return PS.run(ls, w, {"rowcol": [(20, 20)]}, P_START, P_START + pd.Timedelta(hours=hours), persistence=persistence,
                  rng=rng, spotting=False, return_perimeters=False, **kw)


def burned(o):
    return int(np.isfinite(o["arrival_time"]).sum())


def test_persistence_defaults_are_off_and_checked():
    P = PS.options()
    assert P == PS.DEFAULTS and PS.is_off(P) and not PS.needs_segments(P)
    for k, v in PS.MODEL_PRIORS["firecast_p1"].items():                       # priors are recorded, not defaults
        assert P[k] != v
    with pytest.raises(TypeError):
        PS.options(burnout=0.5)
    for bad in (dict(p_stall_day=1.5), dict(night_moisture=0.8), dict(night_ros=0.0), dict(age_ros=[]),
                dict(waf=1.4), dict(day_hours=(20.0, 8.0))):
        with pytest.raises(ValueError):
            PS.options(**bad)
    assert set(PS.CALIBRATION_NEEDS) >= {"targets", "p_stall_day, p_stall_night", "night_moisture", "night_ros",
                                         "age_ros", "waf", "p_burnout, n_sectors"}


def test_persistence_dev_fit_is_opt_in_and_valid():
    """The 16 Dec 2026 dev fit passes options(), needs segments, and leaves the defaults off."""
    P = PS.options(**PS.DEV_FIT)
    assert PS.needs_segments(P) and not PS.is_off(P)
    assert PS.is_off(PS.options())
    assert PS.DEV_FIT == dict(p_stall_day=0.5, p_stall_night=0.5, night_ros=0.7)


def test_persistence_off_is_exactly_simulate(grass):
    ls, w = grass
    ref = fs.simulate(ls, w, {"rowcol": [(20, 20)]}, P_START, P_START + pd.Timedelta(hours=24), rng=0, spotting=False,
                      return_perimeters=False)
    for p in (None, {}, dict(night_ros=1.0, p_burnout=0.0)):
        o = prun(grass, persistence=p)
        np.testing.assert_array_equal(o["arrival_time"], ref["arrival_time"])
        assert "segments" not in o and "persistence" not in o


def test_segments_split_at_local_solar_day_hours():
    for lon in (-124.2, -120.6, -112.5, -110.0, -97.5, -80.0):
        start = P_START + pd.Timedelta(minutes=17)
        end = start + pd.Timedelta(hours=75)
        segs = PS.segments(start, end, lon)
        assert segs[0][0] == start and segs[-1][1] == end
        for (_, a1, night), (b0, _, night2) in zip(segs, segs[1:]):
            assert a1 == b0 and night != night2                             # contiguous, alternating
            assert PS.local_hour(a1, lon) in (8.0, 20.0)
        for a0, a1, night in segs:
            assert pd.Timedelta(0) < a1 - a0 <= pd.Timedelta(hours=12)
            assert night == (not 8.0 <= PS.local_hour(a0, lon) < 20.0)


def test_age_factor_and_night_weight():
    tab = PS.MODEL_PRIORS["firecast_p1"]["age_ros"]
    assert PS.age_factor(0, tab) == 2.6 and PS.age_factor(7, tab) == 0.55 and PS.age_factor(30, tab) == 0.55
    assert PS.age_factor(5, None) == 1.0
    assert PS.night_weight(15.0) == pytest.approx(0.0) and PS.night_weight(3.0) == pytest.approx(1.0)
    assert PS.night_weight(9.0) == pytest.approx(0.5) and PS.night_weight(21.0) == pytest.approx(0.5)


def test_night_moisture_is_firedetective_v2():
    idx = pd.date_range(P_START, periods=72, freq="h")
    w = pd.DataFrame(dict(m1h=np.full(72, 5.0), m10h=np.full(72, 6.0), m100h=np.full(72, 8.0)), index=idx)
    same_w = PS.night_moisture(w, P_LON, 1.0)
    pd.testing.assert_frame_equal(same_w, w)
    f = 1.6
    got = PS.night_moisture(w, P_LON, f)
    lh = ((w.index.tz_convert(None) + pd.Timedelta(hours=P_LON / 15.0)).hour.to_numpy() + 0.5)  # FireDetective's lines
    night = 0.5 * (1 - np.cos(2 * np.pi * (lh - 15.0) / 24.0))
    fac = 1.0 + (f - 1.0) * night
    np.testing.assert_array_equal(got["m1h"].to_numpy(), w["m1h"].to_numpy() * fac)
    np.testing.assert_array_equal(got["m10h"].to_numpy(), w["m10h"].to_numpy() * np.sqrt(fac))
    np.testing.assert_array_equal(got["m100h"].to_numpy(), w["m100h"].to_numpy())
    assert got["m1h"].max() > 5.0 * 1.59 and got["m1h"].min() < 5.0 * 1.01


def test_single_call_knobs_do_not_segment(grass):
    off = prun(grass)
    o = prun(grass, persistence=dict(waf=0.6))
    assert o["segments"] is None and np.all(o["rasters"]["waf"] == np.float32(0.6))
    assert burned(o) != burned(off)
    wet = prun(grass, persistence=dict(night_moisture=1.8))
    assert wet["segments"] is None and burned(wet) < burned(off)


def test_segmented_runner_restart_loss(grass):
    """Chaining 12-h segments with every factor 1 loses the sub-cell progress at each restart: measured, bounded."""
    off = prun(grass)
    on = prun(grass, persistence=dict(age_ros=[1.0]))
    assert list(on["segments"]["ros_factor"]) == [1.0, 1.0, 1.0]
    assert 0.8 < burned(on) / burned(off) < 1.0
    det = fs.observe(on, "viirs", overpasses="nominal", rng=0, lat=40.0, lon=P_LON)["detections"]   # observe() can view it
    assert len(det) > 0


def test_night_ros_age_ros_stalls_and_burnout(grass):
    ident = prun(grass, hours=36, persistence=dict(age_ros=[1.0]))["segments"]
    slow = prun(grass, hours=36, persistence=dict(night_ros=0.05))["segments"]
    assert list(slow["night"]) == [False, True, False, True]
    assert list(slow["ros_factor"]) == [1.0, 0.05, 1.0, 0.05]
    assert slow["new_cells"][0] == ident["new_cells"][0]
    assert all(slow["new_cells"][k] < 0.5 * ident["new_cells"][k] for k in (1, 3))
    aged = prun(grass, hours=36, persistence=dict(age_ros=[2.0, 0.5]))["segments"]
    assert list(aged["age_days"]) == [0, 0, 1, 1] and list(aged["ros_factor"]) == [2.0, 2.0, 0.5, 0.5]
    assert aged["new_cells"][0] > ident["new_cells"][0]
    first = int(ident["new_cells"][0])
    for p in (dict(p_stall_day=1.0, p_stall_night=1.0), dict(p_burnout=1.0)):
        o = prun(grass, hours=36, persistence=p)
        assert burned(o) == first and list(o["segments"]["new_cells"])[1:] == [0, 0, 0]
    half = dict(p_stall_day=0.5, p_stall_night=0.5)
    a, b = prun(grass, hours=36, persistence=half, rng=5), prun(grass, hours=36, persistence=half, rng=5)
    np.testing.assert_array_equal(a["arrival_time"], b["arrival_time"])
    pd.testing.assert_frame_equal(a["segments"], b["segments"])


def test_burnout_ring_only_in_out_sectors():
    m = np.zeros((31, 31), bool)
    m[12:19, 12:19] = True
    out = np.zeros(4, bool)
    assert not PS.burnout_ring(m, out).any()
    out[0] = True                                                            # north-east quadrant (0-90 deg)
    ring = PS.burnout_ring(m, out)
    rr, cc = np.nonzero(ring)
    assert ring.any() and not (ring & m).any()
    assert np.all(rr <= 15) and np.all(cc >= 15)
    from scipy import ndimage
    full = ndimage.binary_dilation(m, iterations=2) & ~m                    # FireCast's contained_ring, all sectors on
    np.testing.assert_array_equal(PS.burnout_ring(m, np.ones(4, bool)), full)
