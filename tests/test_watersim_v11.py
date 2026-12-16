"""WaterSim 1.1: the Phase 2 models' physics, upstreamed behind opt-in flags (shared/water/HANDOFF.md section 4).

Two kinds of test:
- flags off is v1.0: the default calls give the numbers WaterSim 1.0 gave (fingerprints taken from the v1.0 code);
- each flag reproduces the model wrapper it replaces, on synthetic inputs (generated basins and stochastic weather,
  no real data). The wrappers are the models' own training code, read from models/*/training/ and executed
  verbatim (single functions, or a slice of a function between two marker lines); nothing in models/ is imported as
  a package, written or changed. BasinDetective's training code needs numba, so its pieces are executed from source.
"""
from __future__ import annotations

import ast
import json
import math
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WATER = ROOT / "shared" / "water"
MODELS = ROOT / "models"
for p in (WATER / "watersim", WATER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
pd = pytest.importorskip("pandas")

import watersim as ws  # noqa: E402
from watersim import noise, phase2, realdata, reservoir_task  # noqa: E402
from watersim import generator as gen  # noqa: E402

FC = MODELS / "flowcast" / "training"
SS = MODELS / "snowsense" / "training"
BD = MODELS / "basindetective" / "training"
RP = MODELS / "reservoirpilot" / "training"


# ------------------------------------------------------------------------------------------------ helpers
def _defs(path: Path, names, **ns):
    """Execute the named top-level functions / assignments of a model file in a fresh namespace (verbatim source)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    g = {"np": np, "pd": pd, "math": math, "json": json, "__name__": "wrapper_" + path.stem, **ns}
    found = set()
    for node in tree.body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), g)
            found.add(name)
    assert found == set(names), set(names) - found
    return g


def _slice(path: Path, first: str, stop: str) -> str:
    """Lines of a model file from the line `first` up to (not including) the line `stop`, dedented."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = [k for k, s in enumerate(lines) if s.strip() == first]
    assert len(i) == 1, first
    j = next(k for k in range(i[0] + 1, len(lines)) if lines[k].strip() == stop)
    return textwrap.dedent("\n".join(lines[i[0]:j]))


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _eq_frames(a, b):
    assert list(a.columns) == list(b.columns) and a.index.equals(b.index)
    for c in a.columns:
        np.testing.assert_array_equal(a[c].values, b[c].values, err_msg=c)


def _fake_waterdata(n_dev=2):
    """A stand-in for WaterData: two 'dev' basins with generated attributes and 1951-2023 stochastic weather."""
    specs = ws.generate_basins(n_dev, rng=21, regulation=False)
    for i, s in enumerate(specs):
        s["id"] = f"fake_{i}"
    frames = {s["id"]: ws.generate_weather(s, "1951-01-01", "2023-12-30", rng=30 + i) for i, s in enumerate(specs)}
    by_id = {s["id"]: s for s in specs}
    return types.SimpleNamespace(
        basins=lambda region="camels", split=None: list(by_id),
        spec=lambda b: dict(by_id[b]),
        forcing=lambda b, start=None, end=None, extras=True: frames[b].loc[start:end],
        forcing_meta=lambda b: {"lat": by_id[b]["lat"], "lon": by_id[b]["lon"]})


# ------------------------------------------------------------------------------------------------ flags off
def test_flags_off_is_v1_0():
    """With no flag used every result is WaterSim 1.0's. The numbers were taken from the v1.0 code (git a56416f)
    before any 1.1 edit; a full bitwise comparison of 180 default outputs (all models, snow routines, routings,
    reservoirs, noise, random_forcing) is recorded in docs/water-platform.md (11 Dec 2026)."""
    assert ws.PHYSICS_VERSION == "1.0" and ws.__version__ == "1.1.0"
    specs = ws.generate_basins(5, rng=11)
    tot = sum(v for s in specs for d in s["params"].values() for v in d.values())
    assert tot == pytest.approx(11810.04649521726, rel=1e-10)
    spec = ws.generate_basins(1, rng=3, regulation=False)[0]
    f = ws.generate_weather(spec, "2000-01-01", "2002-12-31", rng=4)
    o = ws.simulate(spec, f, "2001-01-01", model="hbv", snow="energy_balance", routing="uh", rng=5, obs_noise=True,
                    labels=False)
    assert float(o["ts"]["Q"].sum()) == pytest.approx(0.6344664410043165, rel=1e-10)
    assert float(np.nansum(o["ts"]["Q_obs"])) == pytest.approx(0.508, rel=1e-10)
    assert float(noise.forcing_error(f, 6)["P"].sum()) == pytest.approx(1179.403652035194, rel=1e-10)
    # the default arguments of every new switch are v1.0
    for s in specs[:2]:
        for m in ("hbv", "gr4j", "sacsma", "vic_lite"):
            a = ws.params_from_attributes(s, m, "degree_day", s["latent"], np.random.default_rng(1))
            b = ws.params_from_attributes(s, m, "degree_day", s["latent"], np.random.default_rng(1), shrink=0.5)
            assert a == b
    assert [x["params"] for x in ws.generate_basins(3, rng=5)] == [x["params"] for x in
                                                                   ws.generate_basins(3, rng=5, shrink=0.5)]


def test_random_forcing_default_draws_unchanged(monkeypatch):
    """exact_years=False (the default) keeps v1.0's draws: start dates from the v1.0 code, fake 1951-2023 record."""
    idx = pd.date_range("1951-01-01", "2023-12-30", freq="D")
    ff = pd.DataFrame({"P": 1.0, "T_mean": 0.0}, index=idx)
    fake = types.SimpleNamespace(basins=lambda region="camels", split=None: ["b0", "b1"],
                                 forcing=lambda b, start=None, end=None, extras=True: ff.loc[start:end],
                                 forcing_meta=lambda b: {})
    monkeypatch.setattr(realdata, "_wd", lambda: fake)
    starts = [realdata.random_forcing(s, years=9)[2]["start"] for s in range(8)]
    assert starts == ["1969-04-26", "2002-10-27", "1958-07-10", "1953-06-18", "1978-02-12", "1974-02-23",
                      "1966-06-23", "2003-07-03"]


# ------------------------------------------------------------------------------------------------ 1. water yield
def test_water_yield_prior_reproduces_flowcast():
    """phase2.water_yield_multiplier(prior='flowcast' or 'v1.1') = FlowCast simbank.p_multiplier with phys/p1.json."""
    g = _defs(FC / "src" / "simbank.py", ["p_multiplier"])
    p1 = _json(FC / "phys" / "p1.json")
    u = p1["undercatch"]
    w = phase2.WATER_YIELD["v1.1"]
    assert {k: w[k] for k in u} == u and phase2.WATER_YIELD["flowcast"] is w
    for ver in ("p3", "p4"):                                   # later FlowCast versions keep the same prior
        assert _json(FC / "phys" / f"{ver}.json")["undercatch"] == u
    assert g["p_multiplier"](_json(FC / "phys" / "p0.json"), {}, {}, None) == 1.0      # v1.0: no multiplier
    r = np.random.default_rng(0)
    for k in range(200):
        e, fs, pm = float(r.uniform(10, 3500)), float(r.uniform(0, 0.7)), float(r.uniform(0.3, 9))
        a = g["p_multiplier"](p1, {"elev_mean_m": e}, {"frac_snow": fs, "p_mean": pm}, np.random.default_rng(k))
        b = phase2.water_yield_multiplier(e, fs, pm, np.random.default_rng(k), prior="v1.1")
        assert a == b, (k, a, b)
    # the median (rng None) is exp of the regression; the clip holds
    assert phase2.water_yield_multiplier(0.0, 0.0, 3.0) == pytest.approx(math.exp(-0.088))
    assert phase2.water_yield_multiplier(3500, 0.7, 20.0) == 2.5 and phase2.water_yield_multiplier(10, 0, 0.1) == 0.4


def test_water_yield_prior_basindetective_form():
    """BasinDetective's form: log m ~ N(mu0 + mu_snow frac_snow, sd) with pbias_v2.json; the same single draw."""
    pb = _json(BD / "pbias_v2.json")
    w = phase2.WATER_YIELD["basindetective"]
    assert (w["mu0"], w["mu_snow"], w["sd"]) == (pb["mu0"], pb["mu_snow"], pb["sd"])
    for k in range(50):
        fsn = k / 70
        rng = np.random.default_rng(k)
        mu = pb['mu0'] + pb['mu_snow'] * fsn                     # simbank.one_basin, verbatim
        m = float(np.exp(rng.normal(mu, pb['sd'])))
        assert phase2.water_yield_multiplier(None, fsn, None, np.random.default_rng(k), "basindetective") == m


# ------------------------------------------------------------------------------------------------ 2. gauge noise
@pytest.fixture(scope="module")
def flows():
    spec = ws.generate_basins(1, rng=3, prior="default", regulation=False)[0]
    spec = dict(spec, p_mean=4.0, climate=dict(spec["climate"], P_mean=4.0))
    f = ws.generate_weather(spec, "2000-01-01", "2003-12-31", rng=8)
    out = ws.simulate(spec, f, "2001-01-01", model="gr4j", snow="degree_day", routing="uh", labels=False)
    return spec, f, out


def test_gauge_noise_reproduces_basindetective(flows):
    """noise.gauge_obs / round_sig = BasinDetective calib_gauge.gauge / round_sig; GAUGE_DEV = gauge_v2.json."""
    g = _defs(BD / "calib_gauge.py", ["CFS", "round_sig", "gauge"], ws=ws)
    assert noise.GAUGE_DEV == _json(BD / "gauge_v2.json") and noise.CFS == g["CFS"]
    spec, f, out = flows
    q = out["ts"]["Q"].values
    area = float(out["spec"]["area_km2"])
    for k, (rho, cv, sig, gf) in enumerate([(0.999, 0.02, 3, 0.0), (0.9, 0.08, None, 0.02), (0.99, 0.04, 3, 0.03),
                                            (0.999, 0.0, 2, 0.0)]):
        a = g["gauge"](q, np.random.default_rng(k), area, rho, cv, sig, gf)
        b = noise.gauge_obs(q, np.random.default_rng(k), area, rho, cv, sig, gf)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(g["round_sig"](q * (k + 1), area * 3, sig),
                                      noise.round_sig(q * (k + 1), area * 3, sig))
    # BasinDetective v2+ draws the gauge with the dev fit: gauge(Q, rng, area, rho, cv, sig, gf)
    gp = _json(BD / "gauge_v2.json")
    a = g["gauge"](q, np.random.default_rng(9), area, gp['rho'], gp['cv'], gp['sig'], 0.0)
    np.testing.assert_array_equal(a, noise.gauge_obs(q, np.random.default_rng(9), area))


def test_simulate_obs_noise_dev(flows):
    """simulate(obs_noise='dev') adds Q_obs = gauge_obs(Q, rng, area). The dev gauge error is smooth from day to
    day (rho 0.999, cv 0.02), where the v1.0 default jitters every day (rho 0.9, cv 0.08)."""
    spec, f, _ = flows
    kw = dict(model="gr4j", snow="degree_day", routing="uh", labels=False)
    dev = ws.simulate(spec, f, "2001-01-01", rng=4, obs_noise="dev", **kw)
    v10 = ws.simulate(spec, f, "2001-01-01", rng=4, obs_noise=True, **kw)
    q = dev["ts"]["Q"].values
    np.testing.assert_array_equal(q, v10["ts"]["Q"].values)                    # the physics is untouched
    np.testing.assert_array_equal(dev["ts"]["Q_obs"].values,
                                  noise.gauge_obs(q, np.random.default_rng(4), float(dev["spec"]["area_km2"])))

    def jitter(x):                                   # sd of the day-to-day change of the log gauge error
        ok = q > 0.05
        return float(np.std(np.diff(np.log(x[ok] / q[ok]))))
    assert jitter(dev["ts"]["Q_obs"].values) < 0.5 * jitter(v10["ts"]["Q_obs"].values)


def test_forcing_error_reproduces_flowcast(flows):
    """noise.forcing_error_dev = FlowCast simbank's input noise with phys/p3.json (forcing_error, then jitter_p)."""
    g = _defs(FC / "src" / "calib_noise.py", ["jitter_p"])
    p3 = _json(FC / "phys" / "p3.json")
    assert noise.FORCING_ERROR_DEV == p3["forcing_error"] and noise.P_JITTER_DEV == p3["p_jitter"]
    _, f, _ = flows
    code = _slice(FC / "src" / "simbank.py", "fe = phys.get('forcing_error', {})", "F = forcing_array(dfn)")
    for k in range(3):
        ns = {"phys": p3, "df": f, "rng": np.random.default_rng(k), "noise": noise, "jitter_p": g["jitter_p"]}
        exec(code, ns)
        _eq_frames(ns["dfn"], noise.forcing_error_dev(f.iloc[365:], np.random.default_rng(k)))
        j1 = g["jitter_p"](f, np.random.default_rng(k), 0.3)
        j2 = noise.jitter_p(f, np.random.default_rng(k), 0.3)
        _eq_frames(j1, j2)
        assert j2["P"].sum() == pytest.approx(f["P"].sum(), rel=1e-12)          # timing error only: mass kept
    assert noise.jitter_p(f, 0, 0.0) is f


# ------------------------------------------------------------------------------------- 3. forcing drift and truth
@pytest.mark.parametrize("phys", ["v1", "v2", "v3", "v4", "v3s", "v4s"])
def test_forcing_truth_reproduces_basindetective(phys, tmp_path, monkeypatch):
    """phase2.forcing_truth = BasinDetective's TRUE forcing (simbank.one_basin, from `pb = pbias_params()` to the
    temperature offset), every physics version: water yield, daily P error, snowfall undercatch, year-to-year P
    error (v4: sd 0.101), decadal drift (v3: N(0.029, 0.038) per 9.5 years; v3s/v4s: mean 0), T offset."""
    (tmp_path / "models").mkdir()
    for k in ("pbias_v2.json", "drift_v3.json", "annual_v4.json"):
        (tmp_path / "models" / k).write_bytes((BD / k).read_bytes())
    sym = phys in ("v3s", "v4s")
    g = _defs(BD / "simbank.py", ["pbias_params", "annual_sd", "drift_params"], PHYS=phys[:-1] if sym else phys,
              SYM=sym, D=str(tmp_path))
    feats = types.ModuleType("features")
    feats.__dict__.update(_defs(BD / "features.py", ["water_year"]))
    monkeypatch.setitem(sys.modules, "features", feats)
    code = _slice(BD / "simbank.py", "pb = pbias_params()", "model = MODELS[int(rng.integers(4))]")
    spec = ws.generate_basins(1, rng=12, regulation=False)[0]
    spec = dict(spec, elev_mean_m=1800.0)                     # some snow, so the undercatch term matters
    df = ws.generate_weather(spec, "1960-10-01", "1980-09-30", rng=13)
    tgt_mask = df.index < pd.Timestamp("1970-10-01")
    for k in range(3):
        seen = df.copy()
        ns = {**g, "rng": np.random.default_rng([k, 7]), "seen": seen, "df": df, "tgt_mask": tgt_mask}
        exec(code, ns)
        p_prior = phase2.P_TRUTH_V1 if phys == "v1" else "basindetective"
        asd = phase2.ANNUAL_SD_DEV if phys.startswith("v4") else 0.0
        dr = phase2.drift_params(symmetric=sym) if phys[:2] in ("v3", "v4") else None
        true, info = phase2.forcing_truth(seen, np.random.default_rng([k, 7]), target_mask=tgt_mask,
                                          p_prior=p_prior, annual_sd=asd, drift=dr)
        _eq_frames(ns["true"], true)
        assert (info["m"], info["delta"], info["dT"]) == (ns["m"], ns["delta"], ns["dT"])
        _eq_frames(seen, df)                                    # the seen forcing is not changed
    # the dev numbers are BasinDetective's knobs
    assert phase2.drift_params() == _json(BD / "drift_v3.json")
    assert phase2.drift_params(symmetric=True) == dict(_json(BD / "drift_v3.json"), mu=0.0)
    assert phase2.ANNUAL_SD_DEV == _json(BD / "annual_v4.json")["sd"]
    d19 = phase2.drift_params(19.0)
    assert (d19["mu"], d19["sd"]) == (_json(BD / "calib_drift.json")["summary"]["dev_median_delta_19y"],
                                      _json(BD / "calib_drift.json")["summary"]["dev_robust_sd_19y"])


# ------------------------------------------------------------------------------------------------ 4. point snow
def test_point_snow_defaults_match_snowsense():
    """point_snow_params: per-station medians = SnowSense devtuned_params.json; prior means from prior_p4.json."""
    dt = _json(SS / "devtuned_params.json")
    assert phase2.point_snow_params("energy_balance") == dt["energy_balance"]
    assert phase2.point_snow_params("degree_day") == dt["degree_day"]
    pm = phase2.point_snow_params("energy_balance", "prior_mean")
    sm = phase2.point_snow_params("energy_balance", "station_median")
    assert (round(pm["TURB"], 2), round(pm["ALB_DECAY"], 1)) == (0.17, 2.4)      # backlog: prior means
    assert (round(sm["TURB"], 2), round(sm["ALB_DECAY"], 1)) == (0.20, 1.4)      # backlog: per-station medians
    assert round(phase2.point_snow_params("degree_day", "prior_mean")["TT"], 1) == 1.0   # degree-day TT +1 C
    assert phase2.point_snow_params("degree_day", "prior_mean") == pytest.approx(dt["degree_day"], rel=1e-15)
    with pytest.raises(ValueError):
        phase2.point_snow_params("energy_balance", "median")


@pytest.mark.parametrize("ver", ["p3", "p4"])
def test_point_snow_prior_reproduces_snowsense(ver):
    """draw_point_snow_params = SnowSense simbank.draw_params_fitted (prior_p3: inflate 1.3, prior_p4: 1.0)."""
    prior = _json(SS / f"prior_{ver}.json")
    g = _defs(SS / "simbank.py", ["draw_params_fitted"], _PRIOR=prior, os=__import__("os"), ROOT="", PHYS=ver)
    infl = prior["energy_balance"]["inflate"]
    for snow in ("degree_day", "energy_balance"):
        for k in range(25):
            a = g["draw_params_fitted"](np.random.default_rng(k), snow)
            b = phase2.draw_point_snow_params(np.random.default_rng(k), snow,
                                              inflate=None if ver == "p4" else infl)
            assert a == b, (snow, k)


def test_point_snow_raises_peaks():
    """On a synthetic cold site the dev point defaults give a larger energy-balance peak than WaterSim's basin
    defaults (the dev finding: default peaks about 20 % low at SNOTEL points)."""
    site = {"id": "pt", "area_km2": 1.0, "lat": 44.0, "lon": -110.0, "elev_mean_m": 2600.0}
    clim = {"T_ann": 1.0, "T_amp": 9.0, "P_mean": 3.0}
    f = ws.generate_weather({**site, "climate": clim}, "2000-08-01", "2003-09-30", rng=3)[["P", "T_mean", "T_min", "T_max"]]
    kw = dict(model="none", snow="energy_balance", routing="none", pet="hargreaves", labels=False)
    base = ws.simulate(site, f, "2001-08-01", **kw)["ts"]["SWE"]
    pt = ws.simulate(site, f, "2001-08-01", params=phase2.point_snow_params(), **kw)["ts"]["SWE"]
    assert pt.max() > 1.05 * base.max() > 0


def test_perennial_guard_reproduces_snowsense():
    """keep_snow_windows = SnowSense simbank.build's filter (windows from 1 Aug; SWE on 1 Aug <= 5 mm, all finite)."""
    code = _slice(SS / "simbank.py",
                  "keep = [j for j in range(len(y)) if np.isfinite(y[j]).all() and y[j][0] <= 5.0]",
                  "x, y, i = [x[j] for j in keep], [y[j] for j in keep], [i[j] for j in keep]")
    r = np.random.default_rng(0)
    y = [np.abs(r.normal(0, 400, 427)) for _ in range(40)]
    for j, v in enumerate((0.0, 5.0, 5.0000001, 4.99, 300.0, np.nan)):
        y[j][0] = v
    y[10][200] = np.nan
    y[11][-1] = np.inf
    ns = {"np": np, "y": y}
    exec(code, ns)
    assert np.flatnonzero(phase2.keep_snow_windows(y)).tolist() == ns["keep"]
    assert phase2.keep_snow_windows(np.array(y)).tolist() == phase2.keep_snow_windows(y).tolist()


def test_perennial_snow_flags_growing_packs():
    """perennial_snow flags each 1 Aug with SWE > 5 mm: none at a seasonal site, every year after the first at a
    site cold enough to keep its pack (cold-shifted weather grows perennial packs)."""
    site = {"id": "pt", "area_km2": 1.0, "lat": 46.0, "lon": -110.0, "elev_mean_m": 2000.0}
    kw = dict(model="none", snow="degree_day", routing="none", pet="hargreaves", labels=False)
    flags = {}
    for name, t in (("seasonal", 4.0), ("perennial", -12.0)):
        f = ws.generate_weather({**site, "climate": {"T_ann": t, "T_amp": 9.0, "P_mean": 3.0}}, "1999-10-01",
                                "2004-09-30", rng=5)
        swe = ws.simulate(site, f, "2000-10-01", **kw)["ts"]["SWE"]
        flags[name] = phase2.perennial_snow(swe)
    assert flags["seasonal"].index.tolist() == [2002, 2003, 2004, 2005] and not flags["seasonal"].any()
    assert flags["perennial"].all()
    s = pd.Series([0.0, 7.0, np.nan], index=pd.to_datetime(["2001-08-01", "2002-08-01", "2003-08-01"]))
    assert phase2.perennial_snow(s).to_dict() == {2002: False, 2003: True, 2004: True}


# ------------------------------------------------------------------------------------------------ 5. flashiness
def test_flashiness_priors_reproduce_flowcast():
    """params_from_attributes(shrink=s) = FlowCast calib_flash.extra_correction(params, model, s) (phys/p2, p4:
    shrink_total 1.0); snow parameters and every random draw unchanged; shrink 0.5 is v1.0."""
    rep = _json(WATER / "checks" / "prior_fit.json")["report"]
    g = _defs(FC / "src" / "calib_flash.py", ["extra_correction"], REP=rep, _bounds=gen._bounds)
    assert _json(FC / "phys" / "p2.json")["shrink_total"] == _json(FC / "phys" / "p4.json")["shrink_total"] == 1.0
    shift = gen.prior_shift()
    for m in ("hbv", "gr4j", "sacsma", "vic_lite"):
        assert {k: (r["mode"], r["median_diff"]) for k, r in shift[m].items()} == \
            {k: (r["mode"], r["median_diff"]) for k, r in rep[m].items()}
    specs = ws.generate_basins(6, rng=3)
    for i, s in enumerate(specs):
        for m in ("hbv", "gr4j", "sacsma", "vic_lite"):
            for sh in (0.75, 1.0):
                a = g["extra_correction"](ws.params_from_attributes(s, m, "none", s["latent"],
                                                                    np.random.default_rng(i)), m, sh)
                b = ws.params_from_attributes(s, m, "none", s["latent"], np.random.default_rng(i), shrink=sh)
                assert a == b, (i, m, sh)
                c = ws.params_from_attributes(s, m, "degree_day", s["latent"], np.random.default_rng(i), shrink=sh)
                d = ws.params_from_attributes(s, m, "degree_day", s["latent"], np.random.default_rng(i))
                assert {k: c[k] for k in ("TT", "CFMAX", "SFCF")} == {k: d[k] for k in ("TT", "CFMAX", "SFCF")}
    full, half = ws.generate_basins(6, rng=3, shrink=1.0), ws.generate_basins(6, rng=3)
    for a, b in zip(full, half):
        assert {k: v for k, v in a.items() if k != "params"} == {k: v for k, v in b.items() if k != "params"}
        for grp in ("snow_dd", "snow_eb", "routing"):
            assert a["params"][grp] == b["params"][grp]
        for m in ("hbv", "gr4j", "sacsma", "vic_lite"):
            assert a["params"][m] == g["extra_correction"](b["params"][m], m, 1.0)


def test_full_shift_is_flashier():
    """The full dev shift makes generated hydrographs flashier (FlowCast: Richards-Baker 0.62x -> 1.00x observed)."""
    rb = {0.5: [], 1.0: []}
    for s in ws.generate_basins(2, rng=40, regulation=False):
        s = dict(s, irrigation_frac=0.0)
        f = ws.generate_weather(s, "2000-01-01", "2001-12-31", rng=41)
        for m in ("hbv", "gr4j", "sacsma", "vic_lite"):
            for sh in rb:
                prm = ws.params_from_attributes(s, m, "none", s["latent"], np.random.default_rng(2), shrink=sh)
                q = ws.simulate(s, f, "2000-07-01", model=m, snow="degree_day", params=prm, routing="none",
                                labels=False)["ts"]["Q"].values
                rb[sh].append(np.abs(np.diff(q)).sum() / max(q[1:].sum(), 1e-9))
    assert np.median(np.log(np.array(rb[1.0]) / np.array(rb[0.5]))) > 0


# ------------------------------------------------------------------------------------------------ 6. reservoir tasks
@pytest.fixture(scope="module")
def rp_gen():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rbr_v11_test", WATER / "data" / "scripts" / "run_baselines_reservoir.py")
    rbr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rbr)
    g = _defs(RP / "gen.py", ["MODELS", "SNOWS", "NYEARS", "smooth", "make_inflow", "upstream_regulation", "operator",
                              "backcalc_noise", "make_task", "task_stats"], ws=ws, K=0.0864, doy_curve=rbr.doy_curve)
    return g, rbr


def _fake_inflow(rng, **kw):
    """Deterministic stand-in for 20 years of WaterSim inflow: seasonal lognormal flow drawn from rng."""
    dates = pd.date_range("1961-01-01", periods=int(20 * 365.25), freq="D")
    doy = dates.dayofyear.values
    q = 30 * (1 + 0.8 * np.cos(2 * np.pi * (doy - float(rng.uniform(0, 365))) / 365.25)) * np.exp(
        rng.normal(0, 0.5, len(dates)))
    return q, dates, {"prior": "fake", "smooth_k": 0.0}


def _eq_task(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], pd.DatetimeIndex):
            assert a[k].equals(b[k]), k
        elif isinstance(a[k], np.ndarray):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            assert a[k] == b[k], k


@pytest.mark.parametrize("gname", ["g1", "g2", "g3", "g4"])
def test_reservoir_task_generator_reproduces_reservoirpilot(gname, rp_gen, monkeypatch):
    """reservoir_task.make_task = ReservoirPilot gen.make_task for every generator version (operator, demand and Qmax
    from the operator, back-calculated inflow noise, upstream regulation, spikes, the non-stationary decade factor),
    with the same 20-year inflow; task_stats and doy_curve too."""
    g, rbr = rp_gen
    monkeypatch.setitem(g, "make_inflow", _fake_inflow)
    monkeypatch.setattr(reservoir_task, "make_inflow", _fake_inflow)
    for k in range(4):
        eval_len = None if k % 2 else 1500 + 300 * k
        a = g["make_task"](np.random.default_rng([k, 3]), gname, eval_len=eval_len)
        b = reservoir_task.make_task(np.random.default_rng([k, 3]), gname, eval_len=eval_len)
        _eq_task(a, b)
        sa, sb = g["task_stats"](a), reservoir_task.task_stats(b)
        assert sa.keys() == sb.keys() and all(sa[x] == sb[x] or (np.isnan(sa[x]) and np.isnan(sb[x])) for x in sa)
    s = pd.Series(np.random.default_rng(1).gamma(2, 5, 3000), index=pd.date_range("1990-01-01", periods=3000))
    np.testing.assert_array_equal(rbr.doy_curve(s).values, reservoir_task.doy_curve(s).values)


def test_reservoir_task_inflow_reproduces_reservoirpilot(rp_gen, monkeypatch):
    """reservoir_task.make_inflow = ReservoirPilot gen.make_inflow on both branches: the stochastic-weather prior and
    the 'camels' prior with real forcing (here a stand-in WaterData: two generated 'dev' basins with 1951-2023
    weather). window_fix=True draws the forcing window with random_forcing(exact_years=True)."""
    g, _ = rp_gen
    fake = _fake_waterdata()
    monkeypatch.setattr(realdata, "_wd", lambda: fake)
    seen = set()
    for k in range(8):
        if len(seen) == 2:
            break
        branch = "camels" if np.random.default_rng([k, 5]).random() < 0.5 else "default"
        if branch in seen:
            continue
        seen.add(branch)
        qa, da, ia = g["make_inflow"](np.random.default_rng([k, 5]))
        qb, db, ib = reservoir_task.make_inflow(np.random.default_rng([k, 5]))
        np.testing.assert_array_equal(qa, qb)
        assert da.equals(db) and ia == ib and ib["prior"] == branch
        if branch == "camels":
            qc, dc, ic = reservoir_task.make_inflow(np.random.default_rng([k, 5]), window_fix=True)
            assert ic["prior"] == "camels" and len(qc) == len(qb) and np.isfinite(qc).all()
    assert seen == {"camels", "default"}


# ------------------------------------------------------------------------------------------------ 7. window fix
def test_random_forcing_window_fix(monkeypatch):
    """v1.0 sizes windows with span x 365 days, so a long draw can end a few days inside an exam period (the guard
    raises PermissionError; ReservoirPilot redraws). exact_years=True never does, and every draw is exactly `span`
    calendar years inside one free window."""
    idx = pd.date_range("1951-01-01", "2023-12-30", freq="D")
    ff = pd.DataFrame({"P": 1.0, "T_mean": 0.0}, index=idx)
    fake = types.SimpleNamespace(basins=lambda region="camels", split=None: ["b0"],
                                 forcing=lambda b, start=None, end=None, extras=True: ff.loc[start:end],
                                 forcing_meta=lambda b: {})
    monkeypatch.setattr(realdata, "_wd", lambda: fake)
    free = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in realdata.free_windows()]
    n_old = 0
    for years, n in ((37, 150), (15, 60), (9, 60)):
        span = years + 1
        for seed in range(n):
            try:
                realdata.random_forcing(seed, years=years)
            except PermissionError:
                n_old += 1
            df, meta, info = realdata.random_forcing(seed, years=years, exact_years=True)
            s0, s1 = pd.Timestamp(info["start"]), pd.Timestamp(info["end"])
            assert s1 == s0 + pd.DateOffset(years=span) - pd.Timedelta(days=1)
            assert any(a <= s0 and s1 <= b for a, b in free), info
            assert len(df) == (s1 - s0).days + 1
    assert n_old > 0                      # the v1.0 arithmetic does overshoot (about 3 % of 38-year draws)
    with pytest.raises(ValueError, match="no non-exam window"):
        realdata.random_forcing(0, years=39, exact_years=True)


def test_flags_table_lists_every_piece():
    pieces = [f[0] for f in phase2.FLAGS]
    for p in ("water-yield", "gauge", "forcing error", "drift", "point-snow", "perennial", "flashiness",
              "reservoir-task", "window fix"):
        assert any(p in x for x in pieces), p
