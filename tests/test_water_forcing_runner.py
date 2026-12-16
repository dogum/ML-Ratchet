"""Water-forcing exam runner and analysis (experiments/water-forcing/run_arm.py, analysis.py).

Synthetic data only, except the last test, which reads one DEV basin in non-exam years and skips when the water data
root is not on disk.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "experiments" / "water-forcing"
WATER = ROOT / "shared" / "water"
for p in (WATER / "watersim", WATER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"wf_{name}", WF / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ra = _load("run_arm")
an = _load("analysis")


def test_modules_do_not_import_mlratchet():
    for name in ("run_arm.py", "analysis.py", "fetch_nwm_main.py"):
        tree = ast.parse((WF / name).read_text())
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert "mlratchet" not in mods, name


def test_tags():
    assert ra.TAGS[0] == "E" and len(ra.TAGS) == 9
    assert ra.parse_tag("E") == ("E", "refit")
    assert ra.parse_tag("D-PT-refit") == ("D-PT", "refit")
    assert ra.parse_tag("D-lvl-frozen") == ("D-lvl", "frozen")
    for bad in ("X-refit", "D-PT", "E-refit", "D-PT-other"):
        with pytest.raises(ValueError):
            ra.parse_tag(bad)
    assert set(an.FORCING_TAGS) == set(ra.TAGS[1:])
    # the frozen mapping (PREREG section 3)
    assert ra.ARMS["D-PT"] == {"source": "daymet", "swap": "PT"}
    assert ra.ARMS["N-PT"] == {"source": "nldas", "swap": "PT"}
    assert ra.ARMS["D-all"] == {"source": "daymet", "swap": "all"}
    assert ra.ARMS["D-lvl"] == {"source": "daymet", "swap": "PT", "level": True}
    assert ra.LVL_WIN == ("1999-10-01", "2008-09-30") and ra.CAMELS_END == "2014-12-31"


def test_clamp_and_level():
    assert ra.clamp_end("2023-12-30") == "2014-12-31"
    assert ra.clamp_end("1999-10-01") == "1999-10-01"
    assert ra.clamp_end(None) is None
    e, d = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])
    assert ra.level_factor(e, d) == pytest.approx(1.0)
    assert ra.level_factor(e, d / 2) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        ra.level_factor(e, np.array([1.0, np.nan, 1.0]))
    with pytest.raises(ValueError):
        ra.level_factor(e, d[:2])
    f = pd.DataFrame({"P": np.array([1.0, 2.0], np.float32), "T_mean": [3.0, 4.0]})
    g = ra.leveled(f, 1.5)
    assert g.P.dtype == np.float32 and np.allclose(g.P, [1.5, 3.0]) and (g.T_mean == f.T_mean).all()
    assert np.allclose(f.P, [1.0, 2.0])


def _daily(start="1980-01-01", end="2023-12-31"):
    idx = pd.date_range(start, end)
    return pd.DataFrame({"x": np.arange(len(idx), dtype=float), "flag": ["A"] * len(idx)}, index=idx)


def test_dev_remap_keeps_no_exam_value():
    df = _daily()
    out = ra.dev_remap(df)
    main = (df.index >= "1988-10-01") & (df.index <= "1999-09-30")
    recent = df.index >= "2014-10-01"
    exam_vals = set(df.x[main | recent])
    assert not (set(out.x.dropna()) & exam_vals)
    assert out.x[recent].isna().all()
    assert out.loc["1990-05-05", "x"] == df.loc["2002-05-05", "x"]
    assert out.loc["1992-02-29", "x"] == df.loc["2004-02-29", "x"]
    assert (out.x[~main & ~recent] == df.x[~main & ~recent]).all()
    s = ra.dev_remap(df.x.rename("Q_mm"))
    assert isinstance(s, pd.Series) and s.name == "Q_mm" and s.equals(out.x.rename("Q_mm"))


def test_dev_roles():
    ids = [f"camels_{i:08d}" for i in range(52)]
    dev, test, donors = ra.dev_roles(ids[::-1])
    assert dev == sorted(ids) and len(test) == 13 and len(donors) == 39 and not set(test) & set(donors)


def _fake_wd():
    idx = pd.date_range("1980-10-01", "2023-12-31")
    r = np.random.default_rng(1)
    era5 = pd.DataFrame({c: r.uniform(0.5, 3, len(idx)).astype(np.float32) for c in
                         ["P", "T_mean", "T_min", "T_max", "SRAD", "vp", "wind", "PET"]}, index=idx)

    def forcing(basin_id, start=None, end=None, extras=True):
        return era5.loc[start:end]

    return types.SimpleNamespace(forcing=forcing), era5


def test_arm_forcing_provider(monkeypatch):
    from watersim import camels_forcing as cf
    wd, era5 = _fake_wd()
    cam_idx = pd.date_range("1980-01-01", "2014-12-31")
    src = pd.DataFrame({"P": np.full(len(cam_idx), 2.0, np.float32), "T_mean": np.zeros(len(cam_idx))},
                       index=cam_idx)

    def fake(basin_id, start=None, end=None, source="daymet", swap="all", era5=None, extras=False, **kw):
        if end is not None and pd.Timestamp(end) > pd.Timestamp("2014-12-31"):
            raise ValueError("outside the CAMELS record")
        return src.loc[start:end]

    monkeypatch.setattr(cf, "forcing", fake)
    orig = wd.forcing
    with ra.arm_forcing(wd, "E") as p:
        assert p is orig and wd.forcing is orig
    with ra.arm_forcing(wd, "D-PT") as p:
        f = wd.forcing("camels_00000001", "1980-10-01", "2023-12-30")
        assert f.index[-1] == pd.Timestamp("2014-12-31") and (f.P == 2.0).all()
    assert wd.forcing is orig
    with ra.arm_forcing(wd, "D-lvl") as p:
        f = wd.forcing("camels_00000001", "1999-10-01", "2008-09-30")
        k = float(era5.P.loc["1999-10-01":"2008-09-30"].astype(float).mean() / 2.0)
        assert p.k["camels_00000001"] == pytest.approx(k)
        assert f.P.astype(float).mean() == pytest.approx(era5.P.loc["1999-10-01":"2008-09-30"].astype(float).mean(),
                                                         rel=1e-6)
        assert f.P.dtype == np.float32
    assert wd.forcing is orig
    with ra.arm_forcing(wd, "E", dev=True):
        f = wd.forcing("camels_00000001", "1989-10-01", "1989-10-05")
        assert np.allclose(f.P, era5.P.loc["2001-10-01":"2001-10-05"])
    assert wd.forcing is orig


def test_classes():
    c = an.classify
    assert c(-0.1, [-0.2, -0.05], [-0.05, 0.02], [0.02, 0.15]) == "forcing"
    assert c(-0.1, [-0.2, -0.05], [0.01, 0.1], [0.05, 0.2]) == "forcing"
    assert c(-0.1, [-0.2, -0.05], [-0.1, -0.01], [0.01, 0.08]) == "partly forcing"
    assert c(-0.1, [-0.2, -0.05], [-0.15, -0.05], [-0.02, 0.04]) == "method"
    assert c(-0.1, [-0.2, -0.05], [-0.15, -0.05], [-0.02, 0.05]) == "inconclusive"   # upper end = 0.5 |G_E|
    assert c(-0.1, [-0.2, -0.05], [-0.15, 0.01], [-0.02, 0.04]) == "inconclusive"    # no longer a loss, delta ~ 0
    assert c(-0.1, [-0.2, -0.05], [-0.3, -0.1], [-0.1, -0.01]) == "widened"
    assert c(-0.1, [-0.2, 0.01], [-0.3, -0.1], [-0.1, -0.01]) == "n/a"
    assert an.verdict([0.1, 0.2]) == "win" and an.verdict([-0.2, -0.1]) == "loss" and an.verdict([-0.1, 0.1]) == "tie"
    assert an.flag("tie", "loss") == "new loss" and an.flag("tie", "win") == "new win" and an.flag("tie", "tie") == ""


def test_headline():
    rows = ["a", "b", "c", "d"]
    h = an.headline({"a": ("forcing", 1.0), "b": ("partly forcing", 0.6), "c": ("method", 0.1),
                     "d": ("inconclusive", 0.2)}, rows)
    assert h["headline"] == "mostly forcing" and h["forcing_rows"] == ["a", "b"]
    h = an.headline({"a": ("forcing", 1.0), "b": ("partly forcing", 0.4), "c": ("method", 0.1),
                     "d": ("widened", -0.2)}, rows)
    assert h["headline"] == "mostly method" and h["method_rows"] == ["c", "d"]
    h = an.headline({"a": ("forcing", 1.0), "b": ("inconclusive", 0.4), "c": ("method", 0.1),
                     "d": ("n/a", None)}, rows)
    assert h["headline"] == "mixed"
    h = an.headline({"a": ("forcing", 1.0), "b": ("method", 0.0)}, ["a", "b"])
    assert h["both_rules_met"] and h["headline"] == "mostly forcing"


def test_rows_match_prereg():
    R = an.rows()
    fc = [r for r in R if r["model"] == "FlowCast"]
    bd = [r for r in R if r["model"] == "BasinDetective"]
    assert len(fc) == 16 and len(bd) == 29
    binding = {r["id"]: r["binding"] for r in R if r["binding"]}
    assert binding == {"F1": "nn_k12", "F2": "nwm", "F3": "nn_k12", "F4": "nn_k12", "F5": "nn_k12",
                       "F6": "cal_median", "F7": "nn_dev", "F15": "nwm", "F16": "nwm",
                       "B2": "GR4J model-implied", "B7": "Budyko-Fu"}
    for r in R:
        assert (r["verdict"] == "loss") == bool(r["binding"]), r["id"]
        if r["binding"]:
            assert r["binding"] in [k for k, _, _ in r["baselines"]]


def test_constants_match_basindetective():
    common = (ROOT / "models" / "basindetective" / "training" / "common.py").read_text()
    assert float(re.search(r"^EPSQ = ([0-9.e-]+)", common, re.M).group(1)) == an.EPSQ
    assert ast.literal_eval(re.search(r"^DELTA_T = (\[.*?\])", common, re.M).group(1)) == an.DELTA_T
    rescore = (ROOT / "models" / "basindetective" / "training" / "rescore.py").read_text()
    lvl = re.search(r"^LEVEL = (\{.*?\})", rescore, re.M | re.S).group(1)
    assert ast.literal_eval(lvl) == an.LEVEL
    assert ast.literal_eval(re.search(r"^LOGT = (\{.*?\})", rescore, re.M).group(1)) == an.LOGT


def test_resample_statistics():
    from scipy.stats import spearmanr
    r = np.random.default_rng(0)
    n = 40
    x, y = r.normal(size=n), r.normal(size=n)
    yb = (r.uniform(size=n) > 0.7).astype(float)
    ix = r.integers(0, n, (5, n))
    rho = an.stat_rows("rho", x, y, ix)
    for k in range(5):
        assert rho[k] == pytest.approx(spearmanr(x[ix[k]], y[ix[k]]).statistic, abs=1e-12)
    auc = an.stat_rows("auc", x, yb, ix)
    for k in range(5):
        pos, neg = x[ix[k]][yb[ix[k]] > 0.5], x[ix[k]][yb[ix[k]] <= 0.5]
        ref = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
        assert auc[k] == pytest.approx(ref, abs=1e-12)
    assert np.allclose(an.stat_rows("auc", None, yb, ix), 0.5)
    assert np.allclose(an.stat_rows("mae", x, y, ix), np.median(np.abs(x[ix] - y[ix]), axis=1))
    assert np.allclose(an.stat_rows("medabs", x, None, ix), np.median(np.abs(x[ix]), axis=1))


def _tagdata(model, base, method="nn_k12", col="fhv"):
    ids = [f"camels_{i:08d}" for i in range(len(model))]
    fc = pd.DataFrame({col: model}, index=pd.Index(ids, name="basin"))
    bl = pd.DataFrame({"basin": ids, "method": method, col: base})
    return {"fc": fc, "bl": bl}


def test_pair_orientation_and_paired_draws():
    r = np.random.default_rng(3)
    n = 60
    base = r.normal(-20, 10, n)
    mE = base - 15 + r.normal(0, 3, n)              # |FHV| bigger than the baseline's: a loss
    mX = base - 5 + r.normal(0, 3, n)               # closer under X
    row = dict(id="T", kind="fc", col="fhv", stat="medabs", sign=-1, baselines=[("nn_k12", "U-k12", "I")])
    a = pd.DataFrame(index=[f"camels_{i:08d}" for i in range(n)])
    p = an.pair(row, "nn_k12", _tagdata(mE, base), _tagdata(mX, base), a, None)
    assert p["n"] == n and p["G_E"][0] < 0 and p["G_E"][2] < 0
    assert p["delta"][0] == pytest.approx(p["own"][0])          # (I) baseline: delta is the model's own change
    assert p["delta"][1] == pytest.approx(p["own"][1]) and p["delta"][2] == pytest.approx(p["own"][2])
    assert p["delta"][0] > 0 and p["class"] in ("forcing", "partly forcing")
    same = an.pair(row, "nn_k12", _tagdata(mE, base), _tagdata(mE, base), a, None)
    assert same["delta"][1:] == [0.0, 0.0] and same["class"] == "method"
    mX2 = mX.copy()
    mX2[0] = np.nan                                  # a basin missing under X leaves both arms
    p2 = an.pair(row, "nn_k12", _tagdata(mE, base), _tagdata(mX2, base), a, None)
    assert p2["n"] == n - 1


def test_runner_on_a_dev_basin_if_data_present():
    """D-lvl on one dev basin in the non-exam level window: P's mean equals ERA5-Land's."""
    import json
    root = WATER / "data"
    if not (root / "raw" / "camels_forcing" / "daymet").exists() or not (root / "proc" / "caravan" / "camels").exists():
        pytest.skip("water data root not on disk")
    import waterdata as wd
    b = sorted(json.load(open(root / "proc" / "splits.json"))["camels_us"]["dev"])[0]
    with ra.arm_forcing(wd, "D-lvl") as p:
        f = wd.forcing(b, *ra.LVL_WIN)
        assert p.k[b] > 0
    e = wd.forcing(b, *ra.LVL_WIN)
    assert f.P.astype(float).mean() == pytest.approx(e.P.astype(float).mean(), rel=1e-5)
    assert np.isfinite(f[["P", "T_mean", "PET"]].to_numpy(float)).all()
