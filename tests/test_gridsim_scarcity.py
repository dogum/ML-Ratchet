"""GridSim physics 1.5 (opt-in, 12 Dec 2026): scarcity pricing in dispatch, an ORDC price adder.

Under 1.4 GridSim's ERCOT dispatch never prices above $1,000/MWh on the dev years (maximum $276 in 2019, $321 in 2021),
against 35 real day-ahead hours in 2019 and 3 in 2021 without Winter Storm Uri. Physics 1.5 adds ERCOT's operating
reserve demand curve to the solved prices: price = energy price + max(VOLL - energy price, 0) x LOLP(R - X), from each
hour's dispatched reserve R, with mu and sigma fitted on the dev years 2019 and 2021 only
(shared/grid/checks/fit_scarcity.py). Quantities do not move; the default (1.1) must not move at all.

Fast tests use synthetic fleets (LP and MILP also through the scipy fallback, without highspy); the ERCOT test skips
when the grid data are absent."""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "shared" / "grid"
sys.path.insert(0, str(GRID / "gridsim"))
sys.path.insert(0, str(GRID))
HAVE_ERCOT = all(p.exists() for p in (GRID / "data" / "proc" / "fleet" / "fleet_ERCO.parquet",
                                      GRID / "data" / "proc" / "eia930" / "ba" / "ERCO.parquet",
                                      GRID / "gridsim" / "refdata" / "fuel"))
CHECK = GRID / "checks" / "scarcity.json"
QTY = ("u", "su", "sd", "p", "seg", "r", "shed", "dump", "wind", "solar", "hydro", "ch", "dis", "fuel_MMBtu", "co2_t")
SOLVERS = ["highspy", "scipy"]
PROBE = dict(mu_MW=0.0, sigma_MW=2000.0, X_MW=2000.0)


@pytest.fixture(autouse=True)
def _default_physics(monkeypatch):
    monkeypatch.delenv("GRIDSIM_PHYSICS", raising=False)


def _D():
    return importlib.import_module("gridsim.dispatch")     # the module; `gridsim.dispatch` the attribute is the function


def _solver(monkeypatch, solver):
    D = _D()
    if solver == "scipy":
        monkeypatch.setattr(D, "_HAVE_HIGHSPY", False)
    elif not D._HAVE_HIGHSPY:
        pytest.skip("highspy not installed")
    return D


def _fleet(seed=11):
    from gridsim import generator
    return generator.generate_fleet(seed=seed, region="ERCO")


def _demand(fl, hours=48, level=0.8):
    t = pd.date_range("2019-07-01", periods=hours, freq="h", tz="UTC")
    return pd.Series(level * float(fl.pmax_MW.sum()) * (0.8 + 0.2 * np.sin(2 * np.pi * np.arange(hours) / 24)), index=t)


def _same(a, b, keys=QTY):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in keys)


def test_default_is_1_1_and_scarcity_off():
    from gridsim import fleet
    from gridsim.dispatch import scarcity_model
    assert fleet.physics_version() == "1.1"
    assert not fleet.scarcity_enabled() and fleet.scarcity_params() is None
    for v in ("1.0", "1.1", "1.2", "1.3", "1.4"):
        assert not fleet.scarcity_enabled(v) and scarcity_model(v) is None
    assert scarcity_model("1.5", False) is None


def test_default_dispatch_unchanged():
    """Values pinned from the code before physics 1.5 (merit order: numpy only, no solver), and no 1.5 attributes or
    frame columns unless asked for."""
    from gridsim.dispatch import dispatch
    fl = _fleet()
    r = dispatch(fl, _demand(fl), method="merit")
    assert float(r.price.sum()) == pytest.approx(3109.6281450799934, rel=1e-12)
    assert float(r.p.sum()) == pytest.approx(517753.39070689585, rel=1e-12)
    assert float(r.co2_t.sum()) == pytest.approx(218938.0637562379, rel=1e-12)
    assert float(r.price.max()) == pytest.approx(76.5249603214663, rel=1e-12)
    r2 = dispatch(fl, _demand(fl, level=0.5), method="merit")
    assert float(r2.price.sum()) == pytest.approx(1734.9485994788263, rel=1e-12)
    assert float(r2.p.sum()) == pytest.approx(366052.85227906436, rel=1e-12)
    for x in (r, r2):
        assert x.scarcity_model is None and x.energy_price is None and x.ordc_adder is None
        assert not {"energy_price_$_per_MWh", "ordc_adder_$_per_MWh", "ordc_reserve_MW"} & set(x.frame().columns)


def test_environment_switch_and_stacking(monkeypatch):
    """GRIDSIM_PHYSICS=1.5 turns the adder on; 1.5 keeps 1.2's market layer, 1.3's GB inertia and 1.4's coal model;
    calibration and outage defaults stay 1.1's."""
    from gridsim import fleet, generator, market
    monkeypatch.setenv("GRIDSIM_PHYSICS", "1.5")
    assert fleet.physics_version() == "1.5" and fleet.scarcity_enabled()
    assert fleet.coal_model_enabled() and market.enabled() and generator.gb_inertia_enabled()
    assert fleet.calibration("1.5") == fleet.calibration("1.1")
    assert fleet.OUTAGE_DEFAULTS["1.5"] == fleet.OUTAGE_DEFAULTS["1.1"]
    assert fleet.coal_params("1.5") == fleet.coal_params("1.4")
    p = fleet.scarcity_params()
    assert p["sigma_MW"] > 0 and p["X_MW"] == 2000.0


def test_states_and_market_equal_1_4():
    from gridsim import generator, market
    a = generator.generate_states(6, seed=2, version="1.4")
    b = generator.generate_states(6, seed=2, version="1.5")
    assert a[0] == b[0] and a[1] == b[1] and a[2].equals(b[2])
    t = pd.date_range("2019-07-01", periods=96, freq="h", tz="UTC")
    assert np.array_equal(market.rt_scarcity(t, seed=3, version="1.4"), market.rt_scarcity(t, seed=3, version="1.5"))
    assert np.array_equal(market.expected(t, version="1.4"), market.expected(t, version="1.5"))


def test_merit_1_5_moves_only_prices():
    from gridsim.dispatch import dispatch
    fl = _fleet()
    d = _demand(fl)
    a, b = dispatch(fl, d, method="merit", version="1.4"), dispatch(fl, d, method="merit", version="1.5")
    _check_only_prices(a, b)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("method", ["lp", "milp"])
def test_lp_milp_1_5_moves_only_prices(monkeypatch, method, solver):
    """LP and MILP, with highspy and through the scipy fallback (no highspy)."""
    D = _solver(monkeypatch, solver)
    fl = _fleet()
    d = _demand(fl, hours=24)
    a = D.dispatch(fl, d, method=method, version="1.4")
    b = D.dispatch(fl, d, method=method, version="1.5")
    _check_only_prices(a, b)
    off = D.dispatch(fl, d, method=method, version="1.5", scarcity=False)
    assert _same(a, off, QTY + ("price",)) and off.scarcity_model is None
    both_off = D.dispatch(fl, d, method=method, version="1.5", scarcity=False, coal=False)
    assert _same(D.dispatch(fl, d, method=method), both_off, QTY + ("price",))


def _check_only_prices(a, b):
    assert _same(a, b), "1.5 changed a quantity"
    assert np.array_equal(a.price, b.energy_price)
    assert np.allclose(b.price, b.energy_price + b.ordc_adder, rtol=0, atol=1e-9)
    assert (b.ordc_adder >= 0).all() and (b.ordc_adder > 1).any()
    assert (b.price <= 9000.0 + 1e-6)[b.energy_price <= 9000.0].all()
    assert b.scarcity_model is not None and a.scarcity_model is None
    fa, fb = a.frame(), b.frame()
    assert list(fb.columns) == list(fa.columns) + ["energy_price_$_per_MWh", "ordc_adder_$_per_MWh", "ordc_reserve_MW"]
    same_cols = [c for c in fa.columns if c != "price_$_per_MWh"]
    assert fa[same_cols].equals(fb[same_cols])


def test_ordc_shift_schedule():
    """ERCOT's two 0.25-sigma rightward shifts (PUCT Project 48551, OBDRR011): 0 before 1 Mar 2019, 0.25, then 0.5."""
    from gridsim.dispatch import ordc_adder, ordc_shift
    sm = dict(mu_MW=0.0, sigma_MW=1000.0, X_MW=2000.0,
              shift_sd=[["2019-03-01T00:00:00-06:00", 0.25], ["2020-03-01T00:00:00-06:00", 0.5]])
    t = pd.DatetimeIndex(["2019-03-01 05:00", "2019-03-01 06:00", "2020-02-29 12:00", "2020-03-01 06:00",
                          "2021-08-01 20:00"], tz="UTC")
    assert ordc_shift(t, sm).tolist() == [0.0, 0.25, 0.25, 0.5, 0.5]
    assert ordc_shift(t, dict(sm, shift_sd=None)).tolist() == [0.0] * 5
    R, lam = np.full(5, 4000.0), np.full(5, 30.0)
    a = ordc_adder(R, lam, sm, 9000.0, shift=ordc_shift(t, sm))
    assert a[0] < a[1] == a[2] < a[3] == a[4]                       # a shift raises the adder at the same reserve
    assert a[1] == pytest.approx(ordc_adder(R[:1], lam[:1], dict(sm, mu_MW=250.0), 9000.0)[0])


def test_ordc_adder_shape():
    from gridsim.dispatch import ordc_adder
    sm = dict(mu_MW=500.0, sigma_MW=1500.0, X_MW=2000.0)
    R = np.array([0.0, 1999.0, 2000.0, 2001.0, 3000.0, 6000.0, 20000.0])
    lam = np.full(len(R), 30.0)
    a = ordc_adder(R, lam, sm, 9000.0)
    assert a[0] == a[1] == a[2] == pytest.approx(8970.0)            # at or below X: LOLP = 1, price = VOLL
    assert np.all(np.diff(a) <= 0) and a[-1] < 1e-6
    assert a[3] == pytest.approx(8970.0 * 0.5 * (1 - math.erf((1.0 - 500.0) / 1500.0 / math.sqrt(2))))
    assert np.all(lam + a <= 9000.0 + 1e-9)
    assert ordc_adder(np.array([0.0]), np.array([9500.0]), sm, 9000.0)[0] == 0.0     # above VOLL: no adder
    assert ordc_adder(R, lam, dict(sm, voll=5000.0), 9000.0)[0] == pytest.approx(4970.0)


def test_ordc_reserve_definitions():
    from gridsim.dispatch import ordc_reserve
    cf = SimpleNamespace(tech=np.array(["gas_cc", "gas_ct", "coal_steam"]))
    u = np.array([[2.0, 1.0, 1.0]])                 # committed units
    p = np.array([[700.0, 50.0, 500.0]])
    navail = np.array([[3.0, 4.0, 1.0]])
    pe = np.array([[400.0, 100.0, 600.0]])          # derated pmax per unit
    kw = dict(hydro=np.array([100.0]), hcap=np.array([300.0]), dis=np.array([0.0]), ch=np.array([20.0]),
              Pst=np.array([50.0]))
    other = 200.0 + 70.0
    online = (800 - 700) + (100 - 50) + (600 - 500)
    quick = 3 * 100.0                                # 3 uncommitted gas turbines; the uncommitted CC does not count
    assert ordc_reserve(cf, u, p, navail, pe, kind="online_quickstart", **kw)[0] == pytest.approx(online + quick + other)
    avail = (1200 - 700) + (400 - 50) + (600 - 500)
    assert ordc_reserve(cf, u, p, navail, pe, **kw)[0] == pytest.approx(avail + other)      # the default, what ships
    with pytest.raises(ValueError):
        ordc_reserve(cf, u, p, navail, pe, kind="nope", **kw)


def test_packaged_parameters_are_a_dev_fit():
    from gridsim import fleet
    d = json.load(open(fleet.SCARCITY_FILE))
    assert d["version"] == "1.5" and "2019, 2021" in d["fitted_on"]
    assert sorted(d["by_year"]) == ["2019", "2021"]
    p = d["params"]
    assert p["X_MW"] == 2000.0 and p["reserve"] in ("online_quickstart", "available") and p["sigma_MW"] > 0
    assert sorted(d["cross_year"]) == ["fit2019_on2021", "fit2021_on2019"]
    assert set(d["by_reserve_definition"]) == {"online_quickstart", "available"}


@pytest.mark.skipif(not CHECK.exists(), reason="checks/scarcity.json not written yet")
def test_check_results_identity_and_gap_measured_first():
    """checks/check_scarcity.py (MILP, full dev years): identity all true; 1.4 has no hour above $1,000 in either dev
    year (the measured gap); 1.5 has some, in both years."""
    d = json.load(open(CHECK))
    assert all(d["identity"].values()), d["identity"]
    t = d["table"]
    for y, lab in (("2019", "all"), ("2021", "all"), ("2021", "no_uri")):
        assert t[f"{y}_{lab}_1.4"]["h1000_sim"] == 0
    assert t["2019_all_1.5"]["h1000_sim"] > 0
    assert t["2019_all_1.4"]["h1000_real"] == 35 and t["2021_no_uri_1.4"]["h1000_real"] == 3


@pytest.mark.skipif(not HAVE_ERCOT, reason="grid data not present (mlratchet data grid)")
def test_ercot_dev_day_prices_only():
    """One tight ERCOT dev day (2019-08-13, real inputs only), merit order: 1.5 equals 1.4 in quantities and lifts the
    afternoon price; the default stays 1.1's."""
    sys.path.insert(0, str(GRID / "checks"))
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch
    y = C.real_inputs(2019, "2019-08-13", "2019-08-13 23:00")
    kw = dict(wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
              fixed_MW={"nuclear": y.ng_NUC}, method="merit")
    a = dispatch(C.FLEET, y.d, version="1.4", **kw)
    b = dispatch(C.FLEET, y.d, version="1.5", **kw)
    assert _same(a, b) and np.array_equal(a.price, b.energy_price)
    assert b.price.max() > a.price.max() and (b.price >= a.price).all()
    assert dispatch(C.FLEET, y.d, **kw).scarcity_model is None
