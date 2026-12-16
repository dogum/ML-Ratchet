"""GridSim physics 1.4 (opt-in, 11 Dec 2026): coal commitment in dispatch.

Under 1.1 GridSim's ERCOT coal output is off by year against EIA-930 (economic: -50 % in 2019, -7 % in 2021; 1.1's
'calibrated': +7 % and +18 %), because coal offers at its delivered coal price and so follows gas. Physics 1.4
self-commits coal, indexes coal offers to the delivered gas price (theta, fitted on the dev years 2019 and 2021 only by
shared/grid/checks/fit_coal_commitment.py), uses pmin x availability as the committed minimum, and idles coal units
EIA-860 reports out of service. The default (1.1) must not move; 1.4 keeps 1.3's states and market layer.

Fast tests use synthetic fleets; the ERCOT test skips when the grid data are absent."""
from __future__ import annotations

import json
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
CHECK = GRID / "checks" / "coal_commitment.json"
# LP dispatch runs with highspy or, since 11 Dec 2026, through the scipy fallback (its status was never "Optimal")
METHODS = ["merit", "lp"]


@pytest.fixture(autouse=True)
def _default_physics(monkeypatch):
    monkeypatch.delenv("GRIDSIM_PHYSICS", raising=False)


def _fleet(seed=11, coal=True):
    from gridsim import generator
    fl = generator.generate_fleet(seed=seed, region="ERCO")
    return fl if coal else fl[fl.tech != "coal_steam"].reset_index(drop=True)


def _demand(fl, hours=48, level=0.5):
    t = pd.date_range("2019-07-01", periods=hours, freq="h", tz="UTC")
    return pd.Series(level * float(fl.pmax_MW.sum()) * (0.8 + 0.2 * np.sin(2 * np.pi * np.arange(hours) / 24)), index=t)


def _same(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("u", "p", "price", "shed", "seg"))


def test_default_is_1_1_and_coal_model_off():
    from gridsim import fleet
    from gridsim.dispatch import coal_model
    assert fleet.physics_version() == "1.1"
    assert not fleet.coal_model_enabled() and fleet.coal_params() is None
    assert coal_model() is None and coal_model("1.3") is None
    for v in ("1.0", "1.1", "1.2", "1.3"):
        assert not fleet.coal_model_enabled(v)


def test_environment_switch_and_stacking(monkeypatch):
    """GRIDSIM_PHYSICS=1.4 turns the coal model on; 1.4 keeps 1.2's market layer and 1.3's GB inertia; calibration and
    outage defaults stay 1.1's."""
    from gridsim import fleet, generator, market
    monkeypatch.setenv("GRIDSIM_PHYSICS", "1.4")
    assert fleet.physics_version() == "1.4" and fleet.coal_model_enabled()
    assert market.enabled() and generator.gb_inertia_enabled()
    assert fleet.calibration("1.4") == fleet.calibration("1.1")
    assert fleet.OUTAGE_DEFAULTS["1.4"] == fleet.OUTAGE_DEFAULTS["1.1"]
    assert fleet.coal_params()["theta"] == fleet.coal_params("1.4")["theta"]


def test_states_and_market_equal_1_3():
    from gridsim import generator, market
    a = generator.generate_states(6, seed=2, version="1.3")
    b = generator.generate_states(6, seed=2, version="1.4")
    assert a[0] == b[0] and a[1] == b[1] and a[2].equals(b[2])
    t = pd.date_range("2019-07-01", periods=96, freq="h", tz="UTC")
    assert np.array_equal(market.rt_scarcity(t, seed=3, version="1.3"), market.rt_scarcity(t, seed=3, version="1.4"))


@pytest.mark.parametrize("method", METHODS)
def test_fleet_without_coal_dispatches_as_1_1(method):
    from gridsim.dispatch import dispatch
    fl = _fleet(coal=False)
    d = _demand(fl)
    a, b = dispatch(fl, d, method=method), dispatch(fl, d, method=method, version="1.4")
    assert _same(a, b) and a.coal_model is None and b.coal_model is not None


@pytest.mark.parametrize("method", METHODS)
def test_coal_off_equals_1_1_and_1_4_moves_coal(method):
    from gridsim.dispatch import dispatch
    fl = _fleet()
    assert (fl.tech == "coal_steam").sum() > 0
    d = _demand(fl, level=0.25)         # coal at the margin (at 0.5 it runs flat out under both versions)
    a = dispatch(fl, d, method=method)
    off = dispatch(fl, d, method=method, version="1.4", coal=False)
    on = dispatch(fl, d, method=method, version="1.4")
    assert _same(a, off) and off.coal_model is None
    coal = on.cf.tech == "coal_steam"
    assert not np.array_equal(a.p[:, coal], on.p[:, coal])
    assert on.coal_model["self_commit"] and on.coal_model["theta"] > 0
    if method == "lp":                  # self-commitment: every coal unit on in every hour under 1.4
        assert on.u[:, coal].min() >= 1 - 1e-6
    # fuel accounting stays at the coal price: CO2 per MWh of each coal cluster is unchanged where both run
    ok = (a.p[:, coal] > 1) & (on.p[:, coal] > 1)
    if ok.any() and method == "merit":
        ra, rb = a.co2_t[:, coal][ok] / a.p[:, coal][ok], on.co2_t[:, coal][ok] / on.p[:, coal][ok]
        assert np.allclose(ra, rb, rtol=0.2)


def test_coal_offers_follow_gas():
    """Coal clusters offer at theta x the capacity-weighted gas price; all other clusters keep their own price."""
    from gridsim.dispatch import coal_offer_prices
    cf = SimpleNamespace(tech=np.array(["coal_steam", "gas_cc", "gas_ct", "nuclear", "coal_steam"]),
                         n=np.array([1, 2, 1, 1, 1]), pmax=np.array([600.0, 500.0, 100.0, 1200.0, 400.0]))
    fpc = np.array([[1.8, 2.0, 3.0, 0.6, 2.1], [1.9, 4.0, 5.0, 0.6, 2.2]])
    out = coal_offer_prices(cf, fpc, dict(theta=0.5))
    gref = (fpc[:, 1] * 1000 + fpc[:, 2] * 100) / 1100
    assert out[:, 0] == pytest.approx(0.5 * gref) and out[:, 4] == pytest.approx(0.5 * gref)
    assert np.array_equal(out[:, 1:4], fpc[:, 1:4])
    no_gas = SimpleNamespace(tech=np.array(["coal_steam", "nuclear"]), n=np.array([1, 1]), pmax=np.array([1.0, 1.0]))
    assert np.array_equal(coal_offer_prices(no_gas, fpc[:, :2], dict(theta=0.5)), fpc[:, :2])


def test_out_of_service_units_idle_only_in_their_years():
    from gridsim.dispatch import coal_out_of_service
    nat = np.datetime64("NaT", "ns")
    cf = SimpleNamespace(clusters=[
        dict(tech="coal_steam", ids=["1_1", "1_2"], online=np.array([nat, nat], "datetime64[ns]"),
             retired=np.array([nat, np.datetime64("2023-01-01")], "datetime64[ns]")),
        dict(tech="gas_cc", ids=["1_2"], online=np.array([nat], "datetime64[ns]"), retired=np.array([nat], "datetime64[ns]"))])
    t = pd.DatetimeIndex(["2018-12-31 23:00", "2019-06-01", "2022-12-31 23:00"], tz="UTC")
    nav = np.array([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
    out = coal_out_of_service(cf, t, nav, {"1_2": [2019, 2020, 2021, 2022]})
    assert out.tolist() == [[2.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    assert nav.tolist() == [[2.0, 1.0]] * 3                     # input untouched


def test_random_outages_do_not_remove_an_out_of_service_unit_twice():
    """Codex, PR #45: with random outages the out-of-service unit is masked unit by unit after the draws."""
    from gridsim.dispatch import availability, coal_oos_mask
    nat = np.datetime64("NaT", "ns")
    t = pd.date_range("2019-01-01", periods=400, freq="h", tz="UTC")
    cf = SimpleNamespace(C=1, clusters=[dict(tech="coal_steam", ids=["1_1", "1_2"], n=2, efor=0.3, planned=0.0,
                         online=np.array([nat, nat], "datetime64[ns]"), retired=np.array([nat, nat], "datetime64[ns]"))])
    cf.efor, cf.planned = np.array([0.3]), np.array([0.0])
    cf.online_count = lambda times: np.full((len(times), 1), 2.0)
    mask = coal_oos_mask(cf, t, {"1_2": [2019]})
    assert list(mask) == [0] and mask[0][:, 1].all() and not mask[0][:, 0].any()
    raw, _ = availability(cf, t, mode="random", seed=1)
    fixed, _ = availability(cf, t, mode="random", seed=1, out_mask=mask)
    # unit 1_1 alone decides: the fixed count is never below the raw count minus one, and is 1 whenever 1_1 is up
    assert (fixed <= 1).all() and (fixed >= raw - 1).all()
    assert ((raw == 1) & (fixed == 1)).any()                    # the double removal would have made these 0
    exp, _ = availability(cf, t, mode="expected", out_mask=mask)
    assert (exp == 1).all()


def test_packaged_parameters_are_a_dev_fit():
    from gridsim import fleet
    d = json.load(open(fleet.COAL_FILE))
    assert d["version"] == "1.4" and "2019, 2021" in d["fitted_on"]
    assert sorted(d["by_year"]) == ["2019", "2021"]
    th = d["params"]["theta"]
    lo, hi = sorted(v["theta"] for v in d["by_year"].values())
    assert lo - 0.005 <= th <= hi + 0.005 and 0.3 < th < 1.0
    # out of sample (fit one dev year, score the other): within the 10 % target
    for v in d["cross_year"].values():
        assert abs(v["coal_err_pct_no_uri"]) < 10 and abs(v["gas_err_pct_no_uri"]) < 10
    # EIA-860 status only up to the year before the exam years
    assert max(max(v) for v in d["params"]["out_of_service"].values()) <= 2022
    assert {r["year"] for r in d["scan"]} == {2019, 2021}


@pytest.mark.skipif(not CHECK.exists(), reason="checks/coal_commitment.json not written yet")
def test_check_results_reach_the_target():
    """checks/check_coal_commitment.py (MILP, full dev years): 1.4 within 10 % for coal and gas, with and without Uri,
    and 1.1's two configurations outside it in at least one year; identity section all true."""
    d = json.load(open(CHECK))
    for k, ok in d["within_target_1_4"].items():
        assert ok, (k, d["errors_pct"][k])
    worst_11 = max(abs(d["errors_pct"][f"{y}_1.1_{c}"]["COL_no_uri_err_pct"]) for y in (2019, 2021)
                   for c in ("economic", "calibrated"))
    assert worst_11 > 10
    assert all(d["identity"][k] for k in ("states_1_4_equal_1_3", "market_1_4_equal_1_3",
                                          "dispatch_coal_off_equals_1_1", "dispatch_1_4_moves_coal_fleet"))


@pytest.mark.skipif(not HAVE_ERCOT, reason="grid data not present (mlratchet data grid)")
def test_ercot_dev_day_out_of_service_and_identity():
    """One ERCOT dev day (2019-07-01, real inputs only), merit order: 1.4 idles J T Deely (EIA-860 OS 2018-2022), which
    1.1 commits when coal is must-run; coal=False under 1.4 equals 1.1."""
    sys.path.insert(0, str(GRID / "checks"))
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch
    y = C.real_inputs(2019, "2019-07-01", "2019-07-01 23:00")
    kw = dict(wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
              fixed_MW={"nuclear": y.ng_NUC}, method="merit")
    a = dispatch(C.FLEET, y.d, **kw)
    off = dispatch(C.FLEET, y.d, version="1.4", coal=False, **kw)
    assert _same(a, off)
    must = dispatch(C.FLEET, y.d, must_run=("nuclear", "coal_steam"), **kw)
    b = dispatch(C.FLEET, y.d, version="1.4", **kw)
    deely = [j for j, c in enumerate(b.cf.clusters) if any(str(i).startswith("6181_") for i in c["ids"])]
    assert deely and float(b.p[:, deely].sum()) == 0.0 and float(must.p[:, deely].sum()) > 0
    coal = b.cf.tech == "coal_steam"
    assert b.p[:, coal].sum() < must.p[:, coal].sum()


def test_scipy_fallback_solves_lp(monkeypatch):
    """Without highspy, LP dispatch used to fail every day: the scipy fallback reported scipy's message, not "Optimal"."""
    import importlib
    D = importlib.import_module("gridsim.dispatch")     # the module; `gridsim.dispatch` the attribute is the function
    monkeypatch.setattr(D, "_HAVE_HIGHSPY", False)
    fl = _fleet(coal=False)
    r = D.dispatch(fl, _demand(fl, hours=24), method="lp")
    assert np.isfinite(r.price).all() and float(np.asarray(r.shed).sum()) == 0.0
