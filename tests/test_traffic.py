"""The shared traffic platform (shared/traffic: TrafficSim + TrafficData).

TrafficSim's physics is C (trafficsim.h); the harness compiles it on first use (MSVC on Windows, cc elsewhere), so
these tests skip without a C compiler. The Zurich data are not in git (licence: In Copyright - Non-Commercial Use
Permitted); nothing here needs them. The determinism test checks that this machine's build reproduces the detector
trace whose sha256 was recorded in checks/determinism.json (MSVC, gcc and the Python harness agreed on it).
"""
from __future__ import annotations

import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAFFIC = ROOT / "shared" / "traffic"
CHECKS = TRAFFIC / "checks"
if str(TRAFFIC) not in sys.path:
    sys.path.insert(0, str(TRAFFIC))


def _check(name):
    """Import shared/traffic/checks/<name>.py with its own _common (other platforms' checks have one too)."""
    import importlib
    other = sys.modules.pop("_common", None)
    sys.modules.pop(name, None)
    sys.path.insert(0, str(CHECKS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(CHECKS))
        sys.modules.pop("_common", None)
        if other is not None:
            sys.modules["_common"] = other


@pytest.fixture(scope="module")
def ts():
    import trafficsim
    try:
        trafficsim.lib()
    except Exception as e:  # no compiler
        pytest.skip(f"TrafficSim could not be built: {e}")
    return trafficsim


def test_gate_files():
    s = json.loads((TRAFFIC / "trafficdata" / "splits.json").read_text(encoding="utf-8"))
    z = s["sites"]["zurich"]
    assert not set(z["dev"]["days"]) & set(z["exam"]["days"])
    assert all(d.startswith("2019-01") for d in z["dev"]["days"])
    assert all(d.startswith("2019-02") for d in z["exam"]["days"])
    assert s["out_of_site_exam"]["choice"] == "none"
    site = json.loads((TRAFFIC / "trafficdata" / "site_zurich.json").read_text(encoding="utf-8"))
    assert site["derived_from"].startswith("January 2019 only")
    conflict = np.array(site["conflict_matrix"])
    assert (conflict == conflict.T).all()
    for st in site["stages"]:                       # a stage never holds two conflicting groups
        g = np.array(st["groups"]) - 1
        assert conflict[np.ix_(g, g)].sum() == 0


def test_discharge_matches_record(ts):
    """The committed discharge check's saturation headway is reproduced exactly."""
    from trafficsim import sites
    rec = json.loads((CHECKS / "discharge.json").read_text())
    site = sites.single_lane()
    sim = ts.Sim(site)
    sim.add_arrivals(ts.arrivals(np.arange(40) * 2.0, 0, ts.P0_CLASSES[ts.CAR]))
    sim.run(np.r_[np.zeros((120, 1), int), np.ones((200, 1), int)])
    t = np.sort(sim.records()["t_stopline"])
    assert round(float(np.diff(t)[4:30].mean()), 4) == rec["sim_saturation_headway_s"]
    c = sim.counters()
    assert c["ledger_ok"] == 1 and c["exited"] == 40 and c["min_gap"] >= 0


def test_stress_ledger_and_gaps(ts):
    from trafficsim import sites
    cs = _check("check_stress")
    T, classes, demand, random_cmds = cs.T, cs.classes, cs.demand, cs.random_cmds
    for seed in (0, 1, 2, 3):
        rng = np.random.default_rng(seed)
        site = sites.zurich() if seed % 2 == 0 else sites.single_lane(
            l_in=rng.uniform(60, 400), box=rng.uniform(5, 40), l_out=rng.uniform(20, 200),
            vmax=rng.uniform(20, 70) / 3.6)
        sim = ts.Sim(site)
        sim.add_arrivals(demand(rng, site, classes(rng), 900 if seed % 2 == 0 else 2400))
        sim.run(random_cmds(rng, T, len(site.groups)), record_det=False)
        c = sim.counters()
        assert c["ledger_ok"] == 1 and c["lost"] == 0
        assert c["min_gap"] >= 0


def test_shield_random_actions(ts):
    from trafficsim import sites
    site = sites.zurich()
    plan, _ = sites.zurich_plan()
    sim = ts.Sim(site)
    Z = ts.TSStageState()
    rng = np.random.default_rng(0)
    calls = 0
    green_prev = np.zeros(12, bool)
    for _ in range(5000):
        for g in (10, 11):
            if rng.random() < 1 / 60:
                calls ^= 1 << g
        req = -1 if rng.random() < 0.6 else int(rng.integers(plan.n_stages))
        sim.L.tsx_stage_control(sim.ptr, C.byref(plan), C.byref(Z), req, calls)
        sim.L.tsx_step(sim.ptr)
        sim.L.tsx_audit(sim.ptr, C.byref(plan), C.byref(Z))
        s, _ = sim.signals()
        green = s == ts.GREEN
        for i in np.flatnonzero(green):
            for j in np.flatnonzero(green):
                assert i == j or plan.ig[i][j] < 0, (i, j)
        green_prev = green
    assert Z.conflicts == 0 and Z.ig_violations == 0
    assert green_prev is not None


def test_determinism_hash(ts):
    """This machine's build gives the recorded detector trace, byte for byte (4 h Zurich run)."""
    import hashlib

    cd = _check("check_determinism")
    make_input, python_trace = cd.make_input, cd.python_trace
    rec = json.loads((CHECKS / "determinism.json").read_text())
    want = rec["builds"]["python harness (ctypes, ts_lib.dll)"]
    site, arr, cmds = make_input()
    assert hashlib.sha256(python_trace(site, arr, cmds)).hexdigest() == want


def test_loop_stays_occupied_until_rear_clears(ts):
    """A 36 m tram covers a 2 m loop ending 1 m before the stop line for about (36 + 2) / v s, not until its front
    crosses the line (the p0 bug that p0.1 fixed)."""
    import dataclasses

    from trafficsim import sites
    site = sites.single_lane()
    site = dataclasses.replace(site, dets=[{"name": "stop", "lane": 0, "x0": 300.0 - 3.0, "len": 2.0}])
    sim = ts.Sim(site)
    tram = ts.P0_CLASSES[ts.TRAM]
    sim.add_arrivals(ts.arrivals(np.array([1.0]), 0, tram))
    da, dn, _ = sim.run(np.ones((120, 1), int))
    assert (tram.len + 2.0) / (tram.v0f_mean * 50 / 3.6) > 2.0   # 2.7 s over the loop
    assert da[:, 0].sum() >= 3          # an interval longer than 2 s touches at least 3 one-second bins (p0: 1-2)
    assert dn[:, 0].sum() >= 2          # and holds at least 2 end-of-second samples (p0: 0-1)


def test_records_do_not_depend_on_chunk(ts):
    """The batch runner stops before the 1,024-record buffer can overflow, so `chunk` never drops exits."""
    from trafficsim import sites
    car = ts.P0_CLASSES[ts.CAR]
    got = []
    for chunk in (60, 7000):
        sim = ts.Sim(sites.single_lane())
        sim.add_arrivals(ts.arrivals(np.arange(2500) * 2.0, 0, car))
        sim.run(np.ones((7000, 1), int), record_det=False, chunk=chunk)
        got.append(len(sim.records()))
        assert sim.counters()["rec_dropped"] == 0
    assert got == [2500, 2500]
