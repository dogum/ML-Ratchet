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
    want = rec["builds"]["python harness (ctypes)"]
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


def test_follower_never_enters_a_crossing_rear(ts):
    """A slow 36 m tram crosses, then the light turns red: the car behind follows the tram's rear, which still
    overhangs the stop line, and the audit measures that gap (p0.2; in p0.1 the car followed the stop line instead
    and reached -0.62 m while the audit reported +6.11 m)."""
    from trafficsim import sites
    sim = ts.Sim(sites.single_lane())
    tram = ts.VehClass(ts.TRAM, 36.0, 1.5, 3.0, 1.0, 1.2, 0.302, 0.0)
    sim.add_arrivals(np.concatenate([ts.arrivals([0.0], 0, tram), ts.arrivals([4.0], 0, ts.P0_CLASSES[ts.CAR])]))
    crossed, low = False, 1e9
    for _ in range(200):
        sim.step(np.array([0 if crossed else 1], np.int32))
        V = sim.vehicles()
        tr, car = V[V[:, 2] == ts.TRAM], V[V[:, 2] == ts.CAR]
        crossed = crossed or (len(tr) > 0 and tr[0, 3] == 1)
        if len(tr) and len(car) and tr[0, 3] == 1 and car[0, 3] == 0:
            low = min(low, 300.0 + 15.0 + tr[0, 4] - 36.0 - car[0, 4])
    assert crossed and low < 1e9 and low >= 0.0
    assert 0.0 <= sim.counters()["min_gap"] <= low + 1e-9


def test_amber_stop_needs_no_emergency_braking(ts):
    """Zurich, 400 cars/h on every road movement, random stage requests for 3,000 s (the junction saturates: 453
    cars get through). A car that decides at amber to stop must be able to do so within b_comf short of the jam
    distance s0, where the IDM actually stops it. With the p0.2 rear-following but the old test (distance to the
    line alone), cars crawling behind a crossing vehicle decided to stop 2-3 m from the line and braked at the
    9 m/s^2 limit: 32 times in this run."""
    from trafficsim import sites
    site = sites.zurich()
    plan, _ = sites.zurich_plan()
    car = ts.P0_CLASSES[ts.CAR]
    rng = np.random.default_rng(0)
    sim = ts.Sim(site)
    for m, mo in enumerate(site.moves):
        if "tram" not in mo["name"]:
            t = np.cumsum(rng.exponential(3600 / 400, 400))
            sim.add_arrivals(ts.arrivals(t[t < 3000], m, car))
    Z = ts.TSStageState()
    for _ in range(3000):
        req = -1 if rng.random() < 0.6 else int(rng.integers(plan.n_stages))
        sim.L.tsx_stage_control(sim.ptr, C.byref(plan), C.byref(Z), req, 0)
        sim._feed(sim.time + 1.0)
        sim.L.tsx_step(sim.ptr)
        sim._drain()
    c = sim.counters()
    assert c["exited"] > 400 and c["emergency"] == 0
