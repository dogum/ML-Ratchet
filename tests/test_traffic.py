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
    """Zurich, 400 cars/h on every road movement, random stage requests for 3,000 s (the junction saturates: 452
    cars get through). A car that decides at amber to stop must be able to do so within b_comf short of the jam
    distance s0, where the IDM actually stops it. With the p0.2 rear-following but the old test (distance to the
    line alone), cars crawling behind a crossing vehicle decided to stop 2-3 m from the line and braked at the
    9 m/s^2 limit: 32 times in this run.
    p1: south->west gets no demand here. With it, three south->west cars at the stop line give way to north->west
    cars in the box and brake at the limit (7 substeps, at every flare from 0 to 40 m): the open merge case, which
    test_merge_from_two_approaches_keeps_gaps counts. This test keeps to amber."""
    from trafficsim import sites
    site = sites.zurich()
    plan, _ = sites.zurich_plan()
    car = ts.P0_CLASSES[ts.CAR]
    rng = np.random.default_rng(0)
    sim = ts.Sim(site)
    for m, mo in enumerate(site.moves):
        if "tram" not in mo["name"]:
            t = np.cumsum(rng.exponential(3600 / 400, 400))
            if not mo["name"].startswith("S-W"):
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


# p1 ---------------------------------------------------------------------------------------------------------------

def test_loop_reading_latch_keeps_every_short_pass(ts):
    """A car over a 2 m loop for about 0.5 s, at 40 sub-second phases: read as the logged rows are (`latch`), each
    pass is one 1 s pulse; the end-of-second state alone (`now`) loses some; any-substep (`any`, p0) shows 2 s when
    the pass straddles a second (checks/_common.py LOOP_READING)."""
    common = _check("_common")
    from trafficsim import sites
    car = ts.P0_CLASSES[ts.CAR]
    lengths = {"latch": [], "now": [], "any": []}
    for ph in np.linspace(0.0, 0.975, 40):
        sim = ts.Sim(sites.single_lane())
        sim.add_arrivals(ts.arrivals([ph], 0, car))
        da, dn, _ = sim.run(np.ones((60, 1), int))
        for how in lengths:
            lengths[how].append(int(common.loop_rows(da, dn, how)[:, 0].sum()))
    assert lengths["latch"] == [1] * 40
    assert 0 in lengths["now"] and max(lengths["now"]) == 1
    assert 2 in lengths["any"]


def test_loops_see_det_len_of_a_tram(ts):
    """A tram whose loops see 18 m of it (p1) covers a 2 m loop for (18 + 2) / v s, not (36 + 2) / v."""
    import dataclasses

    from trafficsim import sites
    v = 50 / 3.6
    occ = {}
    for dl in (0.0, 18.0):
        tram = dataclasses.replace(ts.P0_CLASSES[ts.TRAM], det_len=dl)
        sim = ts.Sim(sites.single_lane())
        sim.add_arrivals(ts.arrivals([0.3], 0, tram))
        da, dn, _ = sim.run(np.ones((90, 1), int))
        occ[dl] = int(dn[:, 1].sum())     # the exit loop, passed at speed
    assert abs(occ[0.0] - (36 + 2) / v) <= 1.0 and abs(occ[18.0] - (18 + 2) / v) <= 1.0


def test_platform_stop_and_dwell(ts):
    """A tram told to stop 200 m along its approach stands there for its dwell, then goes on (p1 platforms)."""
    from trafficsim import sites
    tram = ts.P0_CLASSES[ts.TRAM]
    sim = ts.Sim(sites.single_lane())
    a = ts.arrivals([0.0], 0, tram)
    a["stop_x"] = 200.0; a["stop_until"] = 0.0; a["stop_dwell"] = 15.0  # noqa: E702
    sim.add_arrivals(a)
    stood = 0
    for _ in range(120):
        sim.step(np.array([1], np.int32))
        V = sim.vehicles()
        if len(V) and V[0, 3] == 0 and V[0, 5] < 0.01 and abs(V[0, 4] - 200.0) < 1.0:
            stood += 1
    assert 14 <= stood <= 17
    assert sim.counters()["exited"] == 1


def test_feeder_lets_through_traffic_pass_a_waiting_turn(ts):
    """The east approach with a 30 m flare (p1): an east->north car waits at its red stop line on its own lane while
    the east->west car behind it, on green, passes it and leaves. Without the flare it would wait behind."""
    from trafficsim import sites
    car = ts.P0_CLASSES[ts.CAR]
    out = {}
    for flare in (0.0, 30.0):
        site = sites.zurich(east_flare=flare)
        mv = {m["name"]: i for i, m in enumerate(site.moves)}
        g_ew, g_en = site.moves[mv["E-W inner"]]["group"], site.moves[mv["E-N"]]["group"]
        sim = ts.Sim(site)
        sim.add_arrivals(np.concatenate([ts.arrivals([0.0], mv["E-N"], car),
                                         ts.arrivals([3.0], mv["E-W inner"], car)]))
        sim.force_signal(g_ew, ts.GREEN)
        cmd = np.zeros((90, len(site.groups)), int)
        cmd[:, g_ew] = 1
        sim.run(cmd, record_det=False)
        c = sim.counters()
        out[flare] = c["exited"]
        assert c["ledger_ok"] == 1 and c["min_gap"] >= 0.0
    assert out == {0.0: 0, 30.0: 1}


def test_merge_from_two_approaches_keeps_gaps(ts):
    """Stage 1 sends north->west and south->west cars onto the same west-exit lanes at once (here 2,000 cars/h for
    30 min). A crossing gives way to a vehicle from the other approach that is still in the box short of its entry
    point (p1g), so the streams merge without overlaps (p1f: min gap 0.009 m). Open: a car already within s0 of its
    stop point when such a vehicle appears still brakes at the 9 m/s^2 limit (101 substeps in this run)."""
    from trafficsim import sites
    site = sites.zurich()
    mv = {m["name"]: i for i, m in enumerate(site.moves)}
    car = ts.P0_CLASSES[ts.CAR]
    rng = np.random.default_rng(1)
    sim = ts.Sim(site)
    groups = set()
    for name in ("N-W inner", "S-W inner", "N-W outer", "S-W outer"):
        t = np.cumsum(rng.exponential(3600 / 500, 400))
        sim.add_arrivals(ts.arrivals(t[t < 1800], mv[name], car))
        groups.add(site.moves[mv[name]]["group"])
    cmd = np.zeros((1800, len(site.groups)), int)
    for g in groups:
        sim.force_signal(g, ts.GREEN)
        cmd[:, g] = 1
    sim.run(cmd, record_det=False)
    c = sim.counters()
    assert c["ledger_ok"] == 1 and c["exited"] > 700
    assert c["min_gap"] >= 0.5 and c["forced"] == 0 and c["emergency"] < 200


def test_free_flow_baseline_starts_where_arrivals_do(ts):
    """A lone car on green has no control delay: its exit time equals the free-flow baseline on every road movement.
    Codex review of PR 41: the baseline started on the approach lane, but ts_admit puts a flare's traffic on its
    feeder first, so the east movements showed 19.5-22.5 s of delay with nothing in the way."""
    from trafficsim import sites
    site = sites.zurich()
    car = ts.P0_CLASSES[ts.CAR]
    for m, mo in enumerate(site.moves):
        if "tram" in mo["name"]:
            continue
        sim = ts.Sim(site)
        g = mo["group"]
        sim.force_signal(g, ts.GREEN)
        sim.add_arrivals(ts.arrivals(np.array([0.0]), m, car))
        cmd = np.zeros((150, len(site.groups)), int)
        cmd[:, g] = 1
        sim.run(cmd, record_det=False)
        rec = sim.records()
        assert len(rec) == 1, mo["name"]
        assert abs(rec["t_exit"][0] - sim.free_flow_time(m, 1.0, car)) < 0.15, mo["name"]


def test_feeder_follower_sees_a_rear_overhanging_from_across_the_stop_line(ts):
    """A vehicle longer than its lane past the split still overhangs the feeder once its front has crossed the stop
    line. A follower taking the other branch must follow that rear, and the overlap audit must see it. Codex review of
    PR 41: with a 5 m flare, a 36 m tram at 0.2 of the limit and a car 1-6 s behind it for the other green branch, the
    car ran 19 m into the tram while min_gap stayed positive."""
    from trafficsim import sites
    site = sites.zurich(east_flare=5.0)
    lanes = {ln["name"]: i for i, ln in enumerate(site.lanes)}
    mv = {m["name"]: i for i, m in enumerate(site.moves)}
    feed, a_w = lanes["E_in"], lanes["E_in_W"]
    lf, la = site.lanes[feed]["len"], site.lanes[a_w]["len"]
    tm, cm = mv["E-W inner"], mv["E-N"]

    def corridor_x(r):   # front position along the east approach, from the feeder's start
        lane, s, move = int(r[3]), r[4], int(r[1])
        if lane == feed:
            return s
        if site.lanes[lane].get("up") == feed:
            return lf + s
        return lf + la + site.moves[move]["box"] + s

    for dt in (1.0, 3.0, 6.0):
        sim = ts.Sim(site)
        cmd = np.zeros(len(site.groups), np.int32)
        for m in (tm, cm):
            sim.force_signal(site.moves[m]["group"], ts.GREEN)
            cmd[site.moves[m]["group"]] = 1
        sim.add_arrivals(ts.arrivals(np.array([0.0]), tm, ts.P1_CLASSES[ts.TRAM], v0f=0.2))
        sim.add_arrivals(ts.arrivals(np.array([dt]), cm, ts.P1_CLASSES[ts.CAR]))
        worst = 1e9
        for _ in range(200):
            sim.step(cmd)
            v = sim.vehicles()
            tram, car = v[v[:, 1] == tm], v[v[:, 1] == cm]
            if len(tram) and len(car):
                rear = corridor_x(tram[0]) - tram[0][7]
                if rear < lf:
                    worst = min(worst, rear - corridor_x(car[0]))
        assert len(sim.records()) == 2, dt
        assert worst > 0.0, (dt, worst)
        assert sim.counters()["min_gap"] <= worst + 0.5, (dt, worst, sim.counters()["min_gap"])


def test_admission_waits_for_a_rear_still_over_the_entry_point(ts):
    """A vehicle longer than its entry lane still covers the entry point after its front has moved on (across the stop
    line, or from a short feeder onto a flare). The next arrival must wait outside until that rear has cleared. Codex
    review of PR 41: on a 20 m approach a 36 m tram at 0.302 of the limit and a car 5 s behind it under continuous green
    gave min_gap -20.25 m; the car was admitted inside the tram's rear."""
    from trafficsim import sites
    v = 50 / 3.6
    fork = ts.Site(name="short feeder", groups=["a", "b"], lanes=[
        {"name": "feed", "kind": sites.FEED, "len": 10.0, "vmax": v},
        {"name": "in_a", "kind": sites.APPROACH, "len": 60.0, "vmax": v, "up": 0},
        {"name": "in_b", "kind": sites.APPROACH, "len": 60.0, "vmax": v, "up": 0},
        {"name": "out_a", "kind": sites.EXIT, "len": 100.0, "vmax": v},
        {"name": "out_b", "kind": sites.EXIT, "len": 100.0, "vmax": v}],
        moves=[{"name": "a", "from": 1, "to": 3, "group": 0, "box": 15.0},
               {"name": "b", "from": 2, "to": 4, "group": 1, "box": 15.0}])
    cases = [(sites.single_lane(l_in=20.0), 0, 0), (fork, 0, 1)]   # a 20 m approach; a 10 m feeder ahead of a split
    for site, m_tram, m_car in cases:
        for dt in (2.0, 5.0, 10.0):
            sim = ts.Sim(site)
            cmd = np.zeros((400, len(site.groups)), int)
            for m in {m_tram, m_car}:
                g = site.moves[m]["group"]
                sim.force_signal(g, ts.GREEN)
                cmd[:, g] = 1
            sim.add_arrivals(ts.arrivals(np.array([0.0]), m_tram, ts.P1_CLASSES[ts.TRAM], v0f=0.302))
            sim.add_arrivals(ts.arrivals(np.array([dt]), m_car, ts.P1_CLASSES[ts.CAR]))
            sim.run(cmd, record_det=False)
            c = sim.counters()
            assert len(sim.records()) == 2, (site.name, dt)
            assert c["min_gap"] > 0.0, (site.name, dt, c["min_gap"])
            assert c["ledger_ok"] == 1 and c["emergency"] == 0, (site.name, dt, c)


def test_browser_build_matches_its_sources():
    """The committed sp_env.wasm (site/public/instruments/signalpilot) was built from today's C. CI has no emscripten,
    so a change to trafficsim.h, sp_core.h, sp_site.h, sp_lib.c or sp_wasm.c must come with a rebuild
    (python shared/traffic/wasm/build.py); npm test then checks the module against the Python harness bit for bit."""
    import hashlib
    rec = json.loads((TRAFFIC / "wasm" / "build.json").read_text())
    for rel, sha in rec["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, f"{rel} changed since the wasm build: rebuild"
    wasm = (ROOT / rec["output"]).read_bytes()
    assert len(wasm) == rec["bytes"] and hashlib.sha256(wasm).hexdigest() == rec["sha256"]


def test_exam_baselines_and_clairvoyant_at_horizon_zero():
    """The exam's extra baselines (shared/traffic/puffer/baselines.py; rule: puffer/rungs/exam_rule.md) run under the
    shield with no conflict or illegal request; the committed Webster plans are what baselines.py computes; and the
    clairvoyant reference's per-step export (sp_oracle.c spo_decide) with a 0 s horizon is the actuated controller,
    action for action."""
    puffer = TRAFFIC / "puffer"
    if str(puffer) not in sys.path:
        sys.path.insert(0, str(puffer))
    import baselines as B
    import spenv
    try:
        spenv.lib()
        import oracle as O
        O.lib()
    except Exception as e:  # no compiler
        pytest.skip(f"the SignalPilot env could not be built: {e}")
    plans = json.loads((puffer / "rungs" / "exam_webster_plan.json").read_text(encoding="utf-8"))["plans"]
    for (w, h), v in B.webster_plans().items():
        assert plans[f"{'weekend' if w else 'weekday'} {h:02d}:00"] == json.loads(json.dumps(v))
    v3 = json.loads((puffer / "rungs" / "val_shield3.json").read_text(encoding="utf-8"))
    shield = {"tram_checkin_m": 220.0, "tram_north_m": 20.0, "episode_s": 1800, "hour": 8}
    for ctl in (B.Webster(), B.EqualSplits(), B.MaxPressure(slot=10)):
        env = spenv.Env(seed=11, **shield)
        o, m = env.reset()
        d = False
        while not d:
            o, m, r, d = env.step(ctl(env, m))
        s = env.stats()
        assert s["n_exit"] > 100 and s["conflicts"] + s["ig_violations"] == 0 and s["illegal"] == 0, (ctl, s)
    acts = []
    for ctl in (B.Actuated(v3["actuated_gap_s"], v3["actuated_max_scale"]),
                O.Clairvoyant(0, O.params(v3["actuated_gap_s"], v3["actuated_max_scale"]))):
        env = spenv.Env(seed=12, **shield)
        o, m = env.reset()
        a, d = [], False
        while not d:
            a.append(ctl(env, m))
            o, m, r, d = env.step(a[-1])
        acts.append(a)
    assert acts[0] == acts[1]
