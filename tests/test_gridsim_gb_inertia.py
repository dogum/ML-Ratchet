"""GridSim physics 1.3 (opt-in, 11 Dec 2026): GB states take NESO's dev-year inertia level.

GridSim's GB states committed about 30 % too little inertia per MW of demand (backlog `gridsim-gb-inertia`, found by
LawFinder v1.0). GridPulse fixed it in its own wrapper (models/gridpulse/training/gpsim.py): every synchronous unit's
H and the state's extra inertia scaled by one factor to a NESO target. Physics 1.3 does the same inside
generate_states, with the target from a law fitted on the dev years 2019 and 2021 only
(shared/grid/checks/fit_gb_inertia.py). The default (1.1) must not move.

Fast tests: small batches of generate_states; the GridPulse comparison uses synthetic operating points, not data."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "shared" / "grid"
sys.path.insert(0, str(GRID / "gridsim"))
sys.path.insert(0, str(GRID))
GP_TRAINING = ROOT / "models" / "gridpulse" / "training"
HAVE_NESO = all((GRID / "data" / "proc" / "frequency" / "GB" / f).exists()
                for f in ("inertia.parquet", "genmix.parquet"))


@pytest.fixture(autouse=True)
def _default_physics(monkeypatch):
    monkeypatch.delenv("GRIDSIM_PHYSICS", raising=False)


def _law(p, s):
    return p["a_s"] - p["b_s"] * np.asarray(s)


def test_default_states_unchanged():
    """Physics 1.1 (the default) gives the same states as before 1.3 existed: values recorded from the code of
    10 Dec 2026 (generate_states(10, seed=5)), to 1e-12."""
    import gridsim as gs
    st, L, lab = gs.generate_states(10, seed=5)
    assert lab.system.tolist() == ["GB", "GB", "GB", "GB", "ERCO", "GB", "GB", "ERCO", "ERCO", "GB"]
    E = [193375.85504003472, 250354.07322569442, 19887.7942344417, 16141.60648544753, 22804.234033015902,
         100986.0434445253, 79307.3408437143, 73832.37214664245, 177311.39879567752, 63615.73298575076]
    Hx = [21735.60407512905, 17575.82715547951, 2442.109493418194, 862.8939941727152, 1747.4499913466284,
          1100.8345645460647, 9338.048772422291, 538.3327914078967, 12487.97646777101, 4370.385989206549]
    Ls = [448.2798199527416, 808.8683119379205, 439.86510514008086, 368.9963367300042, 603.9212828800319,
          1161.6832493564928, 815.0401584493745, 531.0142367122904, 800.6973095152542, 876.4577419691211]
    assert lab.inertia_MWs.tolist() == pytest.approx(E, rel=1e-12)
    assert [s["H_extra_MWs"] for s in st] == pytest.approx(Hx, rel=1e-12)
    assert L == pytest.approx(Ls, rel=1e-12)
    assert [len(s["units"]) for s in st] == [326, 278, 34, 58, 19, 139, 49, 36, 116, 56]
    assert float(lab.governor_headroom_MW.sum()) == pytest.approx(15927.704235156709, rel=1e-12)
    assert [gs.inertia_MWs(s) for s in st] == pytest.approx(E, rel=1e-12)


def test_default_and_older_versions_identical():
    """No argument, $GRIDSIM_PHYSICS unset, 1.1 and 1.2 give identical states (1.2 changes only gridsim.market)."""
    from gridsim import generator
    a = generator.generate_states(6, seed=8)
    for v in ("1.1", "1.2"):
        b = generator.generate_states(6, seed=8, version=v)
        assert a[0] == b[0] and a[1] == b[1] and a[2].equals(b[2])
    assert not generator.gb_inertia_enabled() and not generator.gb_inertia_enabled("1.2")
    assert generator.gb_inertia_enabled("1.3")


def test_physics_1_3_changes_only_gb_inertia():
    """Under 1.3 each GB state is its 1.1 state with every synchronous H and H_extra scaled by one factor k;
    ERCOT states and every other label are unchanged (1.3's scatter has its own random stream)."""
    from gridsim import generator
    from gridsim.frequency import inertia_MWs
    a = generator.generate_states(8, seed=4, version="1.1")
    b = generator.generate_states(8, seed=4, version="1.3")
    assert a[1] == b[1]
    n_gb = 0
    for s1, s3 in zip(a[0], b[0]):
        if s1["region"] != "GB":
            assert s1 == s3
            continue
        n_gb += 1
        k = inertia_MWs(s3) / inertia_MWs(s1)
        assert k > 1.0
        assert s3["H_extra_MWs"] == pytest.approx(s1["H_extra_MWs"] * k, rel=1e-12)
        for u1, u3 in zip(s1["units"], s3["units"]):
            if u1["tech"] in generator.SYNC_TECHS:
                assert u3["H_s"] == pytest.approx(u1["H_s"] * k, rel=1e-12)
            else:
                assert u3["H_s"] == u1["H_s"]
            assert {x: y for x, y in u1.items() if x != "H_s"} == {x: y for x, y in u3.items() if x != "H_s"}
        assert {x: y for x, y in s1.items() if x not in ("units", "H_extra_MWs")} == \
               {x: y for x, y in s3.items() if x not in ("units", "H_extra_MWs")}
    assert n_gb >= 3
    other = [c for c in a[2].columns if c not in ("inertia_MWs", "inertia_s_per_demand")]
    assert a[2][other].equals(b[2][other])
    assert a[2][a[2].system == "ERCO"].equals(b[2][b[2].system == "ERCO"])
    assert [inertia_MWs(s) for s in b[0]] == pytest.approx(b[2].inertia_MWs.tolist(), rel=1e-12)


def test_physics_1_3_level_follows_the_dev_law():
    """GB inertia per MW of demand = (a - b s) exp(sigma z); about 1.45x the 1.1 level; aggregation keeps it."""
    from gridsim import generator
    from gridsim.frequency import inertia_MWs
    p = generator.gb_inertia_params()
    st, _, lab = generator.generate_states(24, seed=21, systems=("GB",), version="1.3", aggregate=True)
    r = lab.inertia_s_per_demand.values / _law(p, lab.ibr_share.values)
    assert np.all(np.abs(np.log(r)) < 4.5 * p["sigma_log"])
    assert abs(np.median(np.log(r))) < 0.04
    assert [inertia_MWs(s) for s in st] == pytest.approx(lab.inertia_MWs.tolist(), rel=1e-12)
    old = generator.generate_states(24, seed=21, systems=("GB",), version="1.1")[2]
    assert 1.25 < np.median(lab.inertia_MWs / old.inertia_MWs) < 1.8


def test_environment_switch(monkeypatch):
    """GRIDSIM_PHYSICS=1.3 turns it on like 1.2's switch; calibration and outage defaults stay 1.1's; 1.3 keeps 1.2's
    real-time scarcity layer (versions are cumulative)."""
    from gridsim import fleet, generator, market
    monkeypatch.setenv("GRIDSIM_PHYSICS", "1.3")
    assert fleet.physics_version() == "1.3" and generator.gb_inertia_enabled()
    assert fleet.calibration("1.3") == fleet.calibration("1.1")
    assert fleet.OUTAGE_DEFAULTS["1.3"] == fleet.OUTAGE_DEFAULTS["1.1"]
    assert market.enabled("1.3")
    a = generator.generate_states(3, seed=2, systems=("GB",))
    b = generator.generate_states(3, seed=2, systems=("GB",), version="1.3")
    assert a[0] == b[0] and a[2].equals(b[2])
    monkeypatch.setenv("GRIDSIM_PHYSICS", "9.9")
    with pytest.raises(ValueError):
        fleet.physics_version()


def test_packaged_law_is_a_dev_fit():
    """The law's file: fitted on 2019 and 2021 only; NESO's dev level ~7 s per MW at the dev median share."""
    from gridsim import generator
    d = json.load(open(generator.GB_INERTIA_FILE))
    assert d["version"] == "1.3" and "[2019, 2021]" in d["fitted_on"]
    assert sorted(d["by_year"]) == ["2019", "2021"]
    assert sorted(d["cross_year"]) == ["fit_2019_scored_on_2021", "fit_2021_scored_on_2019"]
    p = generator.gb_inertia_params()
    assert 9.0 < p["a_s"] < 10.0 and 6.0 < p["b_s"] < 8.0 and 0.03 < p["sigma_log"] < 0.1
    for y, v in d["by_year"].items():
        assert _law(p, v["median_s"]) == pytest.approx(v["median_k_s"], rel=0.03)


def _import_gpsim():
    """models/gridpulse/training/gpsim.py with its own `common` and `_paths`, without leaving them in sys.modules."""
    saved = {m: sys.modules.pop(m) for m in ("common", "_paths", "gpsim") if m in sys.modules}
    sys.path.insert(0, str(GP_TRAINING))
    try:
        return importlib.import_module("gpsim")
    finally:
        sys.path.remove(str(GP_TRAINING))
        for m in ("common", "_paths", "gpsim"):
            sys.modules.pop(m, None)
        sys.modules.update(saved)


def test_rescale_reproduces_gridpulse_wrapper():
    """GridPulse's sampler on synthetic NESO operating points (no data): rebuilding each of its states from the same
    generate_states state with gridsim.generator.rescale_inertia gives the same inertia in every technology group."""
    import gridsim as gs
    from gridsim import generator
    gp = _import_gpsim()
    assert gp.SYNC == set(generator.SYNC_TECHS)
    gp._GBOP = np.array([[30000.0, 210000.0, 0.30], [24000.0, 150000.0, 0.45], [38000.0, 260000.0, 0.20]])
    states, _, lab = gp.sample(6, seed=3, system="GB", version="p1", reuse=1)
    base, _, _ = gs.generate_states(6, seed=3, systems=("GB",))
    for i, st_gp in enumerate(states):
        b0 = base[i % len(base)]                       # as gpsim.sample reuses its base states
        st = gp._scale_state(b0, lab.demand_MW[i] / b0["load_MW"])
        st["units"] = [u for u in st["units"] if u["tech"] != "battery"]
        k = generator.rescale_inertia(st, lab.inertia_MWs[i])
        assert k > 0
        assert gs.inertia_MWs(st) == pytest.approx(lab.inertia_MWs[i], rel=1e-12)
        assert st["H_extra_MWs"] == pytest.approx(st_gp["H_extra_MWs"], rel=1e-9)
        ours = {u["tech"]: u["H_s"] * u["mva"] for u in gs.aggregate_units(st["units"], by=("tech",), f0=50.0)}
        theirs = {}
        for u in st_gp["units"]:
            theirs[u["tech"]] = theirs.get(u["tech"], 0.0) + u["H_s"] * u["mva"]
        theirs = {t: v for t, v in theirs.items() if t != "battery" or v}
        assert ours.keys() == theirs.keys()
        for t in ours:
            assert ours[t] == pytest.approx(theirs[t], rel=1e-9, abs=1e-6)


def test_gridpulse_sampler_unchanged_by_1_3(monkeypatch):
    """GridPulse's wrapper sets each state's inertia itself, so its states are the same under 1.1 and 1.3 (to
    rounding): adopting 1.3 changes nothing for it unless it drops its own rescale."""
    gp = _import_gpsim()
    gp._GBOP = np.array([[30000.0, 210000.0, 0.30], [24000.0, 150000.0, 0.45]])
    s1, e1, l1 = gp.sample(4, seed=7, system="GB", version="p1")
    monkeypatch.setenv("GRIDSIM_PHYSICS", "1.3")
    s3, e3, l3 = gp.sample(4, seed=7, system="GB", version="p1")
    assert e1 == e3
    for c in l1.columns:
        if l1[c].dtype.kind == "f":
            assert l3[c].tolist() == pytest.approx(l1[c].tolist(), rel=1e-12)
    for a, b in zip(s1, s3):
        assert [u["H_s"] for u in b["units"]] == pytest.approx([u["H_s"] for u in a["units"]], rel=1e-12)


def test_rescale_hits_its_target_and_leaves_ibr_alone():
    from gridsim import generator
    from gridsim.frequency import inertia_MWs, make_system_state
    st = make_system_state([dict(tech="gas_cc", MW=400, pmax_MW=500, H_s=5.0, mva=550),
                            dict(tech="nuclear", MW=1000, pmax_MW=1000, H_s=None, mva=1100),
                            dict(tech="wind", MW=300, pmax_MW=300, H_s=0.0, mva=300)],
                           load_MW=1700, region="GB", H_extra_MWs=500.0)
    E0 = inertia_MWs(st)
    assert E0 == pytest.approx(5.0 * 550 + 5.0 * 1100 + 500.0)
    k = generator.rescale_inertia(st, 1.5 * E0)
    assert k == pytest.approx(1.5) and inertia_MWs(st) == pytest.approx(1.5 * E0)
    assert st["units"][1]["H_s"] == pytest.approx(7.5)        # a unit without H_s is scaled from its default
    assert st["units"][2]["H_s"] == 0.0 and st["H_extra_MWs"] == pytest.approx(750.0)


@pytest.mark.skipif(not HAVE_NESO, reason="NESO inertia and generation mix not present (mlratchet data grid)")
def test_law_refits_from_dev_data():
    """Re-fitting on the NESO dev half hours gives the packaged law."""
    sys.path.insert(0, str(GRID / "checks"))
    try:
        fit = importlib.import_module("fit_gb_inertia")
    finally:
        sys.path.remove(str(GRID / "checks"))
    from gridsim import generator
    d = fit.dev_half_hours()
    assert sorted(d.year.unique()) == [2019, 2021]
    p, q = fit.fit(d), generator.gb_inertia_params()
    for k in ("a_s", "b_s", "sigma_log"):
        assert p[k] == pytest.approx(q[k], rel=1e-6)
