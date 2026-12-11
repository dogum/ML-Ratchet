"""The blind transit sweep (experiments/transit-sweep): the box search finds what is there, and with the released
TransitNet it recovers a real planet and rejects a real false positive from the bundled examples, with no ephemeris given.

numpy only, about 10 s. The torch path is compared with numpy when torch is installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SW = ROOT / "experiments" / "transit-sweep"
pytestmark = pytest.mark.skipif(not (SW / "sweep.py").exists(), reason="experiments/transit-sweep not present")


@pytest.fixture(scope="module")
def sweep():
    sys.path.insert(0, str(SW))
    try:
        import sweep as s
        yield s
    finally:
        sys.path.remove(str(SW))


def synthetic(seed=0, depth=800e-6):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 27, 2 / 1440)
    t = t[(t < 12.5) | (t > 14.2)]                       # the mid-sector gap
    f = 1 + 250e-6 * rng.normal(size=len(t))
    P, T0, dur = 3.7213, 1.234, 2.2 / 24
    f[np.abs((t - T0 + 0.5 * P) % P - 0.5 * P) < dur / 2] -= depth
    return t, f, P, T0, dur


def test_box_search_recovers_an_injected_box_and_stays_quiet_on_noise(sweep):
    bls = sweep.bls
    t, f, P, T0, dur = synthetic()
    per = bls.period_grid(np.ptp(t), pmin=2.0, pmax=8.0)
    pk = bls.peak(bls.search(t, f, per), per)
    assert abs(pk["period"] / P - 1) < 0.002
    assert abs((pk["t0"] - T0 + 0.5 * P) % P - 0.5 * P) < dur / 2
    assert 0.5 * dur < pk["dur"] < 2 * dur and 600e-6 < pk["depth"] < 900e-6
    assert pk["snr"] > 40 and pk["sde"] > 10
    t, f, *_ = synthetic(depth=0.0)
    assert bls.peak(bls.search(t, f, per), per)["snr"] < sweep.VET_SNR      # white noise is not sent to the vetter


def test_torch_path_matches_numpy(sweep):
    pytest.importorskip("torch")
    t, f, *_ = synthetic()
    per = sweep.bls.period_grid(np.ptp(t), pmin=3.0, pmax=5.0)
    a, b = sweep.bls.search(t, f, per), sweep.bls.search(t, f, per, device="cpu")
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-9, atol=1e-12)


def example(sweep, name, sector=0):
    z = np.load(ROOT / "models" / "transitnet" / "examples" / f"{name}.npz")
    m = json.loads(str(z["meta"]))
    j = sector
    f = z[f"f{j}"].astype(float)
    return [dict(t=z[f"t{j}"].astype(float), f=f / np.median(f), c1=z[f"c1{j}"].astype(float),
                 c2=z[f"c2{j}"].astype(float), sector=j, hdr=m["star"])], m


# TOI-270's first bundled sector holds two transits of planet c, one short of the rule; its third holds enough.
@pytest.mark.parametrize("name, sector, is_candidate", [("toi270c", 2, True), ("toi270c", 0, False), ("toi617", 0, False)])
def test_blind_search_then_transitnet_on_a_real_star(sweep, name, sector, is_candidate):
    secs, m = example(sweep, name, sector)
    pk = sweep.find(secs)
    assert sweep.same_period(pk["period"], m["period"]), (pk["period"], m["period"])
    assert pk["snr"] >= sweep.VET_SNR
    row = dict(found=pk, vet=sweep.vet(sweep.tn.TransitNet(), secs, pk))
    assert sweep.passes(row) is is_candidate, row["vet"]


def test_the_rule_in_the_readme_is_the_rule_in_the_code(sweep):
    txt = (SW / "README.md").read_text(encoding="utf-8")
    assert f"SNR {sweep.VET_SNR:g} or more" in txt
    assert f"at least {sweep.RULE['snr_min']:g}" in txt and f"at least {sweep.RULE['ntr_min']} transits" in txt
    assert f"at least {sweep.RULE['p_planet_min']:g}" in txt
