"""Small numerical checks. No network, downloaded frames or catalogue fitting."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"pipeline"))
import run3
import run3_east as east
import run3_physics as p
import run3_report as report
import run3_search as search
from run3_vet import vet


def test_registration_and_grid():
    ref = search.read(ROOT/"results/run1/grid.json")
    m = search.read(ROOT/"results/run1/f146_wfi07_meta.json")
    assert p.registration(m["frames"]).tolist() == list(range(1, 24))
    assert p.grid(m["ecl_dir_px"], False).tolist() == ref["cells"]
    v = p.grid(m["ecl_dir_px"], True)
    assert len(v) == 2457
    speed = np.linalg.norm(v, axis=1)
    assert (speed <= 60).all() and (speed >= 1).all()
    assert (v @ m["ecl_dir_px"]/speed >= np.cos(np.deg2rad(25))).all()


def test_template_no_self_and_fallback():
    t = np.array(search.read(ROOT/"results/run1/grid.json")["t_hours"])
    assert [len(s) for s in p.templates(t)] == list(range(15, 8, -1)) + [8]*9 + list(range(9, 16))
    for i, s in enumerate(p.templates(np.arange(11)/60)):
        assert i not in s and len(s) == 8
    with pytest.raises(ValueError):
        p.templates(t[:8])


def test_masked_medians_weights_and_clip():
    rng = np.random.default_rng(5)
    s = rng.normal(size=(23, 21, 23)).astype("f")
    w = rng.uniform(0, 1, s.shape).astype("f")
    w[w < .3] = 0
    s[0, 0, 0] = 100
    w[0, 0, 0] = 1
    w[:, 5, 5] = 0
    sel = p.templates(np.arange(len(s))/12)
    a, b, _ = p.planes(s, w, sel)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    for i, rows in enumerate(sel):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(np.where(w[rows] > 0, s[rows], np.nan), axis=0)
        scale = np.sqrt(np.where(np.isfinite(m), w[i]/(1+np.pi/(2*len(rows))), 0))
        np.testing.assert_allclose(a[i], np.clip((s[i]-np.nan_to_num(m))*scale, -4, 4)*scale, atol=1e-6)
        np.testing.assert_allclose(b[i], scale**2, atol=1e-6)


def psf():
    y, x = np.mgrid[-26:27, -26:27]
    return np.exp(-(x*x + y*y)/(2*2.8**2))


def test_plants_and_trails():
    m = search.read(ROOT/"results/run1/f146_wfi07_meta.json")
    fake = p.plants(m, 26.98, 1090)
    assert fake == p.plants(m, 26.98, 1090)
    assert sum(q["east"] for q in fake) == 50 and len(fake) == 200
    for q in fake:
        assert (24 <= q["mag"] < 28) if q["east"] else (26.5 <= q["mag"] < 29)
        assert 26.98-2.5*np.log10(q["flux"]) == pytest.approx(q["mag"])
    assert p.kernel(psf(), [12., 0.], 294).shape == (7, 7)
    y, x = np.mgrid[-6:7, -6:7]
    k = p.stamp(psf(), [60., 0.], 294, (.35, -.25))
    assert k.sum() == pytest.approx(1.)
    assert np.sum(k*x) == pytest.approx(.35, abs=.01)
    assert np.sum(k*y) == pytest.approx(-.25, abs=.01)
    assert np.sum(k*x*x) > 3*np.sum(k*y*y)
    # Reconstruct a moving source from two separately injected row strips.
    data = np.zeros((11, 80, 80), dtype="f")
    t = np.linspace(-.5, .5, 11)
    args = (t, np.full(11, 294), psf(), [dict(x=40, y=39.4, vx=28, vy=18, flux=3)])
    p.inject(data, *args, 0)
    other = np.zeros_like(data)
    p.inject(other[:, :40], *args, 0)
    p.inject(other[:, 40:], *args, 40)
    np.testing.assert_allclose(data, other, atol=1e-6)
    np.testing.assert_allclose(data.sum((1, 2)), 3, atol=1e-6)


def test_vetting_halves_and_single_spike():
    t = np.linspace(-1, 1, 23)
    x = np.zeros((23, 50, 50), dtype="f")
    q = np.ones_like(x)
    for i, dx in enumerate(np.rint(t*8).astype(int)):
        x[i, 25, 25+dx] = 10
    c = dict(x=25, y=25, vx=8, vy=0)
    args = q, np.zeros((50, 50)), psf(), 294., t, 1.
    assert vet(c, x, *args)["passed"]
    x[1:] = 0
    assert not vet(c, x, *args)["passed"]


def test_completeness_is_monotone_and_reports_limits():
    obs = [dict(mag=j+.5, recovered=i<k) for j, k in enumerate([10, 4, 6, 0]) for i in range(10)]
    res = report.curve(obs, np.arange(5))
    assert res["m50"] == 2
    assert [b["fraction"] for b in res["bins"]] == [1., .5, .5, 0.]
    assert report.curve(obs[:10], np.arange(5))["m50"] is None
    assert report.curve([], np.arange(5))["m50"] is None


def test_threshold_and_edge():
    z = np.zeros((40, 40))
    z[9, 10], z[7, 25], z[28, 28] = 6.5, 90, 6.499
    c = search.peaks(z, np.zeros_like(z, int), np.array([[1, 2]]))
    assert [(r["x"], r["y"]) for r in c] == [(10, 9)]


def test_curve_geometry():
    east.A.load_observer(ROOT/"results/observer.json")
    center = np.array([2044., 2044.])
    ref = 61313.725625
    def wcs(x, y):
        return 303. + (x-2044)*.1089/3600, (y-2044)*.1089/3600
    tracks, radii = east.predict(wcs, center, [25., 0.], ref, ref+np.array([0., 5., 11.])/24)
    np.testing.assert_allclose(tracks[:, :, 0]-center, 0, atol=1e-5)
    delta = tracks[:, 24, 1] - center - (tracks[:, 24, 2]-center)*5/11
    assert np.linalg.norm(delta[0]) > 10*np.linalg.norm(delta[-1])
    assert np.all(np.diff(radii) > 0)
    v = np.array([3., 4.])
    sideways = east.sideways(v)
    assert sideways.shape == (60, 2)
    assert np.all((abs(sideways @ [-.8, .6]) >= 6) & (abs(sideways @ [-.8, .6]) <= 16))


def test_partial_report_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path/"results/run3"
    out.mkdir(parents=True)
    root = tmp_path/"work/run3/wfi07"
    (root/"frames").mkdir(parents=True)
    sample = {"detector": "wfi07", "recovery": {"found": [1], "missed": [], "left": []},
              "objects": [], "gate": {"passed": True}, "stamps": []}
    for m in ("real", "shuffle"):
        sample[m] = {d: dict(peaks=1, vetted=1, confirmed=1) for d in ("west", "east")}
    search.save(out/"wfi07.json", sample)
    summary = report.field(out)
    assert summary["slope"] is None and summary["passes_95_percent"] is None
    x = root/"frames/psi.npy"
    other = root/"frames/other.npy"
    x.touch()
    other.touch()
    run3.release("wfi07", root)
    assert x.exists()
    (root/".run3-scratch").write_text("wfi07")
    run3.release("wfi07", root)
    assert not x.exists() and other.exists()


@pytest.mark.skipif(os.environ.get("BLINK_TEST_GPU", os.environ.get("BLINK_METAL")) != "1",
                    reason="requires a supported GPU")
def test_gpu_trails_against_direct_cpu_filter():
    rng = np.random.default_rng(123)
    a, b = rng.normal(size=(6, 37, 48)).astype("f"), rng.uniform(.5, 2, (6, 37, 48)).astype("f")
    k = np.stack([p.kernel(psf(), [v, -5], 294) for v in (21, 32, 40, 55)]).astype("f")
    shifts = rng.integers(-3, 3, (len(k), len(a), 2))
    nu, win, flux = search.accelerator.stack(a, b, shifts, 10, 12, .01, k, batch=3)
    # Compare interior pixels to filtering every exposure before shifting.
    ref = []
    for filt, offsets in zip(k, shifts):
        sums = []
        for inputs, kernel in ((a, filt), (b, filt**2)):
            sums.append(sum(ndi.correlate(m, kernel, mode="constant")[10+y:22+y, 10+x:38+x]
                            for m, (x, y) in zip(inputs, offsets)))
        ref.append(sums[0]/np.sqrt(sums[1]))
    np.testing.assert_allclose(nu[:, 10:38], np.max(ref, 0), atol=5e-6)
    np.testing.assert_array_equal(win[:, 10:38], np.argmax(ref, 0))


def test_colab_usage_limits():
    import colab_pilot as colab
    assert colab.parse_usage("Current balance: 25.00 compute units\nUsage rate: 9.50/hr\nActive assignments: 1") == (25, 9.5, 1)
    with pytest.raises(RuntimeError):
        colab.parse_usage("Sign in")
    for rate in (0, 100, float("nan")):
        with pytest.raises(RuntimeError):
            colab.allowance(25, 25, 25, rate, 0)
    assert colab.allowance(25, 25, 25, 1, 0) == colab.MAX_SECONDS
    assert colab.allowance(25, 21, 20, 10, 1800) < 3*360
    assert colab.allowance(25, 25, 12, 1, 2) < 0
    assert colab.allowance(25, 25, 25, 1, colab.MAX_SECONDS) == 0
    compile(colab.REMOTE, "timer", "exec")
    compile(colab.JOB, "pilot", "exec")


@pytest.mark.parametrize("path", sorted((ROOT/"results/run3").glob("wfi[0-9][0-9].json")))
def test_portable_reports(path, monkeypatch):
    monkeypatch.chdir(ROOT)
    saved = search.read(path)
    report.validate(saved, path.stem)
    report.match_positions(saved["objects"])
    assert saved == search.read(path)
    saved["shuffle"]["west"]["permutation"].reverse()
    with pytest.raises(ValueError, match="exposure times"):
        report.validate(saved, path.stem)
    saved = search.read(path)
    saved["completeness"]["east"]["plants"].pop()
    with pytest.raises(ValueError, match="injection"):
        report.validate(saved, path.stem)
    if saved["objects"]:
        saved = search.read(path)
        saved["stamps"]["objects"][0]["images"][0] = "AA=="
        with pytest.raises(ValueError, match="image data"):
            report.validate(saved, path.stem)


def test_full_field_recovery_threshold(tmp_path):
    catalog = search.read(ROOT/"results/field_catalog.json")
    for d in run3.DETECTORS:
        ids = [o["id"] for o in catalog if o["det"] == d]
        group = {key: dict(peaks=0, vetted=0, confirmed=0) for key in ("west", "east")}
        data = dict(detector=d, objects=[], real=group, shuffle=group,
                    recovery=dict(found=ids, left=[], missed=[]))
        search.save(tmp_path/f"{d}.json", data)
    result = report.field(tmp_path)
    assert result["full_field"] and result["passes_95_percent"]
    # Six misses out of 118 is just below the preregistered limit.
    path = tmp_path/"wfi07.json"
    data = search.read(path)
    r = data["recovery"]
    r["missed"] = r["found"][:6]
    r["found"] = r["found"][6:]
    search.save(path, data)
    assert not report.field(tmp_path)["passes_95_percent"]
    r["left"].append(r["missed"].pop())
    search.save(path, data)
    result = report.field(tmp_path)
    assert result["passes_95_percent"] and result["recovery"]["fraction"] == pytest.approx(112/117)
    r["left"].clear()
    search.save(path, data)
    with pytest.raises(ValueError, match="118"):
        report.field(tmp_path)
