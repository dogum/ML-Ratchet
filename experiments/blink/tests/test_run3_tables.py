"""Exercise the post-run audit on the published reports only."""
import csv
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"pipeline"))
import run3_tables as t
import run3_motion as motion


def test_saved_decisions_and_exports(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    reports = [t.read(p) for p in sorted(t.FOLDER.glob("wfi??.json"))]
    if not reports:
        pytest.skip("No completed detector reports")
    tracks, prior = t.tables(reports)
    assert len(tracks) == sum(len(r["objects"]) for r in reports)
    ids = {o["id"] for o in t.read("results/field_catalog.json")
           if o["det"] in {r["detector"] for r in reports}}
    assert [r["run2_id"] for r in prior] == sorted(ids)
    assert sorted(r["run2_id"] for r in prior if r["status"] == "found") == sorted(
        q["run2_id"] for q in tracks if q["direction"] == "west" and q["run2_id"])
    for name, rows in (("catalog.csv", tracks), ("recovery.csv", prior)):
        path = tmp_path/name
        t.write(path, rows)
        with path.open(newline="") as f:
            saved = list(csv.DictReader(f))
        assert saved == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
        if len(reports) == 18:
            assert path.read_bytes() == (t.FOLDER/name).read_bytes()


def test_recheck_thresholds_and_matches(monkeypatch):
    monkeypatch.chdir(ROOT)
    pilot = t.FOLDER/"wfi02.json"
    if not pilot.exists():
        pytest.skip("No pilot report")
    r = t.read(pilot)
    w = r["real"]["west"]
    w["candidates"][0]["nu"] = 6.499
    with pytest.raises(ValueError, match="Subthreshold"):
        t.audit(w, "west")
    w["candidates"][0]["nu"] = 6.5
    w["vetting"][0]["passed"] = not w["vetting"][0]["passed"]
    with pytest.raises(ValueError, match="Vetting"):
        t.audit(w, "west")
    e = r["real"]["east"]
    c = next(c for c in e["checks"] if c["confirmed"])
    c["null_p99"] = c["confirm_nu"]
    with pytest.raises(ValueError, match="Confirmation decision"):
        t.audit(e, "east")
    r = t.read(pilot)
    next(q for q in r["objects"] if q.get("run2_id") == "P1")["run2_id"] = "P2"
    with pytest.raises(ValueError, match="associations"):
        t.tables([r])


def test_motion_units_and_sky_orientation():
    def wcs(x, y):
        return 303. + x/3600, -y/3600
    source = dict(x=0, y=0, vx=2, vy=5, ra=303., dec=0.)
    assert motion.sky_rate(wcs, source) == [2., -5.]
    with pytest.raises(ValueError, match="Calibration"):
        motion.sky_rate(wcs, dict(source, ra=304.))
    # A non-coincidence should never ask for calibration data.
    reference = dict(radius_arcsec=8, known=[dict(ra=303.01, dec=0.)])
    assert not motion.screen([dict(objects=[source])], reference)["pairs"]
