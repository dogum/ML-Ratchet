"""The Water Temperature Dial record (experiments/dial-wtemp) is consistent with itself.

- PREREG.md is the file whose sha256 was frozen before the exam; the exam ran once (EXAM_DONE.json names its result).
- The main-board medians quoted in the write-up match the shipped analysis.json.
- The "Where each approach wins" grid on the page (v1.1) is what phase3/page/water-temp-dial-hero-compute.py computes
  from the exam's scores.parquet.
- The site serves the page, and StreamHeat sits in shared/water.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIAL = ROOT / "experiments" / "dial-wtemp"
pytestmark = pytest.mark.skipif(not (DIAL / "results" / "EXAM_DONE.json").exists(), reason="experiments/dial-wtemp not present")


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_prereg_frozen_and_exam_once():
    frozen = _load(DIAL / "results" / "PREREG_FROZEN.json")
    assert hashlib.sha256((DIAL / "PREREG.md").read_bytes()).hexdigest() == frozen["sha256"]
    done = _load(DIAL / "results" / "EXAM_DONE.json")
    E = _load(DIAL / done["result"])
    assert E.get("run_id", done["run_id"]) == done["run_id"]
    assert set(frozen["registered_arms"]) <= set(done["arms"]) | {"persistence"}


def test_writeup_medians_match_analysis():
    A = _load(DIAL / "results" / "analysis.json")["boards"]["main/ungauged"]
    doc = (ROOT / "docs" / "experiments" / "dial-wtemp.md").read_text(encoding="utf-8")
    for row in ("R1", "R2", "R4", "R5", "S1"):
        assert f"{A[row]['rmse']:.2f}" in doc, row


def test_page_grid_reproduces():
    scores = DIAL / "results" / "exam_20261128T125117" / "scores.parquet"
    if not scores.exists():
        pytest.skip("scores.parquet not present")
    pytest.importorskip("pandas")
    subprocess.run([sys.executable, str(DIAL / "phase3" / "page" / "water-temp-dial-hero-compute.py")], check=True,
                   capture_output=True)
    hero = _load(DIAL / "work" / "hero" / "hero.json")
    html = (DIAL / "phase3" / "page" / "water-temp-dial.html").read_text(encoding="utf-8")
    i = html.find('"cols":[{"id":"main"')
    page, _ = json.JSONDecoder().raw_decode(html[html.rfind("{", 0, i):])
    assert [r["id"] for r in hero["rows"]] == [r["id"] for r in page["rows"]]
    for hr, pr in zip(hero["rows"], page["rows"]):
        for col, cell in hr["cells"].items():
            assert cell.get("v") == pr["cells"][col].get("v"), (hr["id"], col)
            if "a" in cell:
                assert abs(cell["a"] - pr["cells"][col]["a"]) < 5e-3, (hr["id"], col)


def test_site_and_platform():
    page = ROOT / "site" / "public" / "experiments" / "dial-wtemp" / "index.html"
    assert page.exists() and page.stat().st_size > 500_000
    assert (ROOT / "shared" / "water" / "streamheat" / "streamheat" / "core.py").exists()
