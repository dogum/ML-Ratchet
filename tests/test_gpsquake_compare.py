"""Consistency checks for experiments/gpsquake-compare/ and docs/experiments/gpsquake-compare.md.

- PREREG.md SHA-256 matches prereg_log.json and results/exam_results.json.
- Locked GPSQuake v1.0 control in exam_results.json reproduces models/gpsquake/training/logs/exam.json.
- LightGBM -> pure-numpy mlratchet.gbm parity and exact TreeSHAP efficiency pass tolerances.
- Headline exam numbers in docs/experiments/gpsquake-compare.md match results/exam_results.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "gpsquake-compare"
DOC = ROOT / "docs" / "experiments" / "gpsquake-compare.md"
RES_PATH = EXP / "results" / "exam_results.json"

pytestmark = pytest.mark.skipif(not RES_PATH.exists(), reason="gpsquake-compare exam_results.json not present")


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def test_prereg_frozen_and_matches_exam():
    prereg = _load(EXP / "prereg_log.json")
    actual = hashlib.sha256((EXP / "PREREG.md").read_bytes()).hexdigest()
    assert actual == prereg["sha256"]
    res = _load(RES_PATH)
    assert res["prereg_sha256"] == actual
    assert res["n_exam"] == 258
    assert res["n_boot"] == 10000


def test_locked_v1_control_reproduces_published_exam():
    res = _load(RES_PATH)
    pub = _load(ROOT / "models" / "gpsquake" / "training" / "logs" / "exam.json")
    got = res["exam_metrics"]["gp_v1"]
    want = pub["results"]["gpsquake"]
    for key in ("macro_f1", "brier", "eq_horiz_vec_mae_mm", "sse_recall", "seas_far"):
        assert abs(float(got[key]) - float(want[key])) < 1e-4, key


def test_gbdt_numpy_parity_and_treeshap_efficiency():
    res = _load(RES_PATH)
    pre = res["preexam_summary"]
    for arm in ("gp_plus_gbdt", "gbdt_classical"):
        assert pre["training_info"][arm]["lgb_vs_numpy_parity"] < 1e-10
        assert pre["treeshap_dev"][arm]["max_efficiency_error"] < 1e-10


def test_writeup_numbers_match_exam_results():
    assert DOC.exists()
    doc = DOC.read_text(encoding="utf-8")
    em = _load(RES_PATH)["exam_metrics"]
    for arm in ("gp_v1", "gp_pure", "gp_plus_gbdt", "gp_plus_mlp", "gbdt_classical", "cnn1d_raw", "dial_real_only_classical", "dial_sim_pretrain_dev_ft"):
        assert f"{em[arm]['macro_f1']:.3f}" in doc, f"macro_f1 missing for {arm}"
        assert f"{em[arm]['eq_horiz_vec_mae_mm']:.2f}" in doc, f"eq_horiz_vec_mae_mm missing for {arm}"
