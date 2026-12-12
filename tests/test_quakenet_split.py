"""QuakeNet's v1 split is a committed file (recovered 12 Dec 2026); the original seeded draw must give its dev set."""
import json
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parents[1] / "models" / "quakenet" / "training" / "split_v1.json"


def test_split_file_counts_and_disjoint():
    s = json.loads(F.read_text())
    dev, exam, gone = set(s["dev"]), set(s["exam"]), set(s["picked_without_usable_record"])
    assert len(dev) == len(s["dev"]) == 40
    assert len(exam) == len(s["exam"]) == 1734
    assert len(gone) == 26
    assert not dev & exam and not gone & (dev | exam)
    assert s["counts"] == {"dev_events": 40, "dev_records": 74, "exam_events": 1734, "exam_records": 3105}
    rows = s["exam_records"]
    assert len(rows) == 3105
    assert {e for r in rows for e in r[0].split("|")} == exam
    assert ["us6000m0xl", "IU.POHA", 60.3] in rows  # the shipped example record


def test_original_draw_gives_the_dev_set():
    s = json.loads(F.read_text())
    ids = sorted(set(s["dev"]) | set(s["exam"]))
    drawn = set(np.random.default_rng(2026).choice(ids, 40, replace=False).tolist())
    assert drawn == set(s["dev"])
