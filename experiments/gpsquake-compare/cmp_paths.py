"""Portable paths for experiments/gpsquake-compare/.

All large caches, trained checkpoints, and extracted banks go into work/ (git-ignored).
Reads frozen GPSQuake banks and real splits from models/gpsquake/work/.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GPSQUAKE_DIR = REPO / "models" / "gpsquake"
GPSQUAKE_TRAIN = GPSQUAKE_DIR / "training"

_WORK_ROOT = Path(os.environ.get("ML_RATCHET_WORK", "")) / "gpsquake-compare" if os.environ.get("ML_RATCHET_WORK") else HERE / "work"
_GQ_WORK_ROOT = Path(os.environ.get("ML_RATCHET_WORK", "")) / "gpsquake" if os.environ.get("ML_RATCHET_WORK") else GPSQUAKE_DIR / "work"


def work(*parts: str, mkdir: bool = False) -> Path:
    p = _WORK_ROOT.joinpath(*parts)
    if mkdir:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def gq_work(*parts: str) -> Path:
    return _GQ_WORK_ROOT.joinpath(*parts)


def results(*parts: str, mkdir: bool = False) -> Path:
    p = HERE.joinpath("results", *parts)
    if mkdir:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p
