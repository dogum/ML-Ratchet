"""Shared helpers for the TrafficSim checks. Each check writes one JSON next to itself (LF endings)."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import trafficsim  # noqa: E402

OUT = Path(os.environ.get("TRAFFICSIM_CHECKS_OUT", HERE))


def write(name: str, obj: dict) -> Path:
    obj = {"check": name, "physics": trafficsim.VERSION, "date": time.strftime("%Y-%m-%d"),
           "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}", **obj}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    return p
