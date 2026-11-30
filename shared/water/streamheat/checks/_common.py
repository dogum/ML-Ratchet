"""Shared helpers for the StreamHeat checks (paths, one-thread env, JSON output)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SH = os.path.dirname(HERE)      # shared/water/streamheat (checks/ sits inside it in the repository)
for p in (SH, os.path.join(SH, 'vendor')):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(SH, '.numba'))
import numpy as np  # noqa: E402
import streamheat as sh  # noqa: E402


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def write(name, obj):
    obj = {'written': time.strftime('%Y-%m-%d %H:%M'), 'streamheat_version': sh.__version__, **obj}
    path = os.path.join(HERE, name)
    with open(path, 'w') as f:
        json.dump(_clean(obj), f, indent=1)
    print('wrote', path)
    return path
