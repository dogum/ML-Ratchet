"""A1: data assimilation. An ensemble square-root Kalman filter on StreamHeat (gauged track, leads 1/3/7).

Per batch: (1) the shared StreamHeat physics run (arms_common/physics_shared.py: spec from the batch, observed
discharge, default thermal parameters) is unpacked into the kernel inputs (heatprep.py; re-stepping them reproduces
physics_shared's tw_phys exactly); (2) an ensemble of StreamHeat channel boxes is stepped one day at a time and
corrected every day by the observed water temperature (enkf_core.py), with an inflow-temperature anomaly and three
thermal parameters (SHADE, exchange surface NET, WIND_FN) in the state; (3) from each day's analysis the ensemble is
run 7 days ahead. The row-t forecast at lead L comes from the analysis of row t - L, so it uses
tw_obs[: n_warm + t - L + 1] only. All leads of one batch come from one filter pass (cached on the batch content).

Output: mean = ensemble mean; quantiles Gaussian with variance = ensemble variance + SIG_O^2 (observation error),
times a widen-only band factor per lead fitted on dev (hyper.json band_scale), floored at 0 degC. Settings: hyper.json (the released rung). No training, no real-train labels.
"""
import hashlib
import json
import os
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _numba_memory_only():
    """Compile StreamHeat/WaterSim/filter kernels in memory only (numba cache=False), so predict time reads no on-disk
    numba cache files (register.py audits every file opened under /home/claude/wtemp; compiled caches are not part of
    the hashed artefact). Same pattern as arms_zero/p0_physics. Costs a one-off compile per process. Numerically
    identical to the cached kernels. Only acts if StreamHeat is not loaded yet."""
    if 'watersim' in sys.modules or 'streamheat' in sys.modules:
        return
    import numba
    if getattr(numba.njit, '_memory_only', False):
        return
    _orig = numba.njit

    def njit(*a, **kw):
        kw['cache'] = False
        return _orig(*a, **kw)
    njit._memory_only = True
    numba.njit = njit


_numba_memory_only()
import heatprep  # noqa: E402
import enkf_core  # noqa: E402

with open(os.path.join(HERE, 'hyper.json')) as _f:
    HP = json.load(_f)
Z = {'q05': -1.6448536269514722, 'q25': -0.6744897501960817, 'q50': 0.0, 'q75': 0.6744897501960817,
     'q95': 1.6448536269514722}
CACHE_MAX = 64            # batches kept (the dev gate and the exam loop over basins inside each lead)
_CACHE = OrderedDict()


def _key(b):
    h = hashlib.sha256()
    for k in ('tw_obs', 'forcing', 'q_mm', 'q_cms', 'attrs', 'static', 'dates'):
        v = b.get(k)
        if v is not None:
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
    h.update(repr((b.get('uid'), b.get('lat'), b.get('lon'), b['n_warm'], b['n_target'])).encode())
    return h.hexdigest()


def _filtered(b):
    k = _key(b)
    if k not in _CACHE:
        pp = heatprep.prep(b)
        y = np.asarray(b['tw_obs'], float)
        _CACHE[k] = enkf_core.filter_batch(pp, y, HP)
        while len(_CACHE) > CACHE_MAX:
            _CACHE.popitem(last=False)
    return _CACHE[k]


def predict(batch, member='k0'):
    nw, nt = int(batch['n_warm']), int(batch['n_target'])
    L = int(batch.get('lead') or 0)
    if batch.get('protocol') != 'gauged' or not 1 <= L <= enkf_core.HMAX:
        raise ValueError('A1 forecasts the gauged track only (leads 1..7)')
    r = _filtered(batch)
    rows = np.arange(nt) + nw - L                       # origin row of each target row
    m = r['fm'][rows, L - 1]
    v = r['fv'][rows, L - 1]
    if not (np.isfinite(m).all() and np.isfinite(v).all()):
        raise FloatingPointError('A1 produced a non-finite forecast')
    bs = HP.get('band_scale', 1.0)                     # widen-only factor per lead, fitted on dev (work/a1/widen.json)
    bs = float(bs[str(L)]) if isinstance(bs, dict) else float(bs)
    sd = np.sqrt(v + float(HP.get('sig_o', enkf_core.DEFAULT['sig_o'])) ** 2) * bs
    out = {q: np.maximum(m + z * sd, 0.0) for q, z in Z.items()}
    out['mean'] = np.maximum(m, 0.0)
    return out


def predict_many(batches, member='k0'):
    return [predict(b, member) for b in batches]
