"""Arm P0 (physics only, uncalibrated): StreamHeat with its default thermal parameters on the batch, through the
shared arms_common/physics_shared.py (spec_from_batch + observed discharge; the SAME physics channel R1/R2/R3/A1 use).
mean = the physics. Bands = mean + empirical quantiles of (Tw_obs - physics) on 600 std-bank training sims
(p0_bands.json, zero real labels), widened about the median offset by one factor >= 1 fitted on dev (widen-only;
1.0 = not widened). No learner, no real labels. Deterministic; numpy + StreamHeat (numba) at predict time."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = HERE
while not os.path.exists(os.path.join(d, 'arms_common', 'physics_shared.py')):
    d = os.path.dirname(d)
    if d == '/':
        raise ImportError('arms_common/physics_shared.py not found above ' + HERE)
sys.path.insert(0, os.path.join(d, 'arms_common'))


def _numba_memory_only():
    """Compile StreamHeat/WaterSim kernels in memory only (numba cache=False), so predict time reads no on-disk numba
    cache files (register.py audits every file opened under /home/claude/wtemp; compiled caches are not part of the
    hashed artefact). Costs a one-off compile per process (about 10-30 s). Only acts if StreamHeat is not loaded yet."""
    if 'watersim' in sys.modules or 'streamheat' in sys.modules:
        return
    try:
        import numba
    except ImportError:
        return
    if getattr(numba.njit, '_memory_only', False):
        return
    _orig = numba.njit

    def njit(*a, **kw):
        kw['cache'] = False
        return _orig(*a, **kw)
    njit._memory_only = True
    numba.njit = njit


_numba_memory_only()
import physics_shared as PS  # noqa: E402

with open(os.path.join(HERE, 'p0_bands.json')) as f:
    _B = json.load(f)
OFF = _B['offsets_degC']
WIDEN = float(_B.get('widen_factor', 1.0))
QK = ['q05', 'q25', 'q50', 'q75', 'q95']


def predict(batch, member='k0'):
    m = np.asarray(PS.p0_mean(batch), float)
    out = {'mean': np.maximum(m, 0.0)}
    c = OFF['q50']
    for k in QK:
        out[k] = np.maximum(m + c + WIDEN * (OFF[k] - c), 0.0)
    return out


def predict_many(batches, member='k0'):
    return [predict(b, member) for b in batches]
