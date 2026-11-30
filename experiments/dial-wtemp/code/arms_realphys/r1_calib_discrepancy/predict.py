"""r1_calib_discrepancy: predict.py (agent Rb). Physics extras from the batch only (arms_common/physics_shared.py);
the shared learner (arms_common/learner.py) in numpy. All logic in arms_realphys/common/rp.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = HERE
while not os.path.exists(os.path.join(d, 'arms_realphys', 'common', 'rp.py')):
    d = os.path.dirname(d)
    if d == '/':
        raise ImportError('arms_realphys/common/rp.py not found above ' + HERE)
sys.path.insert(0, os.path.join(d, 'arms_realphys', 'common'))


def _numba_memory_only():
    """Compile StreamHeat/WaterSim kernels in memory (numba cache=False), so predict time reads no on-disk numba cache
    (register.py audits every file opened at predict time; compiled caches are not part of the hashed artefact). Same
    workaround as arms_zero/p0_physics/predict.py. Numerics are unchanged (same kernels); costs one compile per process."""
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
import rp  # noqa: E402

predict, predict_many = rp.make_predict(HERE)
