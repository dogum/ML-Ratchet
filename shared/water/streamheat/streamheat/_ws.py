"""Import WaterSim / WaterData from the sha-checked vendored copy (../vendor, see vendor/VENDOR.json)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(os.path.dirname(HERE), 'vendor')
_SHARED_WATER = os.path.dirname(os.path.dirname(HERE))   # shared/water in the repository
os.environ.setdefault('ML_RATCHET_WATER', _SHARED_WATER)    # WaterData root, contains data/proc
os.environ.setdefault('WATERSHED_ROOT', os.environ['ML_RATCHET_WATER'])
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(os.path.dirname(HERE), '.numba'))
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(k, '1')
# In the ML Ratchet repository StreamHeat sits at shared/water/streamheat, next to shared/water/watersim (package in
# watersim/watersim) and shared/water/waterdata (the package itself). Use those when present; otherwise the vendored
# byte copy in ../vendor (VENDOR.json pins both to the repo state of 2026-11-22).
_SHARED = os.path.dirname(os.path.dirname(HERE))
_REPO = [os.path.join(_SHARED, 'watersim'), _SHARED]
_paths = _REPO if os.path.exists(os.path.join(_REPO[0], 'watersim', '__init__.py')) else [VENDOR]
for _p in reversed(_paths):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import watersim as ws  # noqa: E402


def wd():
    import waterdata
    return waterdata
