"""Import WaterSim / WaterData from the sha-checked vendored copy (../vendor, see vendor/VENDOR.json)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(os.path.dirname(HERE), 'vendor')
os.environ.setdefault('ML_RATCHET_WATER', '/home/claude/water')    # WaterData root (read-only), contains data/proc
os.environ.setdefault('WATERSHED_ROOT', os.environ['ML_RATCHET_WATER'])
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(os.path.dirname(HERE), '.numba'))
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(k, '1')
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)
import watersim as ws  # noqa: E402


def wd():
    import waterdata
    return waterdata
