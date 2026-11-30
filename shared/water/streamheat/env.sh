# source before running StreamHeat scripts: one thread, a local numba cache, and the water data root. Paths resolve from
# this file, and a value the caller already exported wins. The cloud copy that ran the Dial (27-28 Nov 2026) set the
# same variables to that machine's folders (PLATFORM_NOTES.md).
SH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ML_RATCHET_WATER="${ML_RATCHET_WATER:-$(dirname "$SH")}"
export WATERSHED_ROOT="${WATERSHED_ROOT:-$ML_RATCHET_WATER}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$SH/.numba}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SH${PYTHONPATH:+:$PYTHONPATH}"
