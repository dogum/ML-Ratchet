# source before running StreamHeat scripts: one thread, local numba cache, WaterData root (read-only)
export ML_RATCHET_WATER=/home/claude/water
export WATERSHED_ROOT=/home/claude/water
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/home/claude/wtemp/streamheat/.numba
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/claude/wtemp/streamheat:/home/claude/wtemp/streamheat/vendor
