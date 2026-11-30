# source before running arms_common scripts: one thread, numba cache, paths (harness + streamheat + arms_common)
export ML_RATCHET_WATER=/home/claude/water
export WATERSHED_ROOT=/home/claude/water
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/home/claude/wtemp/arms_common/.numba
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/claude/wtemp:/home/claude/wtemp/harness:/home/claude/wtemp/streamheat:/home/claude/wtemp/arms_common
