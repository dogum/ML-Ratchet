# source this before running any harness script (one thread, data root, numba cache)
export ML_RATCHET_WATER=/home/claude/water
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/home/claude/wtemp/harness/.numba
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/claude/wtemp:/home/claude/wtemp/harness${PYTHONPATH:+:$PYTHONPATH}
