#!/usr/bin/env bash
# Run inside a disposable GPU VM with just the committed Blink inputs.
set -euo pipefail
if [[ -n "${BLINK_EXPECT_GPU:-}" ]]; then
    nvidia-smi --query-gpu=name --format=csv,noheader | grep -w "$BLINK_EXPECT_GPU"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLINK_BACKEND=cuda BLINK_TEST_GPU=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h .
if ! command -v uv >/dev/null; then python -m pip install --quiet uv; fi
uv venv --python 3.12 --quiet work/env
py=work/env/bin/python
cuda=$(nvcc --version | sed -nE 's/.*release ([0-9]+).*/\1/p')
case "$cuda" in
    12|13) package="cupy-cuda${cuda}x" ;;
    *) echo "Unsupported NVIDIA toolkit $cuda"; exit 1 ;;
esac
uv pip install --quiet --python "$py" "$package" pytest certifi lz4 pillow \
    roman_datamodels==1.2.0 gwcs==1.0.4 asdf==6.0.0 astropy==8.0.3 scipy==1.18.1 numpy==2.5.5
export SSL_CERT_FILE=$("$py" -I -m certifi)
"$py" -I -c 'import cupy as cp; print("CuPy", cp.__version__, "runtime", cp.cuda.runtime.runtimeGetVersion())'
"$py" -I -m pytest -q tests/test_run3.py

# A fresh CPU reference and CUDA comparison precede any new search.
F=work/prep/f146_wfi07
R=work/baseline/wfi07
G=work/cuda/wfi07
"$py" -I pipeline/prep_remote.py 1083 pipeline/lists/f146_wfi07.list "$F" --workers "${BLINK_WORKERS:-3}"
"$py" -I pipeline/psf_width.py "$F"
"$py" -I pipeline/search.py "$F" "$R"
"$py" -I pipeline/vet.py "$F" "$R"
"$py" -I pipeline/reference.py "$R" --out work/wfi07_cpu.json
"$py" -I pipeline/search.py "$F" "$G" --cuda
"$py" -I pipeline/reference.py "$G" --cpu "$R" --out work/wfi07_cuda.json
