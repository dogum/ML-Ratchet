#!/usr/bin/env bash
# Link the SignalPilot env into a PufferLib checkout at the pinned commit, then build it.
#
#   shared/traffic/puffer/link.sh ~/src/PufferLib          # link, check the commit, build ./puffer
#   shared/traffic/puffer/link.sh ~/src/PufferLib --cpu    # the eval binary instead (no CUDA needed)
#
# On this PC the CUDA toolchain is the micromamba env `puffer` (nvcc 12.9, clang 19, ccache); no system CUDA:
#   export MAMBA_ROOT_PREFIX=~/micromamba; eval "$(micromamba shell hook -s bash)"; micromamba activate puffer
#   shared/traffic/puffer/link.sh ~/src/PufferLib-sp
#   cd ~/src/PufferLib-sp && LD_LIBRARY_PATH=$CONDA_PREFIX/lib ./puffer train
# build.sh links -lomp5 on Linux (Ubuntu's libomp-dev name); the env has libomp.so. When neither the system nor
# the env has libomp5.so, a link-time shim goes in $PUFFER/.sp_shim (nothing in the env or the system changes).
#
# PufferLib 5.0 compiles the env in from ocean/<env>/<env>.h and reads config/<env>.ini; there is no binding.c.
# sp_core.h includes ../../trafficsim/trafficsim.h, which resolves through the link to the repository's copy.
# Nothing is copied: the repository's files stay the only copy. Training is a separate, explicit step.
set -euo pipefail
PUFFER="${1:?usage: link.sh PUFFERLIB_DIR [build.sh flags]}"
shift || true
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIN="$(tr -d '[:space:]' < "$HERE/PUFFERLIB_COMMIT")"
HEAD="$(git -C "$PUFFER" rev-parse HEAD)"
if [ "$HEAD" != "$PIN" ]; then
    echo "PufferLib is at $HEAD, the env is pinned to $PIN: git -C $PUFFER checkout $PIN" >&2
    exit 1
fi
mkdir -p "$PUFFER/ocean"
ln -sfn "$HERE/signalpilot" "$PUFFER/ocean/signalpilot"
ln -sfn "$HERE/signalpilot/signalpilot.ini" "$PUFFER/config/signalpilot.ini"
echo "linked: $PUFFER/ocean/signalpilot -> $HERE/signalpilot (pinned $PIN)"
cd "$PUFFER"
if [ -n "${CONDA_PREFIX:-}" ] && [ ! -e "$CONDA_PREFIX/lib/libomp5.so" ] && [ -e "$CONDA_PREFIX/lib/libomp.so" ] \
        && ! ls /usr/lib/x86_64-linux-gnu/libomp5.so /usr/lib/libomp5.so >/dev/null 2>&1; then
    mkdir -p .sp_shim
    ln -sfn "$CONDA_PREFIX/lib/libomp.so" .sp_shim/libomp5.so
    export LIBRARY_PATH="$PUFFER/.sp_shim${LIBRARY_PATH:+:$LIBRARY_PATH}"
    echo "libomp5 shim: $PUFFER/.sp_shim/libomp5.so -> $CONDA_PREFIX/lib/libomp.so"
fi
./build.sh signalpilot "$@"
