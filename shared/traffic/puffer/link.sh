#!/usr/bin/env bash
# Link the SignalPilot env into a PufferLib checkout at the pinned commit, then build it.
#
#   shared/traffic/puffer/link.sh ~/src/PufferLib          # link, check the commit, build ./puffer
#   shared/traffic/puffer/link.sh ~/src/PufferLib --cpu    # the eval binary instead (no CUDA needed)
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
./build.sh signalpilot "$@"
