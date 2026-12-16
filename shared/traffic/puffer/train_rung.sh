#!/usr/bin/env bash
# Train one SignalPilot rung under the pinned PufferLib, then PufferLib's headless eval on the 1,024 val hours.
# The launcher r2-r6 were trained with, made portable (paths come from this file's location).
#
#   bash shared/traffic/puffer/train_rung.sh r6 --env.soft_cap_s=52
#
# Extra arguments go to both `puffer train` and `puffer eval`; signalpilot.ini holds the rest (shield v3, the
# reward's defaults). PUFFER_DIR is a PufferLib checkout at the pinned commit (default ~/src/PufferLib-sp). On this
# PC the CUDA toolchain is the micromamba env `puffer` (link.sh says how). Checkpoints and logs go to
# ~/sp_runs/<rung>; the checkpoint, its config, the training log and the eval are copied to
# shared/traffic/work/puffer/<rung>/ (git-ignored).
set -euo pipefail
NAME="${1:?usage: train_rung.sh RUNG [puffer args]}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUFFER="${PUFFER_DIR:-$HOME/src/PufferLib-sp}"
if [ -x "$HOME/.local/bin/micromamba" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
    eval "$("$HOME/.local/bin/micromamba" shell hook -s bash)"
    micromamba activate puffer
fi
bash "$HERE/link.sh" "$PUFFER" 2>&1 | tail -1      # checks the pin, links the env, builds ./puffer
cd "$PUFFER"
grep -n "tram_checkin_m\|tram_north_m\|soft_cap_s" config/signalpilot.ini
WORK="$HERE/../work/puffer/$NAME"
RUN="$HOME/sp_runs/$NAME"; rm -rf "$RUN"; mkdir -p "$RUN" "$WORK"
export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
s=$(date +%s)
timeout 1800 ./puffer train --base.checkpoint_dir="$RUN/ckpt" --base.log_dir="$RUN/logs" "$@" > "$RUN/train.txt" 2>&1 \
    || { echo "train failed"; tail -20 "$RUN/train.txt"; exit 1; }
echo "train $NAME exit 0 in $(( $(date +%s) - s )) s"
CK=$(ls -t $(find "$RUN/ckpt" -name '*.bin') | head -1); echo "checkpoint $CK"
cp "$CK" "$WORK/$NAME.bin"; cp "$RUN"/logs/*/*.ini "$WORK/${NAME}_config.ini" 2>/dev/null || true
cp "$RUN/train.txt" "$WORK/train_$NAME.txt"
s=$(date +%s)
timeout 600 ./puffer eval "$CK" --headless --env.seed=9000 --base.eval_episodes=1024 "$@" > "$WORK/eval_${NAME}_val.txt" 2>&1 \
    || echo "eval exit $?"
echo "eval $NAME done in $(( $(date +%s) - s )) s"
