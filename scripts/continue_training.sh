#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

checkpoint=${1:?Usage: bash scripts/continue_training.sh CHECKPOINT}
[[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
PYTHON=${PYTHON:-python}
run_dir="${OUTPUT_ROOT:-outputs/continued_training}/$(date +%Y%m%d_%H%M%S)_$$"
config=${CONFIG:-configs/royal_london_inspired_large.json}
name=$(basename "$config" .json)
mkdir -p "$run_dir"
echo "Continuing from $checkpoint; output=$run_dir"
"$PYTHON" scripts/run_experiment.py train --config "$config" \
    --checkpoint "$checkpoint" --output-dir "$run_dir/$name/train" \
    --seed "${TRAIN_SEED:-18}" --iterations "${ITERATIONS:-20}" \
    --rollout-steps "${ROLLOUT_STEPS:-256}" --device "${DEVICE:-cpu}" \
    --cpu-threads "${CPU_THREADS:-1}" --disable-optional-transformers \
    2>&1 | tee "$run_dir/train.log"
CONFIG="$config" PYTHON="$PYTHON" bash scripts/run_inference.sh \
    "$run_dir/$name/train/checkpoints/gapo_final.pth" "$run_dir"
