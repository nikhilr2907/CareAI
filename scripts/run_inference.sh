#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

checkpoint=${1:?Usage: bash scripts/run_inference.sh CHECKPOINT [OUTPUT_DIRECTORY]}
[[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
PYTHON=${PYTHON:-python}
run_dir=${2:-outputs/inference/$(date +%Y%m%d_%H%M%S)_$$}
mkdir -p "$run_dir"
config=${CONFIG:-configs/royal_london_inspired_large.json}
name=$(basename "$config" .json)
read -r -a seeds <<< "${EVAL_SEEDS:-123 124 125}"
common=(--config "$config" --eval-steps "${EVAL_STEPS:-2880}"
    --device "${DEVICE:-cpu}" --cpu-threads "${CPU_THREADS:-1}"
    --disable-optional-transformers)
for seed in "${seeds[@]}"; do
    for mode in baseline policy; do
        checkpoint_args=()
        [[ "$mode" != policy ]] || checkpoint_args=(--checkpoint "$checkpoint")
        "$PYTHON" scripts/run_experiment.py "$mode" "${common[@]}" \
            --seed "$seed" --output-dir "$run_dir/$name/${mode}_seed$seed" \
            "${checkpoint_args[@]}" 2>&1 | tee "$run_dir/${mode}_seed$seed.log"
    done
done
"$PYTHON" scripts/summarize_experiments.py "$run_dir"
