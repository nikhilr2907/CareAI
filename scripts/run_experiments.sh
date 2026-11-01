#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
PRESET=${PRESET:-Smoke}
case "$PRESET" in
    Smoke) default_iterations=1; default_rollout=8; default_eval=8; default_seeds=123 ;;
    Pilot) default_iterations=10; default_rollout=256; default_eval=512; default_seeds='123 124 125' ;;
    Full) default_iterations=20; default_rollout=2048; default_eval=2880; default_seeds='123 124 125' ;;
    *) echo 'PRESET must be Smoke, Pilot, or Full' >&2; exit 1 ;;
esac
ITERATIONS=${ITERATIONS:-$default_iterations}
ROLLOUT_STEPS=${ROLLOUT_STEPS:-$default_rollout}
EVAL_STEPS=${EVAL_STEPS:-$default_eval}
EVAL_SEEDS=${EVAL_SEEDS:-$default_seeds}
TRAIN_SEED=${TRAIN_SEED:-17}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/experiments}
DISABLE_OPTIONAL_TRANSFORMERS=${DISABLE_OPTIONAL_TRANSFORMERS:-1}
read -r -a configs <<< "${CONFIGS:-configs/small_demo_hospital.json configs/royal_london_inspired_large.json}"
read -r -a seeds <<< "$EVAL_SEEDS"
for seed in "${seeds[@]}"; do
    if [[ "$seed" == "$TRAIN_SEED" ]]; then
        echo 'EVAL_SEEDS must be held out from TRAIN_SEED' >&2
        exit 1
    fi
done
common=(--device "${DEVICE:-cpu}" --cpu-threads "${CPU_THREADS:-1}" --hidden-dim 64
    --max-episode-time "${MAX_EPISODE_TIME:-inf}"
    --stochastic-tasks-per-hour "${STOCHASTIC_TASKS_PER_HOUR:-0}"
    --feature-mode "${FEATURE_MODE:-full}"
    --domain-randomization "${DOMAIN_RANDOMIZATION:-disabled}"
    --telemetry-noise "${TELEMETRY_NOISE:-enabled}"
    --movement-failures "${MOVEMENT_FAILURES:-enabled}")
case "$DISABLE_OPTIONAL_TRANSFORMERS" in
    1) common+=(--disable-optional-transformers) ;;
    0) ;;
    *) echo 'DISABLE_OPTIONAL_TRANSFORMERS must be 0 or 1' >&2; exit 1 ;;
esac
mkdir -p "$OUTPUT_ROOT"
run_dir="$OUTPUT_ROOT/$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$run_dir"
printf 'Preset=%s; optional transformers disabled=%s; output=%s\n' "$PRESET" "$DISABLE_OPTIONAL_TRANSFORMERS" "$run_dir"
printf 'PRESET=%s\nITERATIONS=%s\nROLLOUT_STEPS=%s\nEVAL_STEPS=%s\nTRAIN_SEED=%s\nEVAL_SEEDS=%s\nDISABLE_OPTIONAL_TRANSFORMERS=%s\n' \
    "$PRESET" "$ITERATIONS" "$ROLLOUT_STEPS" "$EVAL_STEPS" "$TRAIN_SEED" "$EVAL_SEEDS" "$DISABLE_OPTIONAL_TRANSFORMERS" > "$run_dir/settings.txt"

for config in "${configs[@]}"; do
    name=$(basename "$config" .json)
    config_dir="$run_dir/$name"
    mkdir "$config_dir"
    robot_args=()
    if [[ "$name" == small_demo_hospital && -n "${SMALL_NUM_ROBOTS:-}" ]]; then
        robot_args=(--num-robots "$SMALL_NUM_ROBOTS")
    elif [[ "$name" == royal_london_inspired_large && -n "${FULL_NUM_ROBOTS:-}" ]]; then
        robot_args=(--num-robots "$FULL_NUM_ROBOTS")
    fi
    "$PYTHON" scripts/run_experiment.py train --config "$config" \
        --output-dir "$config_dir/train" --seed "$TRAIN_SEED" \
        --iterations "$ITERATIONS" --rollout-steps "$ROLLOUT_STEPS" \
        "${common[@]}" "${robot_args[@]}" 2>&1 | tee "$config_dir/train.log"
    checkpoint="$config_dir/train/checkpoints/gapo_final.pth"
    [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
    for seed in "${seeds[@]}"; do
        "$PYTHON" scripts/run_experiment.py baseline --config "$config" \
            --output-dir "$config_dir/baseline_seed$seed" --seed "$seed" \
            --eval-steps "$EVAL_STEPS" "${common[@]}" "${robot_args[@]}" \
            2>&1 | tee "$config_dir/baseline_seed$seed.log"
        "$PYTHON" scripts/run_experiment.py policy --config "$config" \
            --output-dir "$config_dir/policy_seed$seed" --seed "$seed" \
            --eval-steps "$EVAL_STEPS" --checkpoint "$checkpoint" \
            "${common[@]}" "${robot_args[@]}" 2>&1 | tee "$config_dir/policy_seed$seed.log"
    done
done
"$PYTHON" scripts/summarize_experiments.py "$run_dir" 2>&1 | tee "$run_dir/summary.log"
