#!/usr/bin/env bash
set -euo pipefail

# GPU entry point for the official RoboLab-120 split, one seed per task.
# Set SPEC_METHOD=dflash to use the local DFlash2 checkpoint.
# Use the same SEED, SPEC_METHOD and RUN_NAME to resume an interrupted run.

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
source "$repo/b200/runtime.sh"
export WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
export SEED=${SEED:-0}
export SPEC_METHOD=${SPEC_METHOD:-none}
export RUN_NAME=${RUN_NAME:-robolab120_27brl_s${SEED}_${SPEC_METHOD}}
export MAX_RUNNING=${MAX_RUNNING:-1}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/policy/bin/python}

die() { printf 'RoboLab-120: %s\n' "$*" >&2; exit 1; }

[[ "$SEED" =~ ^(0|[1-9][0-9]*)$ ]] || die 'SEED must be a single non-negative integer.'
[[ "$RUN_NAME" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || die 'Invalid RUN_NAME.'
[[ "$MAX_RUNNING" =~ ^[1-9][0-9]*$ ]] || die 'MAX_RUNNING must be a positive integer.'
[[ -x "$RUA_HARNESS_PYTHON" ]] || die "Policy Python missing: $RUA_HARNESS_PYTHON"

export ROBOLAB_VAL="$repo/src/fast_rua/envs/rua_harness/configs/robolab_val.json"
log_dir="$repo/harness/logs"
results="$repo/harness/results/$RUN_NAME"
todo="$log_dir/$RUN_NAME.todo"

pending_episodes() {
    "$RUA_HARNESS_PYTHON" - "$ROBOLAB_VAL" "$results" "$SEED" <<'PY'
import json
import sys
from pathlib import Path

manifest, results, raw_seed = sys.argv[1:]
seed = int(raw_seed)
tasks = json.loads(Path(manifest).read_text())["env"]["task"]
if len(tasks) != 120 or len(set(tasks)) != 120:
    raise SystemExit("Expected 120 distinct tasks in the official RoboLab split.")

completed = set()
for path in Path(results).glob("*/result.json"):
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        continue
    if (
        isinstance(result, dict)
        and result.get("seed") == seed
        and result.get("infrastructure_valid") is True
        and result.get("end") not in ("error", "gateway_error")
        and result.get("task") in tasks
    ):
        completed.add(result["task"])

# A valid episode counts even if the policy did not solve the task.
for task in tasks:
    if task not in completed:
        print(f"robolab {task} {seed}")
PY
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    pending_episodes
    exit 0
fi

mkdir -p "$log_dir" "$results"
exec 7>"$log_dir/$RUN_NAME.launch.lock"
flock -n 7 || die "Another launcher is running for $RUN_NAME."

pending=$(pending_episodes)
if [[ -z "$pending" ]]; then
    printf 'All 120 tasks already have valid results for seed %s in %s\n' "$SEED" "$results"
    exit 0
fi

export MODEL_PATH=${MODEL_PATH:-$repo/checkpoints/Fast-RUA-27B-RL}
export DRAFT_MODEL=${DRAFT_MODEL:-$repo/checkpoints/Qwen3.8-27B-DFlash2}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$repo/checkpoints/sam3/sam3.pt}
export RUA_HARNESS_ROBOLAB_PYTHON="$WORK_DIR/envs/robolab/bin/python"
runtime="$WORK_DIR/robolab_runtime"
nvrtc="$WORK_DIR/envs/robolab/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
[[ -f "$MODEL_PATH/config.json" ]] || die "Model missing: $MODEL_PATH"
[[ "$SPEC_METHOD" != dflash || -f "$DRAFT_MODEL/config.json" ]] || die "DFlash2 draft missing: $DRAFT_MODEL"
[[ -s "$SAM3_CHECKPOINT_PATH" ]] || die "SAM3 checkpoint missing: $SAM3_CHECKPOINT_PATH"
[[ -x "$RUA_HARNESS_ROBOLAB_PYTHON" ]] || die "RoboLab Python missing: $RUA_HARNESS_ROBOLAB_PYTHON"
[[ -s "$runtime/omni_config/omniverse.toml" && -r "$nvrtc" ]] || die "RoboLab runtime incomplete under $WORK_DIR."
nvidia-smi -L || die 'Run this script inside a GPU job.'

if [[ "$SPEC_METHOD" == dflash ]]; then
    export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.65}
else
    export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.55}
fi
export VLLM_GPUS=0 SIM_GPUS=0 EGL=0 SAM3_GPU=0 GPUS=0

export RUA_HARNESS_ROBOLAB_ENV
RUA_HARNESS_ROBOLAB_ENV=$(mktemp "${TMPDIR:-/tmp}/robolab120.XXXXXX")
trap 'rm -f -- "$RUA_HARNESS_ROBOLAB_ENV"' EXIT
cat > "$RUA_HARNESS_ROBOLAB_ENV" <<EOF
export ROBOLAB_FAST_RUA_ROOT=$repo
export OMNI_CONFIG_PATH=$runtime/omni_config
export LD_LIBRARY_PATH=$runtime/host/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=$nvrtc
EOF

# Rebuild the queue from valid results to recover episodes interrupted in flight.
tmp_todo=$(mktemp "$todo.XXXXXX")
printf '%s\n' "$pending" > "$tmp_todo"
mv -f -- "$tmp_todo" "$todo"
printf 'RoboLab-120: %s pending tasks, seed=%s, spec=%s, parallel=%s\n' \
    "$(wc -l < "$todo")" "$SEED" "$SPEC_METHOD" "$MAX_RUNNING"
printf 'Results: %s\n' "$results"

SERVER_LOG_DIR="${SERVER_LOG_DIR:-$results/server_logs/$(hostname)}" \
    MODE=batch SEEDS="$SEED" CAMERA_LAYOUT=left WRIST_ROTATE_180=true HEIGHT_SEED= PROMPT_VARIANT= \
    bash "$repo/examples/eval/eval_robolab.sh" 7>&-

pending=$(pending_episodes)
if [[ -n "$pending" ]]; then
    printf 'Episodes still missing valid results:\n%s\n' "$pending" >&2
    exit 1
fi
printf 'All 120 tasks have valid results for seed %s in %s\n' "$SEED" "$results"
