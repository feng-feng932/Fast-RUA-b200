#!/usr/bin/env bash
set -euo pipefail

# RoboTwin 2.0 demo_randomized: all 50 tasks and their 15 curated test seeds.
# SEEDS_PER_TASK=1 evaluates the first test seed per task. DRY_RUN=1 lists the queue.
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
harness=$repo/harness
cd "$repo"
source "$repo/b200/runtime.sh"

export WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/policy/bin/python}
export PYTHONNOUSERSITE=1
export TASK_CONFIG=${TASK_CONFIG:-demo_randomized}
export SPEC_METHOD=${SPEC_METHOD:-dflash}
export RUN_NAME=${RUN_NAME:-robotwin_${TASK_CONFIG}_${SPEC_METHOD}}
export MAX_RUNNING=${MAX_RUNNING:-1}

die() { printf '[robotwin] %s\n' "$*" >&2; exit 1; }

[[ $RUN_NAME =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || die 'Invalid RUN_NAME.'
[[ $MAX_RUNNING =~ ^[1-9][0-9]*$ ]] || die 'MAX_RUNNING must be a positive integer.'
[[ -x $RUA_HARNESS_PYTHON ]] || die "Policy Python missing: $RUA_HARNESS_PYTHON"

logs=$harness/logs
results=$harness/results/$RUN_NAME
todo=$logs/$RUN_NAME.todo

pending_episodes() {
    PYTHONPATH="$harness/src" "$RUA_HARNESS_PYTHON" - "$TASK_CONFIG" "${SEEDS_PER_TASK:-}" "$results" <<'PY'
import json
import sys
from pathlib import Path

from rua_harness.benches.robotwin import protocol

task_config, raw_count, results = sys.argv[1:]
if task_config not in ("demo_randomized", "demo_clean"):
    raise SystemExit("TASK_CONFIG must be demo_randomized or demo_clean")

full_count = protocol.PART_SEEDS["test"]
try:
    count = int(raw_count or full_count)
except ValueError:
    count = 0
if not 1 <= count <= full_count:
    raise SystemExit(f"SEEDS_PER_TASK must be an integer from 1 to {full_count}")

# A policy failure counts as completed if the simulator returned a valid verdict.
finished = ("episode_over", "turn_limit", "time_limit", "no_tool_call", "finish")
completed = set()
for path in Path(results).glob("*/result.json"):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if not isinstance(record, dict) or record.get("bench") != "robotwin":
        continue
    if record.get("task_config", task_config) != task_config:
        continue
    verdict = record.get("verdict")
    task, seed = record.get("task"), record.get("seed")
    if (
        record.get("end") in finished
        and isinstance(verdict, dict)
        and isinstance(verdict.get("success"), bool)
        and not verdict.get("failure")
        and isinstance(task, str)
        and type(seed) is int
    ):
        completed.add((task, seed))

for task in protocol.tasks():
    for seed in protocol.seeds(task, "test")[:count]:
        if (task, seed) not in completed:
            print(f"robotwin {task} {seed}")
PY
}

if [[ ${DRY_RUN:-0} == 1 ]]; then
    pending_episodes
    exit 0
fi

mkdir -p "$logs"
exec 7>"$logs/$RUN_NAME.launch.lock"
flock -n 7 || die "Another launcher is running for $RUN_NAME."

pending=$(pending_episodes)
if [[ -z $pending ]]; then
    printf '[robotwin] All selected episodes already have results in %s\n' "$results"
    exit 0
fi

export MODEL_PATH=${MODEL_PATH:-$repo/checkpoints/Fast-RUA-27B-RL}
export DRAFT_MODEL=${DRAFT_MODEL:-$repo/checkpoints/Qwen3.8-27B-DFlash2}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$repo/checkpoints/sam3/sam3.pt}
[[ -f $MODEL_PATH/config.json ]] || die "Model missing: $MODEL_PATH"
[[ $SPEC_METHOD != dflash || -f $DRAFT_MODEL/config.json ]] || die "DFlash2 draft missing: $DRAFT_MODEL"
[[ -s $SAM3_CHECKPOINT_PATH ]] || die "SAM3 checkpoint missing: $SAM3_CHECKPOINT_PATH"
nvidia-smi -L || die 'Run this script inside a GPU job.'

export VLLM_GPUS=${VLLM_GPUS:-0} SIM_GPUS=${SIM_GPUS:-0}
export GPUS=${GPUS:-$SIM_GPUS} GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.65}
export RUA_HARNESS_ROBOTWIN_PYTHON=${RUA_HARNESS_ROBOTWIN_PYTHON:-$harness/.venvs/bench-robotwin/bin/python}
default_env=$harness/.bench-data/robotwin/env.sh
export RUA_HARNESS_ROBOTWIN_ENV=${RUA_HARNESS_ROBOTWIN_ENV:-$default_env}
[[ -x $RUA_HARNESS_ROBOTWIN_PYTHON ]] || die "Simulator Python missing: $RUA_HARNESS_ROBOTWIN_PYTHON"
[[ -r $RUA_HARNESS_ROBOTWIN_ENV ]] || die "Simulator environment missing: $RUA_HARNESS_ROBOTWIN_ENV"

# Scope the Vulkan loader settings and EGL compatibility libraries to SAPIEN.
if [[ $RUA_HARNESS_ROBOTWIN_ENV == "$default_env" ]]; then
    effective_env=$(mktemp "${TMPDIR:-/tmp}/fast-rua-robotwin.XXXXXX")
    trap 'rm -f -- "$effective_env"' EXIT
    cp -- "$default_env" "$effective_env"
    glvnd=$WORK_DIR/envs/egl_glvnd
    if [[ -r $glvnd/libEGL.so.1 && -r $glvnd/10_nvidia.json ]]; then
        printf '\nexport LD_LIBRARY_PATH=%q\nexport __EGL_VENDOR_LIBRARY_FILENAMES=%q\n' \
            "$glvnd${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$glvnd/10_nvidia.json" >> "$effective_env"
    fi
    if [[ ! -r /etc/vulkan/icd.d/nvidia_icd.json && -r /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
        printf '\nexport VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json\n' >> "$effective_env"
    fi
    export RUA_HARNESS_ROBOTWIN_ENV=$effective_env
fi

# Rebuild the queue because bench_batch.sh dequeues episodes before they finish.
tmp_todo=$(mktemp "$todo.XXXXXX")
printf '%s\n' "$pending" > "$tmp_todo"
mv -f -- "$tmp_todo" "$todo"
printf '[robotwin] %s pending episodes. Results: %s\n' "$(wc -l < "$todo")" "$results"
export SERVER_LOG_DIR=${SERVER_LOG_DIR:-$results/server_logs/$(hostname)}
MODE=batch bash "$repo/examples/eval/eval_robotwin.sh" 7>&-

pending=$(pending_episodes)
if [[ -n $pending ]]; then
    die "$(printf '%s\n' "$pending" | wc -l) episodes still need a valid result. Resume with RUN_NAME=$RUN_NAME. Events: $logs/$RUN_NAME.events"
fi
printf '[robotwin] All selected episodes have results in %s\n' "$results"
