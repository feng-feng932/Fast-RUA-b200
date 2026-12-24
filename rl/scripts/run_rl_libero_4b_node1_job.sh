#!/usr/bin/env bash
# Single-node Fast-RUA-4B-SFT -> LIBERO GRPO on eight B200 GPUs.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
export WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
export VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export CONFIG=${CONFIG:-$ROOT/rl/configs/libero_qwen4b_node1.yaml}
export HARDWARE_CONFIG=${HARDWARE_CONFIG:-$ROOT/rl/configs/hardware/b200_4b.yaml}
export MODEL=${MODEL:-$ROOT/checkpoints/Fast-RUA-4B-SFT}
export RUN=${RUN:-$ROOT/runs/rl_libero_4b_sft_$(date -u +%Y%m%dT%H%M%SZ)}
export GPU=b200 TRAINER_NNODES=1 ROLLOUT_NNODES=0 RUA_HARNESS_RAY_ROLE=hybrid
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-32}
export RUA_HARNESS_SERVER_N=$LIBERO_SERVERS_PER_NODE
export PORT=${PORT:-6379}
export RAY_ADDRESS=127.0.0.1:$PORT
source "$ROOT/b200/runtime.sh"
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$ROOT/checkpoints/sam3/sam3.pt}
source "$ROOT/rl/scripts/env_paths.sh"

# Keep the simulator's Python 3.11 libraries separate from the trainer's Python 3.12 libraries.
REAL_LIBERO_PYTHON=$RUA_HARNESS_LIBERO_PYTHON
export RUA_HARNESS_LIBERO_PYTHON="$ROOT/b200/libero_bench_python.sh"
ARGS=(
  trainer.val_before_train="${VAL_BEFORE_TRAIN:-true}"
  trainer.test_freq="${TEST_FREQ:-25}"
  trainer.save_freq="${SAVE_FREQ:-25}"
  trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPT_TO_KEEP:-1}"
  actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-1e-6}"
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.45}"
  "+ray_kwargs.ray_init.runtime_env.env_vars.LIBERO_BENCH_PYTHON='$REAL_LIBERO_PYTHON'"
)

if [[ ${DRY_RUN:-0} == 1 || ${CONFIG_DUMP:-0} == 1 ]]; then
  exec bash "$ROOT/rl/scripts/run_rl_libero.sh" "${ARGS[@]}" "$@"
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
if [[ "$GPU_NAME" != *B200* ]] || [[ $(nvidia-smi -L | wc -l) -ne 8 ]]; then
  echo "Expected one full B200 node with eight GPUs, found: $GPU_NAME" >&2
  exit 2
fi

JOB_TAG=${SSMLP_JOB_NAME:-${HOSTNAME:-b200}-$$}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/$(id -un)/fast_rua_rl/$JOB_TAG}
mkdir -p -m 700 "$LOCAL_DIR"
RAY_TMPDIR=$(mktemp -d /tmp/rua-4b-ray.XXXXXXXX)
export RAY_TMPDIR
mkdir -p "$RUN"
RAY_LOG=$RUN/ray-head.log
env -u RAY_HEAD_IP bash "$ROOT/rl/scripts/start_rollout_node.sh" > "$RAY_LOG" 2>&1 &
RAY_PID=$!
trap 'kill "$RAY_PID" 2>/dev/null || true' EXIT

RAY=$VERL_ENV/bin/ray
for ((attempt=0; attempt<180; attempt++)); do
  if "$RAY" status --address="$RAY_ADDRESS" >/dev/null 2>&1 &&
      curl --noproxy '*' -fsS "http://127.0.0.1:${SAM3_PORT:-18300}/health" >/dev/null; then
    cat "$RAY_LOG"
    bash "$ROOT/rl/scripts/run_rl_libero.sh" "${ARGS[@]}" "$@"
    exit
  fi
  kill -0 "$RAY_PID" 2>/dev/null || break
  sleep 2
done
echo "Local SAM3/Ray startup failed or timed out. Log follows." >&2
cat "$RAY_LOG" >&2
exit 1
