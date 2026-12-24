#!/usr/bin/env bash
# Online LIBERO GRPO on one 8xB200 node. Arguments are Hydra overrides.
set -euo pipefail

# Keep the job image's Python 3.12 libraries out of LIBERO's Python 3.11.
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME LIBRARY_PATH CPATH
export PYTHONNOUSERSITE=1

fail() { printf '%s\n' "$*" >&2; exit 1; }

cd "$(dirname "$0")/.."
repo=$(pwd -P)
source "$repo/b200/runtime.sh"
export WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
export MODEL=${MODEL:-$repo/checkpoints/Fast-RUA-27B-SFT}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$repo/checkpoints/sam3/sam3.pt}
source rl/scripts/env_paths.sh

export GPU=b200 RUA_HARNESS_BENCH=libero RUA_HARNESS_RAY_ROLE=hybrid
export TRAINER_NNODES=1 ROLLOUT_NNODES=0
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-16}
export RUA_HARNESS_SERVER_N=$LIBERO_SERVERS_PER_NODE
export STEPS=${STEPS:-100} BATCH=${BATCH:-12} N=${N:-8}
export MAX_RESPONSE=${MAX_RESPONSE:-32768} SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
RUN=$(realpath -m "${RUN:-$WORK_DIR/runs/libero_rl_$(date -u +%Y%m%dT%H%M%SZ)_$$}")
export RUN
if [[ ! -r $RUA_HARNESS_HOST_LIB/libgthread-2.0.so.0 ]]; then
  export RUA_HARNESS_HOST_LIB=/usr/lib/$(uname -m)-linux-gnu
fi

[[ ${WORLD_SIZE:-1} == 1 && ${RANK:-0} == 0 ]] || fail 'Submit this script on one node (-n 1)'
export PORT=${MASTER_PORT:-23456}
export RAY_ADDRESS=${MASTER_ADDR:-127.0.0.1}:$PORT
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK MASTER_ADDR MASTER_PORT RAY_HEAD_IP

[[ -s $MODEL/config.json ]] || fail "Checkpoint missing: $MODEL"
python=$VERL_ENV/bin/python
[[ -x $python ]] || fail "Missing veRL environment: $VERL_ENV"
if [[ ! -e 3rdparty/verl/src/.git ]]; then
  git -c safe.directory="$repo" diff --quiet HEAD -- 3rdparty/verl/src ||
    fail 'The vendored veRL sources have tracked edits'
  export VERL_CHANGE_IN_PROGRESS=1
fi

# Both phases reuse the same eight GPUs. The LIBERO recipe enables DAPO filtering.
overrides=(
  trainer.v1.trainer_mode=colocate_async
  trainer.v1.colocate_async.num_warmup_batches=0
  actor_rollout_ref.hybrid_engine=true
  actor_rollout_ref.rollout.enable_sleep_mode=true
  actor_rollout_ref.rollout.free_cache_engine=true
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}"
  actor_rollout_ref.rollout.checkpoint_engine.backend=naive
  actor_rollout_ref.actor.fsdp_config.param_offload=true
  transfer_queue.backend.SimpleStorage.required_node_resource=trainer
  "trainer.save_freq=${SAVE_FREQ:-10}"
  trainer.max_actor_ckpt_to_keep=1
  trainer.max_critic_ckpt_to_keep=1
  trainer.prune_checkpoints_before_save=false
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
  exec bash rl/scripts/run_rl_libero.sh "${overrides[@]}" "$@"
fi

[[ $(nvidia-smi -L | wc -l) -eq 8 ]] || fail 'Expected eight visible B200 GPUs'
[[ -x $RUA_HARNESS_LIBERO_PYTHON ]] || fail "Missing LIBERO Python: $RUA_HARNESS_LIBERO_PYTHON"
"$RUA_HARNESS_LIBERO_PYTHON" -c 'import torch; print("LIBERO PyTorch:", torch.__version__)' ||
  fail 'LIBERO PyTorch import failed before starting Ray'

launch_id=${LAUNCH_ID:-first}
[[ $launch_id =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'LAUNCH_ID must contain only letters, numbers, _ or -'
control=$RUN/cluster/$launch_id
mkdir -p "$RUN/cluster"
mkdir "$control" || fail 'Set a fresh RUN or LAUNCH_ID'
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$control/ray-token
unset RAY_AUTH_TOKEN
(umask 077; "$python" -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH")

bash rl/scripts/start_rollout_node.sh &
ray_pid=$!
cleanup() {
  local status=$?
  kill "$ray_pid" 2>/dev/null || true
  printf '%s\n' "$status" > "$control/exit-code"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "Waiting for Ray and SAM3; log: $RUN/train.log"
deadline=$((SECONDS + ${CLUSTER_START_TIMEOUT_S:-1800}))
until timeout 20 "$python" -c '
import os
import ray

ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
resources = ray.cluster_resources()
raise SystemExit(not (
    resources.get("GPU") == resources.get("trainer") == 8
    and resources.get("libero") == int(os.environ["RUA_HARNESS_SERVER_N"])
))
' >/dev/null 2>&1; do
  kill -0 "$ray_pid" 2>/dev/null || fail 'Ray or SAM3 launcher exited'
  ((SECONDS < deadline)) || fail 'Timed out waiting for Ray GPU and LIBERO resources'
  sleep 3
done

# One training process may write and prune checkpoints in this RUN.
flock --nonblock --close --verbose "$RUN/cluster/training.lock" \
  bash rl/scripts/run_rl_libero.sh "${overrides[@]}" "$@"
