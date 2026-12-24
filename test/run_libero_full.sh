#!/usr/bin/env bash
# Full LIBERO-PRO evaluation: all 156 tasks x the official test seeds (20-29), one episode
# at a time, on a single GPU. A thin wrapper around `MODE=batch examples/eval/eval_libero.sh`
# (the same entry point the LIBERO smoke test uses): this script only prepares the node
# (single-GPU pinning, EGL fix, env file) and then calls it.
#
#
# Everything (vLLM, SAM3, the simulator) is pinned to GPU 0 by default; override VLLM_GPUS /
# SIM_GPUS / EGL / SAM3_GPU / GPUS to spread across more cards. MAX_RUNNING (default 1) is how
# many simulator episodes bench_batch.sh may run concurrently on those GPUs.
#
# Env toggles:
#   SEEDS=20,21,...,29   which seeds to run (default: LIBERO-PRO's own test split, 1560 episodes
#                         total). Use SEEDS=0,1,...,29 for all 30 seeds (4680 episodes, includes
#                         the learn/validation splits too).
#   MAX_RUNNING=1         concurrent episodes (bumping this shares one GPU across more sims)
#   RUN_NAME=...          names harness/logs/<name>.todo and harness/results/<name>/ (resumable:
#                         rerunning with the same RUN_NAME continues an interrupted .todo)
#   MODEL_PATH / DRAFT_MODEL / SPEC_METHOD / SAM3_CHECKPOINT_PATH   as in examples/eval/eval_libero.sh
#   MAX_TURNS / BUDGET_S / IMAGES_MAX / IMAGES_LOW / DEPTH / PROFILE   episode settings
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd -P)
WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
ROOT=$REPO
HARNESS=$ROOT/harness
CKPT=$REPO/checkpoints
MODEL_DIR=${MODEL_PATH:-$CKPT/Fast-RUA-27B-RL}
DRAFT_DIR=${DRAFT_MODEL:-$CKPT/Qwen3.8-27B-DFlash2}
SAM3_CKPT=${SAM3_CHECKPOINT_PATH:-$CKPT/sam3/sam3.pt}
MESA=$WORK_DIR/envs/mesa

RUN_NAME=${RUN_NAME:-libero_pro_full}
MAX_RUNNING=${MAX_RUNNING:-1}
SEEDS=${SEEDS:-"20"}
PROFILE=${PROFILE:-libero}

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

source "$REPO/b200/runtime.sh"
[[ -d "$REPO" ]]      || die "repo not found: $REPO"
[[ -d "$MODEL_DIR" ]] || die "model not found: $MODEL_DIR"
[[ ${SPEC_METHOD:-none} != dflash || -d "$DRAFT_DIR" ]] || die "DFlash2 draft not found: $DRAFT_DIR"
[[ -f "$SAM3_CKPT" ]] || die "sam3.pt not found: $SAM3_CKPT"
command -v nvidia-smi >/dev/null && nvidia-smi -L || die "no CUDA device visible"


# One GPU for everything: vLLM, SAM3 and the simulator all share it. GPU 绑定环境变量，传给下游
export VLLM_GPUS=${VLLM_GPUS:-0}
export SIM_GPUS=${SIM_GPUS:-0}
export EGL=${EGL:-0}
export SAM3_GPU=${SAM3_GPU:-0}
export GPUS=${GPUS:-0}            # GPUs bench_batch.sh may launch simulator episodes on
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.65}

# TP>1 would also need >=160 MiB in /dev/shm (pods default to 64 MiB) - moot here since
# VLLM_GPUS is a single GPU by default, but keep the guard if someone widens VLLM_GPUS.
# 共享内存 `/dev/shm` 保护逻辑：如果 `VLLM_GPUS` 是逗号分隔多卡（TP>1），就检查 `/dev/shm` 可用空间是否 ≥ 512 MiB；
if [[ "$VLLM_GPUS" == *,* ]]; then
  shm_kb=$(df -k --output=avail /dev/shm 2>/dev/null | tail -1 | tr -d ' ')
  if [[ -n "$shm_kb" ]] && (( shm_kb < 524288 )); then
    die "/dev/shm only $((shm_kb/1024)) MiB but VLLM_GPUS=$VLLM_GPUS (TP>1); unset VLLM_GPUS or grow /dev/shm"
  fi
fi


# This node's PyOpenGL needs glvnd's libEGL.so.1, which is absent; borrow mesa's dispatch libs,
# point them at NVIDIA's EGL ICD when present (GPU rendering), else fall back to mesa's llvmpipe
# software rendering. Same fix as test/../../../fast-rua-work/smoke_libero.sh, folded into a
# simulator env file the harness reads (it only parses `export` lines, does not source it).

# 有些 B200 作业镜像缺少 `libEGL.so.1`，PyOpenGL 直接 import 失败，这一段就是兼容两种渲染路径：
# 搭建一个临时 glvnd 转发目录：用 mesa 提供的 GL dispatch 库，配置 ICD json，让 EGL 调用落到 NVIDIA 的 GPU 渲染实现
# 全部切到 mesa llvmpipe 软件光栅化：仿真能跑，但是速度明显慢

BASE_ENV=$HARNESS/.bench-data/libero-pro/env.sh
[[ -f "$BASE_ENV" ]] || die "libero-pro env.sh not found: $BASE_ENV (run harness/scripts/setup/setup_libero.sh)"
[[ -e "$MESA/lib/libEGL.so.1" ]] || die "mesa prefix missing libEGL.so.1: $MESA"
LIBERO_ENV_SH=$(mktemp /tmp/libero_full_sim_env.XXXXXX)
cat "$BASE_ENV" > "$LIBERO_ENV_SH"
{
  echo "export MUJOCO_GL=egl"
  echo "export PYOPENGL_PLATFORM=egl"
} >> "$LIBERO_ENV_SH"
if ldconfig -p 2>/dev/null | grep -q 'libEGL_nvidia\.so\.0'; then
  GLVND=$WORK_DIR/envs/egl_glvnd
  bash "$REPO/b200/egl_glvnd.sh"
  NV_JSON=$GLVND/10_nvidia.json
  {
    echo "export LD_LIBRARY_PATH=$GLVND"
    echo "export __EGL_VENDOR_LIBRARY_FILENAMES=$NV_JSON"
  } >> "$LIBERO_ENV_SH"
  log "EGL: NVIDIA GPU rendering (glvnd from $GLVND)"
else
  {
    echo "export LD_LIBRARY_PATH=$MESA/lib"
    echo "export __EGL_VENDOR_LIBRARY_FILENAMES=$MESA/share/glvnd/egl_vendor.d/50_mesa.json"
    echo "export LIBGL_DRIVERS_PATH=$MESA/lib/dri"
    echo "export GALLIUM_DRIVER=llvmpipe"
    echo "export LIBGL_ALWAYS_SOFTWARE=1"
  } >> "$LIBERO_ENV_SH"
  warn "no libEGL_nvidia on this node: falling back to mesa software rendering (slow)"
fi
export RUA_HARNESS_LIBERO_ENV=$LIBERO_ENV_SH
export RUA_HARNESS_LIBERO_PYTHON=${RUA_HARNESS_LIBERO_PYTHON:-$HARNESS/.venvs/bench-libero/bin/python}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/policy/bin/python}
export SAM3_PYTHON=${SAM3_PYTHON:-$WORK_DIR/envs/sam3/bin/python}
export SAM3_CHECKPOINT_PATH=$SAM3_CKPT
export MODEL_PATH=$MODEL_DIR
export DRAFT_MODEL=$DRAFT_DIR
export SPEC_METHOD=${SPEC_METHOD:-none} # 投机解码推理加速dflash


# bench_batch.sh (unlike _common.sh's load_harness_env) does a plain, unconditional `source` of
# harness/config/env.sh - it would clobber the RUA_HARNESS_LIBERO_ENV/PYTHON we just set above.
# Give it a combined file instead: config/env.sh's own settings, then our overrides last.
# 合并 harness 总环境文件：`bench_batch.sh` 会直接 `source` `harness/config/env.sh`，会覆盖前面设置的 `RUA_HARNESS_*` 变量。所以不直接改 `config/env.sh`，而是合成一份新的有效环境文件。

EFFECTIVE_ENV=$(mktemp /tmp/libero_full_rua_harness_env.XXXXXX)
[[ -f "$HARNESS/config/env.sh" ]] && cat "$HARNESS/config/env.sh" > "$EFFECTIVE_ENV"
{
  echo "export RUA_HARNESS_LIBERO_ENV=$RUA_HARNESS_LIBERO_ENV"
  echo "export RUA_HARNESS_LIBERO_PYTHON=$RUA_HARNESS_LIBERO_PYTHON"
  echo "export RUA_HARNESS_PYTHON=$RUA_HARNESS_PYTHON"
  echo "export SAM3_PYTHON=$SAM3_PYTHON"
  echo "export SAM3_CHECKPOINT_PATH=$SAM3_CHECKPOINT_PATH"
} >> "$EFFECTIVE_ENV"


cd "$REPO"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

# Hand over to examples/eval/eval_libero.sh in batch mode: it starts SAM3 + vLLM + gateway, writes
# harness/logs/$RUN_NAME.todo (all 156 LIBERO-PRO test tasks x $SEEDS) and drives bench_batch.sh.
# RUA_HARNESS_ENV makes both load_harness_env and bench_batch.sh read our combined env file.
log "eval_libero.sh batch: RUN_NAME=$RUN_NAME SEEDS=$SEEDS MAX_RUNNING=$MAX_RUNNING GPU(s) vllm=$VLLM_GPUS sim=$SIM_GPUS"
RUA_HARNESS_ENV="$EFFECTIVE_ENV" \
MODE=batch RUN_NAME="$RUN_NAME" SEEDS="$SEEDS" MAX_RUNNING="$MAX_RUNNING" PROFILE="$PROFILE" \
  bash "$REPO/examples/eval/eval_libero.sh"
log "done: harness/results/$RUN_NAME/ (events: harness/logs/$RUN_NAME.events)"
