#!/usr/bin/env bash
# One LIBERO smoke episode (SAM3 + vLLM + DFlash2 + gateway), standalone.
# Env overrides: TASK, SEED, SPEC_METHOD (dflash|mtp|none), VLLM_GPUS, GPU_MEM_UTIL
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd -P)
source "$REPO/b200/runtime.sh"
WORK_DIR=${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}
CKPT=$REPO/checkpoints
MODEL_DIR=${MODEL_PATH:-$CKPT/Fast-RUA-27B-RL}
DRAFT_DIR=${DRAFT_MODEL:-$CKPT/Qwen3.8-27B-DFlash2}
SAM3_CKPT=${SAM3_CHECKPOINT_PATH:-$CKPT/sam3/sam3.pt}

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -d "$REPO" ]]      || die "repo not found: $REPO"
[[ -d "$MODEL_DIR" ]] || die "model not found: $MODEL_DIR"
[[ ${SPEC_METHOD:-dflash} != dflash || -d "$DRAFT_DIR" ]] || die "DFlash2 draft not found: $DRAFT_DIR"
[[ -f "$SAM3_CKPT" ]] || die "sam3.pt not found: $SAM3_CKPT"
command -v nvidia-smi >/dev/null && nvidia-smi -L || die "no CUDA device visible"

# TP>1 needs >=160 MiB in /dev/shm; pods default to 64 MiB, so use a single GPU
# (27B bf16 fits one B200).
shm_kb=$(df -k --output=avail /dev/shm 2>/dev/null | tail -1 | tr -d ' ')
if [[ -z "${VLLM_GPUS:-}" && -n "$shm_kb" ]] && (( shm_kb < 524288 )); then
  warn "/dev/shm only $((shm_kb/1024)) MiB; forcing vLLM to single GPU (VLLM_GPUS=0)"
  export VLLM_GPUS=0
fi

# The simulator's PyOpenGL needs glvnd's libEGL.so.1, which this node lacks. Borrow it
# from the mesa prefix and hand the sim server an env file (the harness reads plain
# `export` lines from it; it does not source it).
MESA=$WORK_DIR/envs/mesa
export OUT_DIR=${OUT_DIR:-$WORK_DIR/runs/libero-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$}
[[ -e "$MESA/lib/libEGL.so.1" ]] || die "mesa prefix missing libEGL.so.1: $MESA"
SIM_ENV=$(mktemp /tmp/libero_sim_env.XXXXXX)
BASE_ENV=$REPO/harness/.bench-data/libero-pro/env.sh
[[ -f "$BASE_ENV" ]] || die "Missing $BASE_ENV"
cat "$BASE_ENV" > "$SIM_ENV"
{
  echo "export MUJOCO_GL=egl"
  echo "export PYOPENGL_PLATFORM=egl"
} >> "$SIM_ENV"

if ldconfig -p 2>/dev/null | grep -q 'libEGL_nvidia\.so\.0'; then
  # NVIDIA's EGL is on the node: render on the GPU. Only glvnd's dispatch libs come from
  # mesa (symlinked), so mesa's own libstdc++/llvm do not shadow the system ones.
  GLVND=$WORK_DIR/envs/egl_glvnd
  bash "$REPO/b200/egl_glvnd.sh"
  NV_JSON=$GLVND/10_nvidia.json
  {
    echo "export LD_LIBRARY_PATH=$GLVND"
    echo "export __EGL_VENDOR_LIBRARY_FILENAMES=$NV_JSON"
  } >> "$SIM_ENV"
  log "EGL: NVIDIA GPU rendering (glvnd from $GLVND)"
else
  # No NVIDIA EGL in the container: mesa llvmpipe software rendering (as the RL path does).
  {
    echo "export LD_LIBRARY_PATH=$MESA/lib"
    echo "export __EGL_VENDOR_LIBRARY_FILENAMES=$MESA/share/glvnd/egl_vendor.d/50_mesa.json"
    echo "export LIBGL_DRIVERS_PATH=$MESA/lib/dri"
    echo "export GALLIUM_DRIVER=llvmpipe"
    echo "export LIBGL_ALWAYS_SOFTWARE=1"
  } >> "$SIM_ENV"
  export EGL=${EGL:-0}   # no NVIDIA device to pin; llvmpipe is device 0
  warn "no libEGL_nvidia on this node: falling back to mesa software rendering (slow)"
fi
export RUA_HARNESS_LIBERO_ENV=$SIM_ENV

log "smoke: one LIBERO episode (${TASK:-libero_spatial_t0}, ${SPEC_METHOD:-dflash})"
cd "$REPO"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
WORK_DIR="$WORK_DIR" \
MODEL_PATH="$MODEL_DIR" \
DRAFT_MODEL="$DRAFT_DIR" \
SAM3_CHECKPOINT_PATH="$SAM3_CKPT" \
SAM3_PYTHON="$WORK_DIR/envs/sam3/bin/python" \
RUA_HARNESS_PYTHON="$WORK_DIR/envs/policy/bin/python" \
SPEC_METHOD="${SPEC_METHOD:-dflash}" \
TASK="${TASK:-libero_spatial_t0}" \
SEED="${SEED:-0}" \
  bash examples/eval/eval_libero.sh
