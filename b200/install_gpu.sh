#!/usr/bin/env bash
# Build the shared environment's GPU-dependent parts on a B200 compute job.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo"
: "${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LIBRARY_PATH CPATH NO_GPU UV_OFFLINE HF_HUB_OFFLINE
export PYTHONNOUSERSITE=1
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u)
[[ "$arch" == 10.0 ]] || { printf 'Expected B200 compute capability 10.0, got %s\n' "$arch" >&2; exit 1; }
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
df -h /dev/shm
source scripts/setup_cloud_cuda.sh
sam_python="$WORK_DIR/envs/sam3/bin/python"
test -x "$sam_python"
if [[ ${1:-} != --check ]]; then
    git -c safe.directory="$repo" diff --quiet HEAD -- 3rdparty/verl/src
    export CUDA_ARCH=10.0 VERL_CHANGE_IN_PROGRESS=1 MAX_JOBS=${MAX_JOBS:-2}
    bash scripts/install.sh verl
    if ! "$sam_python" -c 'import torch; assert torch.version.cuda == "12.8"' >/dev/null 2>&1; then
        "$sam_python" -m pip uninstall -y torch torchvision
        PIP_CONFIG_FILE=/dev/null "$sam_python" -m pip install \
            --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0
    fi
fi
export LOCAL_DIR=${LOCAL_DIR:-$(mktemp -d /var/tmp/fast-rua-install.XXXXXXXX)}
for env_name in server verl; do
    (
        source scripts/gpu_process_variables.sh "$WORK_DIR/envs/$env_name"
        "$WORK_DIR/envs/$env_name/bin/python" -c \
            'import torch, vllm; assert torch.cuda.is_available(); print(torch.__version__, vllm.__version__, torch.cuda.get_device_capability())'
    )
done
"$WORK_DIR/envs/verl/bin/python" -c 'import verl, fast_rua; print("veRL/Fast-RUA import OK")'
LD_LIBRARY_PATH="$WORK_DIR/envs/mesa/lib:$WORK_DIR/envs/rua-harness-host/lib" \
    "$sam_python" -c 'import sam3, torch; assert torch.cuda.is_available(); print("SAM3", torch.__version__, torch.cuda.get_device_capability())'
