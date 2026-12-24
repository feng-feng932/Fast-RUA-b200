#!/usr/bin/env bash
# Prepare the shared Linux runtime on a CPU development node.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo"
: "${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}"
mkdir -p "$WORK_DIR"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LIBRARY_PATH CPATH UV_OFFLINE HF_HUB_OFFLINE
export PYTHONNOUSERSITE=1
export UV_PYTHON_INSTALL_DIR="$WORK_DIR/envs/uv-python"
export UV_CACHE_DIR="$WORK_DIR/cache/uv"
export PIP_CACHE_DIR="$WORK_DIR/cache/pip"
export PIP_CONFIG_FILE=${PIP_CONFIG_FILE:-/dev/null}

case "${1:-core}" in
core)
    bash scripts/install.sh server
    uv="$WORK_DIR/bin/uv"
    "$uv" python install 3.11.17
    py311=$("$uv" python find --managed-python 3.11.17)
    [[ -x "$WORK_DIR/envs/policy/bin/python" ]] || "$py311" -m venv "$WORK_DIR/envs/policy"
    "$WORK_DIR/envs/policy/bin/python" -m pip install -r harness/requirements.txt
    [[ -e "$WORK_DIR/envs/rua_harness" ]] || ln -s policy "$WORK_DIR/envs/rua_harness"

    sam_src="$WORK_DIR/src/sam3"
    sam_rev=e5c4f025d249bee7882e25251e6c331f3830d101
    if [[ ! -d "$sam_src/.git" ]]; then
        git clone --no-checkout https://github.com/facebookresearch/sam3.git "$sam_src"
        git -C "$sam_src" checkout --detach "$sam_rev"
    fi
    [[ $(git -C "$sam_src" rev-parse HEAD) == "$sam_rev" ]]
    [[ -x "$WORK_DIR/envs/sam3/bin/python" ]] || "$py311" -m venv "$WORK_DIR/envs/sam3"
    sam_python="$WORK_DIR/envs/sam3/bin/python"
    if ! "$sam_python" -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.0"' 2>/dev/null; then
        "$sam_python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0 torchvision==0.22.0
    fi
    "$sam_python" -m pip install 'timm>=1.0.17' 'iopath>=0.1.10' ftfy==6.1.1 regex \
        typing_extensions tqdm huggingface_hub einops triton pycocotools psutil hydra-core omegaconf pillow
    "$sam_python" -m pip install --no-build-isolation -e "$sam_src"
    # The pinned robosuite wheel ships CRLF macros.py, while this checkout stores the hunk as LF.
    # Match the wheel without changing the diff headers. Re-running preserves the same bytes.
    perl -pi -e 's/\r?\n\z/\r\n/ if /^[ +\-]/ && !/^(?:---|\+\+\+) /' \
        scripts/install/sim/libero/robosuite_file_log.patch
    bash scripts/install.sh libero
    bash scripts/install.sh rua_harness_host
    command -v numactl >/dev/null || bash scripts/install.sh numactl
    git -c safe.directory="$repo" diff --quiet HEAD -- 3rdparty/verl/src
    CUDA_ARCH=10.0 NO_GPU=1 VERL_CHANGE_IN_PROGRESS=1 bash scripts/install.sh verl
    BASE_PY="$py311" bash harness/scripts/setup/setup_libero.sh
    bash b200/egl_glvnd.sh
    "$sam_python" -c 'import sam3, torch; print("SAM3 CPU prep", torch.__version__)'
    cat > harness/config/env.sh <<EOF
export WORK_DIR=$WORK_DIR
export RUA_HARNESS_PYTHON=$WORK_DIR/envs/policy/bin/python
export SAM3_PYTHON=$WORK_DIR/envs/sam3/bin/python
export SAM3_CHECKPOINT_PATH=$repo/checkpoints/sam3/sam3.pt
export PYTHON_BIN=$WORK_DIR/envs/server/bin/python
EOF
    ;;
robotwin)
    py311=$("$WORK_DIR/bin/uv" python find --managed-python 3.11.17)
    BASE_PY="$py311" bash harness/scripts/setup/setup_robotwin.sh venv torch runtime assets env
    ;;
robolab)
    bash scripts/install.sh robolab
    ;;
*)
    printf 'Usage: bash b200/install_cpu.sh [core|robotwin|robolab]\n' >&2
    exit 2
    ;;
esac
