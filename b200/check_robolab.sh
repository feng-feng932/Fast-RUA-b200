#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
source "$repo/b200/runtime.sh"
mkdir -p "$WORK_DIR/runs"
run_dir=$(mktemp -d "$WORK_DIR/runs/robolab-probe.XXXXXXXX")
exec > >(tee -a "$run_dir/job.log") 2>&1
cd "$repo"
printf "RoboLab probe artifact directory: %s\n" "$run_dir"

printf '[%s] Starting one-GPU RoboLab check\n' "$(date -Iseconds)"
nvidia-smi -L
df -h /dev/shm
printf 'NVIDIA_DRIVER_CAPABILITIES=%s\n' "${NVIDIA_DRIVER_CAPABILITIES:-unset}"
gpu=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | sed -n '1{s/ //g;p;}')
test -n "$gpu"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" ROBOLAB_RENDER_GPU="$gpu"
export RUA_HARNESS_ROBOLAB_PYTHON="$WORK_DIR/envs/robolab/bin/python"
export RUA_HARNESS_ROBOLAB_ENV="$run_dir/sim.env"
for icd in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json; do
    if [ -r "$icd" ]; then printf 'NVIDIA Vulkan ICD %s\n' "$icd"; fi
done
ldconfig -p 2>/dev/null | grep -E 'lib(vulkan\.so|GLX_nvidia|EGL_nvidia)' || true
cat > "$RUA_HARNESS_ROBOLAB_ENV" <<EOF
export ROBOLAB_FAST_RUA_ROOT=$repo
export OMNI_CONFIG_PATH=$WORK_DIR/robolab_runtime/omni_config
export LD_LIBRARY_PATH=$WORK_DIR/robolab_runtime/host/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=$WORK_DIR/envs/robolab/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
EOF
test -s "$WORK_DIR/robolab_runtime/omni_config/omniverse.toml"
export PYTHONNOUSERSITE=1
"$RUA_HARNESS_ROBOLAB_PYTHON" -c 'import torch; assert torch.cuda.device_count() == 1, torch.cuda.device_count(); print("CUDA GPU", torch.cuda.get_device_name(0), "arch", torch.cuda.get_device_capability(0)); print("CUDA compute", (torch.ones(4, device="cuda") + 1).sum().item())'
printf '[%s] Opening AnimalsInBinTask and reading RGB-D frames\n' "$(date -Iseconds)"
if ! PYTHONPATH="$repo/harness/src" timeout -k 20s 400s "$WORK_DIR/envs/policy/bin/python" -u - "$run_dir" <<'PY'
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rua_harness.benches.session import SimServer

run_dir = Path(sys.argv[1])
sim = SimServer(
    "rua_harness.benches.robolab.server",
    os.environ["RUA_HARNESS_ROBOLAB_PYTHON"],
    env_file=os.environ["RUA_HARNESS_ROBOLAB_ENV"],
    egl_device=os.environ["ROBOLAB_RENDER_GPU"],
    log_path=run_dir / "isaac-sim.log",
    timeout_s=310,
)
try:
    sim.start()
    opened = sim.call("open", task="AnimalsInBinTask", seed=0, size=640)
    assert opened["status"]["infrastructure_valid"], opened["status"]
    obs = sim.call("observe", cams=["over_shoulder", "wrist"], robot_mask=False)["obs"]
    for camera in ("over_shoulder", "wrist"):
        rgb = obs["images"][camera]
        depth = obs["depth"][camera]
        assert rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.max() > rgb.min(), camera
        valid_depth = np.isfinite(depth) & (depth > 0)
        assert valid_depth.any(), camera
        Image.fromarray(rgb).save(run_dir / f"{camera}.png")
        print(f"{camera}: RGB {rgb.shape}, valid depth {valid_depth.mean():.1%}")
    print("ROBOLAB_RGBD_OK")
finally:
    sim.close()
PY
then
    printf 'ROBOLAB_RGBD_FAILED\n'
    if [ -f "$run_dir/isaac-sim.log" ]; then tail -n 90 "$run_dir/isaac-sim.log"; fi
    exit 1
fi

printf '[%s] Starting single-GPU vLLM + SAM3 + RoboLab evaluation\n' "$(date -Iseconds)"
set +e
VLLM_GPUS="$gpu" SIM_GPUS="$gpu" EGL="$gpu" SAM3_GPU="$gpu" GPU_MEM_UTIL=0.55 \
MODEL_PATH="$repo/checkpoints/Fast-RUA-27B-RL" SPEC_METHOD=none \
TASK=AnimalsInBinTask SEED=0 MAX_TURNS=4 BUDGET_S=180 OUT_DIR="$run_dir/eval" \
  timeout -k 30s 840s bash examples/eval/eval_robolab.sh
eval_status=$?
set -e
printf 'ROBOLAB_EVAL_EXIT=%s\n' "$eval_status"
if [[ "$eval_status" == 0 || "$eval_status" == 2 ]]; then
  "$WORK_DIR/envs/policy/bin/python" - "$run_dir/eval" <<'PYSMOKE'
import json
import sys
from pathlib import Path
for result in Path(sys.argv[1]).glob("*/result.json"):
    data = json.loads(result.read_text())
    if (data.get("infrastructure_valid") is True and data.get("turns", 0) >= 1
            and data.get("end") not in {"error", "gateway_error"}):
        print("ROBOLAB_POLICY_OK", result)
        break
else:
    raise SystemExit("RoboLab evaluation produced no valid result")
PYSMOKE
else
  exit "$eval_status"
fi
