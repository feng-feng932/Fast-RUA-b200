# Fast-RUA B200 从零复现手册

从复现仓库的固定 Git 提交开始，在 B200 的共享存储上新建一套环境。依次完成 CPU 安装、B200 配置、推理、LIBERO-PRO、RoboTwin 2.0 和 RoboLab-120 评测、LIBERO 在线 RL 。

## 1. 新建隔离目录并克隆复现仓库

### 所需权限与工具

- CPU 登录机和 `para/b200` 作业需要能用同一绝对路径读写新目录。示例在共享目录下新建 `fast-rua-repro`，每次从零复现使用一个全新的目录名。
- 此复现版本托管在 `https://github.com/feng-feng932/Fast-RUA-b200.git`。下面固定克隆提交 `f4f6fd868661eda81933ac72e1691b5cfdf00235`，该提交包含本手册对应的 B200 安装脚本、评测入口、训练配置和权限修复。
- Linux x86_64、Bash 4.4+、git、curl、tar、patch、gcc/g++、make、perl、dpkg-deb、flock、sha256sum、zstd。RoboLab 需要 Git LFS，安装见第 4.2 节。预留模型、仿真资产、编译缓存和训练 checkpoint 的空间。
- 已安装并登录 `ssmlp`，账号有 `para/b200` 队列权限。
- 下载时需要访问 GitHub、PyPI、PyTorch、conda-forge、HF、NVIDIA 和资产服务。SAM3 checkpoint 需要有访问权限的 Hugging Face 账号。若需要代理，用可访问这些源的安装代理，安装结束后清除运行时代理。
- GPU 镜像应提供兼容 CUDA 13 的运行条件和 NVIDIA 驱动。渲染任务需要 graphics 能力。

在本地终端连接 B200 的 CPU 登录机。所有后续 CPU 安装和 GPU 作业都通过这里访问同一份共享目录。

进入 HOME目录后执行下面的命令。`Fast-RUA/` 只放 Git 跟踪的源代码、脚本和配置。`fast-rua-work/` 在仓库外，之后由安装脚本放置 Python 环境、缓存、仿真运行时和训练日志。模型权重另下载到仓库的 `checkpoints/`。

```bash
export PATH="$HOME/.local/bin:$PATH"
export REPRO_PARENT="$HOME/fast-rua-repro"
export REPO="$REPRO_PARENT/Fast-RUA"
export WORK_DIR="$REPRO_PARENT/fast-rua-work"
export FASTRUA_GIT_URL=https://github.com/feng-feng932/Fast-RUA-b200.git
export FASTRUA_COMMIT=f4f6fd868661eda81933ac72e1691b5cfdf00235

mkdir "$REPRO_PARENT"
git clone "$FASTRUA_GIT_URL" "$REPO"
git -C "$REPO" checkout --detach "$FASTRUA_COMMIT"
mkdir "$WORK_DIR"
printf 'export REPRO_PARENT=%q\nexport REPO=%q\nexport WORK_DIR=%q\n' \
  "$REPRO_PARENT" "$REPO" "$WORK_DIR" > "$REPRO_PARENT/session.env"
git -C "$REPO" rev-parse HEAD
test -r "$REPO/b200/install_cpu.sh"
test -r "$REPO/b200/install_gpu.sh"
test -x "$REPO/b200/libero_bench_python.sh"
source "$REPRO_PARENT/session.env" && cd "$REPO"
```
本次新建的目录结构如下。
```text
$HOME/fast-rua-repro/
├── Fast-RUA/       # Git clone 的代码和脚本
├── fast-rua-work/  # Python 环境、缓存、仿真运行时和运行输出
└── session.env     # REPO 与 WORK_DIR 路径
```

重新登录 CPU 开发机后，在 Bash 中恢复路径。

```bash
export PATH="$HOME/.local/bin:$PATH"
source "$HOME/fast-rua-repro/session.env"
cd "$REPO"
```

## 2. CPU 安装共享环境及权重

推理和 RL 共享 checkout、工作目录、SAM3 进程和仿真资产。各进程使用自己所需的 Python 和 CUDA 包。

| 路径 | 用途 |
| --- | --- |
| `$WORK_DIR/envs/policy` | Python 3.11，策略 harness、模型/SAM3 调用及仿真 RPC |
| `$WORK_DIR/envs/sam3` | Python 3.11。在 CPU 上安装 SAM3 源码、Python 依赖、Torch 2.7.0 CPU wheel，下一节换 cu128 |
| `$WORK_DIR/envs/server` | 独立服务，Python 3.12、vLLM、Torch cu130 |
| `$WORK_DIR/envs/verl` | patched veRL、Fast-RUA、vLLM rollout。CPU 先装包，B200 再装/编译 GPU 扩展 |
| `$WORK_DIR/envs/libero` 与 `harness/.venvs/bench-libero` | 前者是上游原生 LIBERO 基础运行时，后者是本手册推理和 RL harness 实际调用的 Python 3.11 仿真进程 |
| `$WORK_DIR/envs/{mesa,egl_glvnd,rua-harness-host}` | 软件 EGL、NVIDIA EGL dispatch 和 GLib 宿主库 |

```bash
cd "$REPO"
mkdir -p "$WORK_DIR"
bash b200/install_cpu.sh core 2>&1 | tee "$WORK_DIR/install-cpu-core.log"
ls -l harness/config/env.sh harness/.bench-data/libero-pro/env.sh
```

`core` 安装 uv、Python、推理服务、SAM3、原版 LIBERO 和 veRL，再调用 `harness/scripts/setup/setup_libero.sh` 获取固定的 RLinf 源码及 Hugging Face 资产。这个子脚本生成 `harness/.bench-data/libero-pro/env.sh`，`core` 在最后写入 `harness/config/env.sh`。等上面的命令成功并列出两个文件，再继续。

### 原版 LIBERO 的 robosuite 补丁换行

`robosuite==1.4.0` 的 wheel 中，`robosuite/macros.py` 使用 CRLF 换行。锁定的 Fast-RUA 提交里，关闭 `/tmp/robosuite.log` 的补丁却用 LF 存储修改行和上下文。`patch` 逐行匹配时会报 `Hunk #1 FAILED at 41 (different line endings)`。`core` 遇到错误立即退出，因此后面的 LIBERO-PRO 安装和两个 `env.sh` 都还没执行到。

已在 B200 checkout 的 `b200/install_cpu.sh` 中修复。脚本在安装原版 LIBERO 前自动把补丁的修改行和上下文转成 CRLF。若遇到上述报错，查看 `$WORK_DIR/install-cpu-core.log`，并确认当前 Git 提交包含这个修复，再重跑 `core`。

### 下载模型权重

下载推理模型、draft、SAM3 及两个 RL 起点。

```bash
cd "$REPO"
HF="$WORK_DIR/envs/sam3/bin/hf"
export HF_HOME="$WORK_DIR/cache/hf"
unset HF_HUB_OFFLINE
"$HF" auth login
"$HF" download facebook/sam3 sam3.pt --local-dir "$REPO/checkpoints/sam3"
"$HF" download Haodong082399/Fast-RUA-27B-RL --local-dir "$REPO/checkpoints/Fast-RUA-27B-RL"
"$HF" download z-lab/Qwen3.8-27B-DFlash2 --local-dir "$REPO/checkpoints/Qwen3.8-27B-DFlash2"
"$HF" download Haodong082399/Fast-RUA-4B-SFT --local-dir "$REPO/checkpoints/Fast-RUA-4B-SFT"
"$HF" download Haodong082399/Fast-RUA-27B-SFT --local-dir "$REPO/checkpoints/Fast-RUA-27B-SFT"
test -s "$REPO/checkpoints/sam3/sam3.pt"
for model in Fast-RUA-27B-RL Qwen3.8-27B-DFlash2 Fast-RUA-4B-SFT Fast-RUA-27B-SFT; do
  test -s "$REPO/checkpoints/$model/config.json" || printf 'missing checkpoint %s\n' "$model"
done
```

若 HF 返回 401/403，先确认同一账号已获 `facebook/sam3` 的访问权限。

## 3. B200 配置与单卡推理

### 3.1 GPU 安装

第 2 节的 CPU 安装完成后，在 CPU 登录机提交单卡 B200 构建作业。GPU 容器安装 veRL 时还会访问 GitHub 拉取依赖。下面用本次复现提供的代理 `http://192.168.48.27:18000`，通过 `-e` 把代理传给 GPU 作业。换账号或网络时用该 GPU 队列可访问的代理。

```bash
PROXY=http://192.168.48.27:18000
ssmlp submit -c para -q b200 -n 1 --gpu 1 -j rua-fresh-gpu-build -p normal \
  -i cr.shengshu1.zz1.paratera.com/train/ss-vidu:v2.2.5 \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "http_proxy=$PROXY" -e "https_proxy=$PROXY" --tail-log \
  -- bash "$REPO/b200/install_gpu.sh"
```

构建成功后，从登录机提交下面的作业，单独检查 CUDA 和 Python 导入。日志应包含 server、veRL 和 SAM3 的 CUDA 检查结果。

```bash
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-gpu-check -p normal --gpu 1 \
  -i cr.shengshu1.zz1.paratera.com/train/ss-vidu:v2.2.5 \
  -e "WORK_DIR=$WORK_DIR" --tail-log \
  -- bash "$REPO/b200/install_gpu.sh" --check
```

GPU 脚本确认计算能力 `10.0`，用 `CUDA_ARCH=10.0` 安装 FlashAttention 和 LMCache 等 GPU 组件。单卡环境编译默认 `MAX_JOBS=2`，可按有效内存调整。SAM3 先卸载 CPU Torch 和 torchvision，再装 Torch 2.7.0 / torchvision 0.22.0 的 cu128 wheel。GPU gate 要打印 server、veRL 和 SAM3 的 CUDA 设备信息。新环境不通过时优先看驱动、`/dev/shm`、编译日志和实际镜像限制。若遇到 Python 3.11 加载系统 Python 3.12 的 Torch 符号错误，检查进程是否继承了镜像的 `PYTHONPATH` 或 `LD_LIBRARY_PATH`。配套 launcher 会清理这些变量。

本次首次 GPU 安装中，FlashAttention 2.8.3.post1 编译耗时较长，接近40 mins。随后移到了 SAM3 环境的 Torch 切换，日志显示 `Found existing installation: torch 2.7.0+cpu`。这是 GPU 脚本卸载 CPU wheel、改装 Torch 2.7.0 / torchvision 0.22.0 cu128 wheel 的阶段。它需要从 PyTorch CUDA wheel 源下载较大的 GPU wheel 和配套 CUDA 依赖，所需时间取决于代理和下载速度。

看到这条日志时先继续观察同一 job 的日志，不要提交第二个 GPU 安装任务。检查后续是否出现 pip 下载进度、安装结束信息以及最终的 SAM3 CUDA 检查。若日志长期停在这里且没有下载或进度输出，再用 `ssmlp job info JOB_ID` 和 `ssmlp job logs JOB_ID --tail 100` 检查作业是否仍运行，并核对 `https_proxy` 是否已传入。该步骤中断可能留下没有可用 Torch 的 SAM3 环境，恢复时在当前 job 结束后重跑完整 GPU 安装。

### 3.2 一次 LIBERO 闭环推理

GPU 安装通过后，在 CPU 登录机提交渲染作业。第一次跑时先按第 4.1 节检查 GPU 容器的图形驱动。

```bash
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-libero-smoke -p normal --gpu 1 \
  -i cr.shengshu1.zz1.paratera.com/train/ss-vidu:v2.2.5 \
  -e "WORK_DIR=$WORK_DIR" \
  -e VLLM_GPUS=0 -e SIM_GPUS=0 -e EGL=0 -e SAM3_GPU=0 \
  -e GPU_MEM_UTIL=0.65 -e SPEC_METHOD=dflash \
  -e TASK=libero_spatial_t0 -e SEED=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/b200/smoke_libero.sh"
```

流程是 SAM3（18300）→ vLLM（18080）→ OpenAI-compatible gateway（48710）→ policy harness 与仿真。检查 `$WORK_DIR/runs/libero-smoke-*/server_logs/` 和 `harness/logs/sam3_<host>_18300.log`。有效冒烟应看到相机观测、至少一轮模型回复和工具调用，以及正常结束的 `result.json`。任务成功另看 `success`。需要定位推理启动问题时用 `SPEC_METHOD=none` 重试。27B 发布版使用 DFlash2 或无投机解码，4B 回归用 `SPEC_METHOD=none`。

## 4. 仿真环境与渲染

### 4.1 LIBERO 与 RoboTwin 2.0

LIBERO 环境已在第 2 节建立。RoboTwin 先在 CPU 登录机直接执行下面的安装命令，准备 Python 3.11、SAPIEN、Torch cu128 和 HF 资产。

```bash
cd "$REPO"
bash b200/install_cpu.sh robotwin
```

CPU 安装结束后，从登录机提交单卡 B200 作业，在作业里构建并检查 cuRobo CUDA 扩展。

```bash
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-robotwin-build -p normal --gpu 1 \
  -i cr.shengshu1.zz1.paratera.com/train/ss-vidu:v2.2.5 \
  -e "WORK_DIR=$WORK_DIR" -e TORCH_CUDA_ARCH_LIST=10.0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/harness/scripts/setup/setup_robotwin.sh" cudatk curobo check env
```

检查 `harness/.bench-data/robotwin/logs/curobo_build.log` 和生成的 `env.sh`。RoboTwin 使用 rlinf-robotwin-runtime 0.1.1 和 cuRobo v0.7.8，脚本自行下载 CUDA 12.8 编译工具链。

如果这个构建作业下载工具链或源码超时，按第 3.1 节验证代理，再在构建命令的 `--` 前加 `-e "http_proxy=$PROXY" -e "https_proxy=$PROXY"`。

#### EGL 和 Vulkan 怎么配

| benchmark | 渲染进程需要 |
| --- | --- |
| LIBERO / LIBERO-PRO | MuJoCo headless EGL，`MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`，作业中按 EGL 设备 index 选卡 |
| RoboTwin | SAPIEN 的 NVIDIA Vulkan ICD，同时可能加载 GLVND `libEGL.so.1`。需 CUDA cuRobo 扩展 |
| LIBERO 在线 RL | Mesa EGL 的 CPU llvmpipe，分给 `libero` CPU slots |

从 CPU 登录机提交下面的检查作业。CPU 登录机可能只能看到 Vulkan loader。`egl_glvnd` 可读说明共享文件已准备好，NVIDIA 库和 ICD 要在 GPU 容器里查。

```bash
ssmlp submit -c para -q b200 -n 1 --gpu 1 -j rua-check-graphics -p normal \
  -e "WORK_DIR=$WORK_DIR" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash -c '
    set -eu
    nvidia-smi -L
    printenv NVIDIA_DRIVER_CAPABILITIES
    drivers=$(ldconfig -p)
    printf "%s\n" "$drivers" | grep -E "lib(EGL(_nvidia)?|GLX_nvidia|vulkan)\.so"
    printf "%s\n" "$drivers" | grep -Fq "libEGL_nvidia.so.0"
    icds=$(find /etc/vulkan/icd.d /usr/share/vulkan/icd.d \
      -maxdepth 1 -iname "*nvidia*.json" -print 2>/dev/null || true)
    test -n "$icds"
    printf "%s\n" "$icds"
    test -r "$WORK_DIR/envs/egl_glvnd/libEGL.so.1"
    cat "$WORK_DIR/envs/egl_glvnd/10_nvidia.json"
  '
```

本次 GPU 作业查到了 B200、`libEGL_nvidia.so.0`、`libGLX_nvidia.so.0`、`libvulkan.so.1` 和 `/etc/vulkan/icd.d/nvidia_icd.json`。共享目录的 `10_nvidia.json` 指向 `libEGL_nvidia.so.0`。若 GPU 作业只列出 `libvulkan.so.1`，检查镜像和 NVIDIA 图形驱动挂载。实际渲染用第 3.2 节的相机观测与 `result.json` 验收。

`egl_glvnd` 在全新安装时由 CPU 脚本构造，只放 `libEGL.so.1` 等 dispatch 库。wrapper 给仿真子进程设置其 `LD_LIBRARY_PATH` 和 `__EGL_VENDOR_LIBRARY_FILENAMES`，实际驱动 `libEGL_nvidia.so.0` 由 GPU 镜像提供。RoboTwin 的 `VK_ICD_FILENAMES` 取作业内可读的 NVIDIA ICD。GPU 显示可见但 SAPIEN 没有渲染设备时查 Vulkan loader、ICD 和 graphics capability。LIBERO wrapper 也可在缺 NVIDIA vendor 时用 Mesa llvmpipe 闭环，记录对应后端以便分析 latency。

### 4.2 RoboLab-120

RoboLab 在 CPU 登录机上安装独立的 Isaac Sim / Isaac Lab 运行时。安装脚本固定 RoboLab 源码版本，使用 Python 3.11.17 和 `uv sync --frozen --extra isaac51` 准备依赖，并调用 Git LFS 获取大文件。下面沿用这种安装方式，在当前用户的 `HOME` 下准备 Linux x86_64 版 Git LFS 3.5.1，再安装 RoboLab。[Git LFS 3.5.1 发布页](https://github.com/git-lfs/git-lfs/releases/tag/v3.5.1)

```bash

cd "$REPO"
lfs_dir="$HOME/git-lfs-3.5.1"
if [[ ! -x "$lfs_dir/git-lfs" ]]; then
  mkdir -p "$lfs_dir"
  archive="$WORK_DIR/git-lfs-linux-amd64-v3.5.1.tar.gz"
  curl -fL --retry 3 \
    https://github.com/git-lfs/git-lfs/releases/download/v3.5.1/git-lfs-linux-amd64-v3.5.1.tar.gz \
    -o "$archive"
  printf '%s  %s\n' 6f28eb19faa7a968882dca190d92adc82493378b933958d67ceaeb9ebe4d731e "$archive" |
    sha256sum -c -
  tar -xzf "$archive" -C "$lfs_dir" --strip-components=1
fi
export PATH="$lfs_dir:$PATH"
command -v git-lfs
git lfs version
bash b200/install_cpu.sh robolab
test -x "$WORK_DIR/envs/robolab/bin/python"
test -s "$WORK_DIR/robolab_runtime/omni_config/omniverse.toml"
test -d "$WORK_DIR/robolab_runtime/omni_content"
test -d "$WORK_DIR/robolab_runtime/host/lib"

```

B200 使用 NVIDIA Vulkan，配套 launcher 给 Isaac 子进程设置 `ROBOLAB_FAST_RUA_ROOT`、`OMNI_CONFIG_PATH`、runtime `host/lib`，并通过 `LD_PRELOAD` 指向新 RoboLab venv 的 `libnvrtc.so.12`。批量和冒烟都使用同一套新资产。确认第 3.1 节 GPU 安装和 CUDA 检查通过后，再提交冒烟作业，验收两路相机 RGB-D 和一次策略闭环。

```bash
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-robolab-probe -p normal --gpu 1 \
  -i cr.shengshu1.zz1.paratera.com/train/ss-vidu:v2.2.5 \
  -e "WORK_DIR=$WORK_DIR" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/b200/check_robolab.sh"
```

作业输出新建的 `$WORK_DIR/runs/robolab-probe.*` 目录，检查 `ROBOLAB_RGBD_OK`、`ROBOLAB_POLICY_OK`、两张图、`isaac-sim.log` 和有效 `result.json`。冒烟只跑 4 turns。正式评测保持官方 `WRIST_LEFT` 相机，wrist RGB-D 旋转 180°，原生桌高和官方提示。

## 5. 批量评测和成功指标

```bash
cd "$REPO"
TAG=$(date -u +%Y%m%dT%H%M%SZ)
ssmlp submit -c para -q b200 -n 1 -j rua-pro-s20 -p normal --gpu 1 \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "MODEL_PATH=$REPO/checkpoints/Fast-RUA-27B-RL" \
  -e "DRAFT_MODEL=$REPO/checkpoints/Qwen3.8-27B-DFlash2" \
  -e SPEC_METHOD=dflash -e MAX_RUNNING=1 -e "RUN_NAME=libero_pro_s20_$TAG" -e SEEDS=20 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/test/run_libero_full.sh"

ssmlp submit -c para -q b200 -n 1 -j rua-twin-s1 -p normal --gpu 1 \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "MODEL_PATH=$REPO/checkpoints/Fast-RUA-27B-RL" \
  -e "DRAFT_MODEL=$REPO/checkpoints/Qwen3.8-27B-DFlash2" \
  -e SPEC_METHOD=dflash -e MAX_RUNNING=1 -e "RUN_NAME=robotwin_rand_s1_$TAG" \
  -e TASK_CONFIG=demo_randomized -e SEEDS_PER_TASK=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/test/run_robotwin_full.sh"

ssmlp submit -c para -q b200 -n 1 -j rua-lab-s0 -p normal --gpu 1 \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "MODEL_PATH=$REPO/checkpoints/Fast-RUA-27B-RL" \
  -e "DRAFT_MODEL=$REPO/checkpoints/Qwen3.8-27B-DFlash2" \
  -e SPEC_METHOD=dflash -e MAX_RUNNING=1 -e "RUN_NAME=robolab120_s0_$TAG" -e SEED=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics --tail-log \
  -- bash "$REPO/test/run_robolab_120.sh"
```

| Benchmark | 选样口径 | 应报告 |
| --- | --- | --- |
| LIBERO-PRO | 4 个原版 suite × 4 个扰动，去除 4 个官方无初始状态任务，seed 20 有 156 集。test seeds 20–29 共 1,560 集 | 总 SR、原始 suite 与扰动组 SR、各自分母。原版 LIBERO 的 RL validation 见第 7 节 |
| RoboTwin 2.0 | 每种 `TASK_CONFIG` 各 50 任务，每任务 1 或 5 或 15 个冻结 test seed。分别跑 `demo_clean` 与 `demo_randomized` | 分配置汇报总 SR、每任务 SR 与覆盖 |
| RoboLab-120 | `robolab_val.json` 冻结 120 个任务。示例 seed 0，另跑 seed 1 时共 240 集 | 原生仿真 verdict 的 `success`，辅以 `reward`、`env_end_reason` |

产物是 `harness/results/<RUN_NAME>/<episode>/`、`harness/logs/<RUN_NAME>.todo`、`harness/logs/<RUN_NAME>.events` 和本次服务日志。

### 5.1 可选的 LIBERO 八卡评测

现场已经使用过的 LIBERO 多 GPU 评测提交方式如下。`-n 1` 是一个副本，`-p high` 指定优先级，`-e` 传环境变量，`--` 后是作业启动命令。最后的 `8` 是脚本参数。模型路径要对应本次实际产出的 checkpoint。

```bash
ssmlp submit -c para -q b200 -n 1 -j libero-opd-8g -p high \
  -e "MODEL_PATH=$REPO/checkpoints/checkpoints/Fast-RUA-27B-RL" \
  -e "WORK_DIR=$WORK_DIR" \
  -e "SPEC_METHOD=dflash" \
  -e "RUN_NAME=libero_rl_dflash_s20_Fast-RUA-27B-RL" \
  -e "SEEDS=20" \
  -e "MAX_RUNNING=12" \
  --tail-log \
  -- bash "$REPO/test/run_libero_full_multigpu.sh" 8
```

## 6. 测 latency

```bash
cd "$REPO"
RUN_NAME=libero_pro_s20_$TAG  # TAG 改成提交时实际保存的值
RESULT_DIR="$REPO/harness/results/$RUN_NAME"
python3 test/tool/episode_timing.py --all "$RESULT_DIR"
```

脚本输出 `harness/results_stat/<RUN_NAME>.json`，单集输出在同名子目录。它按有 `seconds` 的 result 收集尝试 。


| 计时 | 取值与解读 |
| --- | --- |
| Episode wall | `result.json.seconds`，含 simulator startup/reset、模型、工具、执行和收尾。报告 median/p95 |
| Open/reset | `result.json.open_s`，单独报告；`wall - open` 表示 open 之后的运行时间 |
| Model per turn | `events.jsonl` 中同一 turn 的 `reply.seconds` 求和，再对全体 turn 求 mean/median/p95。包括客户端、gateway、vLLM 以及 retry/backoff，代表应用层请求至完整响应 |
| Tool / simulation | `tool_call_timing` 中 `simulator_s`、`physics_s`、`observation_s` 与 `non_sim_s`。如果当前记录缺少对应字段，标为未采集 |
| SAM3 | `sam3` 事件的 `s` 按请求统计。多相机请求可以并行，叠加值可能高于该 step 的 wall |
| 冷启动 / 吞吐 | 冷启动单独取服务就绪日志和各集 `open_s`。Sweep 总吞吐用有效 episode 数除以作业实际评测墙钟。并发时，各集 wall 的和会重复计算重叠时间 |


## 7. B200 单节点在线 RL、导出和回归

Ray 启动本地 SAM3、LIBERO server 池及独立 rollout worker。vLLM 对每个初始状态生成一组轨迹，成功给 1，失败给 0。GRPO 算组内优势，DAPO 按 reward 方差筛掉同分组。FSDP2 更新 actor，随后同步新权重给 rollout。`BATCH × N` 是用于更新的规模，实际生成量随筛选变化。仿真使用 CPU Mesa EGL/llvmpipe。在同一个八卡节点上，actor 和 rollout 分时用卡，SAM3 默认共享第 7 卡。

### 7.1 推荐先跑 4B 两步短闭环

确认 `Fast-RUA-4B-SFT`、第 2 节 CPU 仿真和第 3 节 GPU 安装已完成。先静态查看最终参数，再提交。提交使用一个完整八卡节点，队列的单节点默认规格需要满足 8 张 B200。脚本会检查 GPU 数量和型号。

```bash
cd "$REPO"
RUN4="$WORK_DIR/runs/grpo4_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
test -s "$REPO/checkpoints/Fast-RUA-4B-SFT/config.json"
DRY_RUN=1 RUN="$RUN4" STEPS=2 BATCH=4 N=8 TEST_FREQ=2 SAVE_FREQ=2 \
  bash rl/scripts/run_rl_libero_4b_node1_job.sh

ssmlp submit -c para -q b200 -n 1 -j rua-fresh-grpo4-smoke -p normal \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "RUN=$RUN4" -e "MODEL=$REPO/checkpoints/Fast-RUA-4B-SFT" -e STEPS=2 -e BATCH=4 -e N=8 -e SESSIONS_PER_REPLICA=8 \
  -e LIBERO_SERVERS_PER_NODE=16 -e VAL_BEFORE_TRAIN=true -e TEST_FREQ=2 -e SAVE_FREQ=2 \
  --tail-log -- bash "$REPO/rl/scripts/run_rl_libero_4b_node1_job.sh"
```

输出包括 `RUN/ray-head.log`、`train.log`、`metrics_*.jsonl`、`val_dumps/`、`hydra/*/.hydra/config.yaml`、`ckpt/global_step_2/actor/` 和 `best_checkpoints/best.json`。验证会跑原版 LIBERO 四个 suite。检查 step 0 和训练后验证，检查 `timing_s/gen`、`timing_s/adv`、`timing_s/update_actor`、`timing_s/update_weights`。在同一节点应看到 Ray 资源 `GPU=8`、`trainer=8` 与对应数量的 LIBERO slots。采样卡住时查看 `progress.json` 的 finished、judged、accept、zero、one，并核对 SAM3 health 与 simulator 日志。

该公开配方的 `libero_all_train.json` 包含 trial 0–49，`libero_all_val.json` 用 40–49。四套 validation 的 `macro_mean@1` 是内部指标。

### 7.2 4B 长跑或 27B 配方

4B 实验规模为单节点八卡，FSDP8/SP2，四个 TP2 vLLM replica，32 个 LIBERO server。扩长时给每次 run 新名字，重复短跑的环境。

```bash
RUN4_LONG="$WORK_DIR/runs/grpo4_full_$(date -u +%Y%m%dT%H%M%SZ)"
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-grpo4-full -p normal \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "RUN=$RUN4_LONG" -e "MODEL=$REPO/checkpoints/Fast-RUA-4B-SFT" \
  -e STEPS=500 -e BATCH=16 -e N=8 \
  -e LIBERO_SERVERS_PER_NODE=32 -e SESSIONS_PER_REPLICA=8 \
  -e ACTOR_LR=1e-6 -e MAX_RESPONSE=32768 \
  -e VAL_BEFORE_TRAIN=true -e TEST_FREQ=25 -e SAVE_FREQ=25 \
  --tail-log -- bash "$REPO/rl/scripts/run_rl_libero_4b_node1_job.sh"
```

27B 使用同一套推理和 RL 环境及公开 `Fast-RUA-27B-SFT` 起点，单节点 FSDP8/SP8 与 TP2 rollout。先验证两步 actor 更新和 checkpoint。长跑可用 `STEPS=100 BATCH=12 N=8 SAVE_FREQ=10`。配套 27B 脚本在新 checkpoint 成功提交前保留可恢复状态，写盘时预留新旧两个 checkpoint 的空间。

```bash
RUN27="$WORK_DIR/runs/grpo27_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
ssmlp submit -c para -q b200 -n 1 -j rua-fresh-grpo27-smoke -p normal \
  -e "REPO=$REPO" -e "WORK_DIR=$WORK_DIR" \
  -e "RUN=$RUN27" -e "MODEL=$REPO/checkpoints/Fast-RUA-27B-SFT" \
  -e STEPS=2 -e BATCH=4 -e N=4 -e SESSIONS_PER_REPLICA=4 -e SAVE_FREQ=2 \
  --tail-log -- bash "$REPO/b200/run_libero_rl_b200.sh" trainer.val_before_train=false trainer.test_freq=-1
```

续训在上一作业退出后复用同一 `RUN`、初始 `MODEL` 和配置，veRL 按 `ckpt/latest_checkpointed_iteration.txt` 自动恢复。27B launcher 复用 RUN 时额外给新的 `LAUNCH_ID`。原版 27B 多机 YAML 可按 `rl/README.md` 启两个 trainer 与三个 rollout，每机八卡，每 rollout 节点注册 32 个 LIBERO slot。本手册的端到端验收走单节点全流程。
