# Source this before starting a B200 job's runtime processes.
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LIBRARY_PATH CPATH
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PYTHONNOUSERSITE=1
export NO_PROXY='*' no_proxy='*'
: "${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}"
# Some images use a pre-CUDA-13 driver with a mounted compatibility userspace.
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    b200_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
    source "$b200_root/scripts/setup_cloud_cuda.sh"
    unset b200_root
fi
