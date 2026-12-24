#!/usr/bin/env bash
# Use the Python 3.11 simulator environment with CPU Mesa only.
set -euo pipefail
export LD_LIBRARY_PATH="${LIBERO_MESA_DIR:?}/lib${RUA_HARNESS_HOST_LIB:+:$RUA_HARNESS_HOST_LIB}"
export PYTHONNOUSERSITE=1
exec "${LIBERO_BENCH_PYTHON:?}" "$@"
