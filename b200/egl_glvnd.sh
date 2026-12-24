#!/usr/bin/env bash
# Install dispatch libraries only. The NVIDIA vendor library comes from the GPU job.
set -euo pipefail
: "${WORK_DIR:?Set WORK_DIR to the new shared runtime directory}"
glvnd=$WORK_DIR/envs/egl_glvnd
mesa=$WORK_DIR/envs/mesa
mkdir -p "$glvnd"
for lib in libEGL.so.1 libGLdispatch.so.0 libOpenGL.so.0 libGL.so.1 libGLX.so.0; do
    test -e "$mesa/lib/$lib"
    ln -sfn "$mesa/lib/$lib" "$glvnd/$lib"
done
printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$glvnd/10_nvidia.json"
