#!/usr/bin/env bash
# Build the tools needed to capture new GPU traces for HBF-Sim on a Blackwell
# (sm_120) GPU: NVBit 1.8.2 and HBF-Sim's Accel-Sim tracer, compiled for sm_120.
# Not needed to replay HBF-Sim's bundled Qwen3 trace.
#
# Usage: bash scripts/validation/setup_nvbit_tracer.sh <hbfsim_dir> <nvbit_dir>
#   CUDA_HOME  CUDA toolkit, 12.8 or newer (sm_120); default /usr/local/cuda-12.8
#   ARCH       target GPU architecture (default sm_120)
# Capture: CUDA_INJECTION64_PATH=<hbfsim_dir>/util/tracer_nvbit/tracer_tool/tracer_tool.so <app>
# (cuobjdump from CUDA 12.8+ must be first on PATH; older ones reject sm_120).
set -euo pipefail
HBFSIM=$(realpath "${1:?HBF-Sim directory (from setup_hbfsim.sh)}")
NVBIT_DIR=$(realpath -m "${2:?directory for NVBit}")
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export PATH=$CUDA_HOME/bin:$PATH
ARCH=${ARCH:-sm_120}
NVBIT_VERSION=1.8.2

mkdir -p "$NVBIT_DIR" && cd "$NVBIT_DIR"
if [ ! -d nvbit_release_x86_64 ]; then
  curl -fsSL -o "nvbit-$NVBIT_VERSION.tar.bz2" \
    "https://github.com/NVlabs/NVBit/releases/download/v$NVBIT_VERSION/nvbit-Linux-x86_64-$NVBIT_VERSION.tar.bz2"
  tar -xjf "nvbit-$NVBIT_VERSION.tar.bz2"
fi

cd "$HBFSIM/util/tracer_nvbit"
ln -sfn "$NVBIT_DIR/nvbit_release_x86_64" nvbit_release
make -C tracer_tool ARCH="$ARCH"
echo "tracer: $HBFSIM/util/tracer_nvbit/tracer_tool/tracer_tool.so (NVBit $NVBIT_VERSION, $ARCH)"
