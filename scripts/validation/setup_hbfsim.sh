#!/usr/bin/env bash
# Set up HBF-Sim (github.com/jager197/accel-sim-hbf) as used for
# docs/validation.md: clone at the pinned commit, apply
# patch/hbfsim_sm120.patch, build, and unpack the bundled Qwen3-1.7B trace.
#
# Needs a CUDA toolkit (12.8+ for Blackwell; HBF-Sim's own build works with
# its documented versions), git, make, g++, python3.
#
# Usage: bash scripts/validation/setup_hbfsim.sh <dest_dir> [--no-qwen]
#   CUDA_INSTALL_PATH  CUDA toolkit to build against (default /usr/local/cuda-12.8)
#   JOBS               parallel build jobs (default: nproc)
# Afterwards: HBFSIM_ROOT=<dest_dir> bash scripts/validation/hbfsim_replay.sh ...
set -euo pipefail
HBFSIM_URL=https://github.com/jager197/accel-sim-hbf.git
HBFSIM_COMMIT=14753a5   # 2026-11-19, the version validated here

DEST=$(realpath -m "${1:?destination directory}")
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-12.8}
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
JOBS=${JOBS:-$(nproc)}

[ -e "$DEST" ] && { echo "refusing to overwrite $DEST" >&2; exit 2; }
git clone "$HBFSIM_URL" "$DEST"
cd "$DEST"
git checkout -q "$HBFSIM_COMMIT"
# sm_120 (Blackwell) traces: accept binary version 120 with the Ampere opcode
# map and add the two opcodes it lacks (LDCU, VIMNMX). Not needed for the
# bundled Qwen3 trace (version 86), harmless for it.
git apply "$REPO/patch/hbfsim_sm120.patch"
make bootstrap
make build JOBS="$JOBS"
if [ "${2:-}" != "--no-qwen" ]; then
  make prepare-qwen
fi
echo "HBF-Sim ready: $DEST (commit $HBFSIM_COMMIT + sm_120 patch)"
