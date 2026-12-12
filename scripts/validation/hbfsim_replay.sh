#!/usr/bin/env bash
# Replay HBF-Sim's bundled Qwen3-1.7B decode trace (or its first K kernels)
# with a chosen SM count. Only -gpgpu_n_clusters changes versus HBF-Sim's
# artifact/configs/qwen3.config (published run: 8 SMs, 352,434,530 cycles).
#
# Needs HBF-Sim (github.com/jager197/accel-sim-hbf) built, with its Qwen3
# trace prepared (`make prepare-qwen`). patch/hbfsim_sm120.patch is only
# needed for traces captured on sm_120 (Blackwell) GPUs, not for this one.
#
# Usage: HBFSIM_ROOT=~/tools/accel-sim-hbf \
#        bash scripts/validation/hbfsim_replay.sh <num_sms> <out_dir> [first_k_kernels]
# Output: <out_dir>/run/run.log (gpu_tot_sim_cycle) and run/hbf.csv (per request).
set -euo pipefail
N=${1:?number of SMs}; OUT=$(realpath -m "${2:?output directory}"); K=${3:-all}
ROOT=${HBFSIM_ROOT:?set HBFSIM_ROOT to the accel-sim-hbf clone}
TRACES=$ROOT/artifact_runs/inputs/qwen3
[ -d "$OUT/run" ] && { echo "refusing to reuse $OUT/run" >&2; exit 2; }
mkdir -p "$OUT"

LIST=$TRACES/kernelslist.g
if [ "$K" != all ]; then
  mkdir -p "$OUT/traces"
  head -n "$K" "$TRACES/kernelslist.g" > "$OUT/traces/kernelslist.g"
  while read -r k; do ln -sf "$TRACES/$k" "$OUT/traces/$k"; done < "$OUT/traces/kernelslist.g"
  LIST=$OUT/traces/kernelslist.g
fi

sed -e "s/^-gpgpu_n_clusters .*/-gpgpu_n_clusters $N/" \
    -e "s|^-gpgpu_hbf_trace_file .*|-gpgpu_hbf_trace_file \"$OUT/run/hbf.csv\"|" \
    "$ROOT/artifact/configs/qwen3.config" > "$OUT/gpgpusim.config"

GS=$ROOT/gpu-simulator/gpgpu-sim
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda} GPGPUSIM_ROOT=$GS REPO_ROOT=$ROOT \
  ICXT_CFG=$GS/configs/tested-cfgs/SM7_QV100/config_volta_islip.icnt \
  LD_LIBRARY_PATH=$(ls -d "$GS"/lib/gcc-*/cuda-*/release | head -1) RUN_TIMEOUT=172800
bash "$ROOT/experiments/common/run_sim.sh" "$OUT/run" "$OUT/gpgpusim.config" \
  "$ROOT/gpu-simulator/bin/release/accel-sim.out" -config "$OUT/gpgpusim.config" -trace "$LIST"
grep gpu_tot_sim_cycle "$OUT/run/run.log" | tail -1
