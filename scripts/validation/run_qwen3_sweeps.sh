#!/usr/bin/env bash
# Reproduce the LLMSimulator side of the Qwen3-1.7B validation sweeps.
#
#   rtx   : RTX PRO 4500, batch {1,4,16,64} x context {29,1024,4096},
#           memory efficiency 1.0 (peak) and 0.823 (measured copy).
#           Compare with scripts/validation/vllm_decode_sweep.py on the GPU.
#   hbm   : one H100, same grid subset, analytical memory vs Ramulator2.
#
# Usage (from the repo root, after building):
#   bash scripts/validation/run_qwen3_sweeps.sh rtx|hbm > out.csv
# Prints CSV: sweep,variant,batch,context,step_ms. Step time = Total / iter.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/build/validation_tmp"; mkdir -p "$WORK"
mode="${1:?rtx or hbm}"

run_point() {  # base variant batch context [sed expressions...]
  local base=$1 variant=$2 b=$3 c=$4; shift 4
  local cfg="$WORK/${mode}_${variant}_b${b}_c${c}.yaml"
  sed -E -e "s/max_batch_size: [0-9]+/max_batch_size: $b/" \
         -e "s/input_len: [0-9]+/input_len: $c/" "$@" "$base" > "$cfg"
  local out; out=$(cd "$ROOT/build" && ./run "$cfg" 2>&1)
  local iter; iter=$(grep -E '^  iter:' "$cfg" | awk '{print $2}')
  echo "$out" | awk -v s="$mode" -v v="$variant" -v b="$b" -v c="$c" -v it="$iter" \
    '/^Total: [0-9.]+$/ {printf "%s,%s,%s,%s,%.4f\n", s, v, b, c, $2/it/1e6}'
}

echo "sweep,variant,batch,context,step_ms"
case "$mode" in
  rtx)
    base="$ROOT/configs/validation/rtx4500_qwen3_1p7b.yaml"
    for c in 29 1024 4096; do for b in 1 4 16 64; do
      run_point "$base" peak_bw   $b $c -e 's/hbm_bandwidth_efficiency: [0-9.]+/hbm_bandwidth_efficiency: 1.0/'
      run_point "$base" eff_0.823 $b $c
    done; done ;;
  hbm)
    base="$ROOT/configs/validation/h100_qwen3_1p7b_hbm.yaml"
    for bc in "1 29" "1 1024" "16 1024" "64 4096" "128 2048"; do set -- $bc
      run_point "$base" analytical $1 $2
      run_point "$base" ramulator2 $1 $2 -e 's/use_ramulator: off/use_ramulator: on/'
    done ;;
  *) echo "unknown sweep: $mode" >&2; exit 2 ;;
esac
