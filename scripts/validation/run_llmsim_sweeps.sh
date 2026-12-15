#!/usr/bin/env bash
# Reproduce the LLMSimulator side of the real-GPU and Ramulator2 validation sweeps.
#
# MODEL (second argument, RTX modes only) selects
# configs/validation/rtx4500_<MODEL>.yaml: qwen3_1p7b (default), llama3p2_1b,
# llama3p1_8b. The hbm mode always uses Qwen3-1.7B on one H100.
#
#   rtx   : RTX PRO 4500, batch {1,4,16,64} x context {29,1024,4096},
#           memory efficiency 1.0 (peak) and 0.823 (measured copy).
#           Compare with scripts/validation/vllm_decode_sweep.py on the GPU.
#   hbm   : one H100, same grid subset, analytical memory vs Ramulator2.
#   rtx_long : RTX PRO 4500, long context: context {8192,16384,32768} x
#           batch {1,4,16}, points that fit the 32 GB KV capacity only
#           (same grid as vllm_decode_sweep.py --max-kv-tokens 180000).
#   rtx_shared : RTX PRO 4500, B requests sharing an S-token prefix plus
#           1024 private tokens; prints one layer's attention time (from the
#           memory trace) with the shared compute charged once ("amortized")
#           or per request. Compare with shared_prefix_attention.py.
#           Prints sweep,variant,batch,shared,attn_us instead of step_ms.
#
# Usage (from the repo root, after building):
#   bash scripts/validation/run_llmsim_sweeps.sh rtx|hbm|rtx_long|rtx_shared [MODEL] > out.csv
# Prints CSV: sweep,variant,batch,context,step_ms. Step time = Total / iter.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/build/validation_tmp"; mkdir -p "$WORK"
mode="${1:?rtx, hbm, rtx_long or rtx_shared}"
model="${2:-qwen3_1p7b}"
RTX_CFG="$ROOT/configs/validation/rtx4500_${model}.yaml"
[ -f "$RTX_CFG" ] || { echo "no config $RTX_CFG" >&2; exit 2; }

run_point() {  # base variant batch context [sed expressions...]
  local base=$1 variant=$2 b=$3 c=$4; shift 4
  local cfg="$WORK/${model}_${mode}_${variant}_b${b}_c${c}.yaml"
  sed -E -e "s/max_batch_size: [0-9]+/max_batch_size: $b/" \
         -e "s/input_len: [0-9]+/input_len: $c/" "$@" "$base" > "$cfg"
  local out; out=$(cd "$ROOT/build" && ./run "$cfg" 2>&1)
  local iter; iter=$(grep -E '^  iter:' "$cfg" | awk '{print $2}')
  echo "$out" | awk -v s="$mode" -v v="$variant" -v b="$b" -v c="$c" -v it="$iter" \
    '/^Total: [0-9.]+$/ {printf "%s,%s,%s,%s,%.4f\n", s, v, b, c, $2/it/1e6}'
}

run_attn() {  # variant amortize batch shared
  local v=$1 am=$2 b=$3 S=$4 P=1024 O=4
  local cfg="$WORK/${model}_${mode}_${v}_b${b}_s${S}.yaml" tr="$WORK/${model}_${mode}_${v}_b${b}_s${S}.csv"
  rm -f "$tr"
  sed -E -e "s/max_batch_size: [0-9]+/max_batch_size: $b/" \
         -e "s/input_len: [0-9]+/input_len: $P/" -e "s/output_len: [0-9]+/output_len: $O/" \
         -e "s/context_window: [0-9]+/context_window: $((S + P + O))\n  cag_amortize_shared_compute: $am/" \
         -e "s|^log:|log:\n  mem_trace: on\n  mem_trace_path: $tr\n  mem_trace_steps: 1\n  mem_trace_device: 0|" \
         "$RTX_CFG" > "$cfg"
  (cd "$ROOT/build" && ./run "$cfg" > "$cfg.log" 2>&1)
  awk -F, -v s="$mode" -v v="$v" -v b="$b" -v S="$S" \
    'NR==1{for(i=1;i<=NF;i++) c[$i]=i; next}
     $c["layer"]==0 && $c["op"] ~ /^ATTENTION_GEN/ && !done {printf "%s,%s,%s,%s,%.2f\n", s, v, b, S, $c["op_ns"]/1e3; done=1}' "$tr"
}

if [ "$mode" = rtx_shared ]; then
  echo "sweep,variant,batch,shared,attn_us"
  for S in 4096 16384 32768; do for b in 1 4 16 64; do
    run_attn amortized true $b $S
    run_attn per_request false $b $S
  done; done
  exit 0
fi

echo "sweep,variant,batch,context,step_ms"
case "$mode" in
  rtx)
    base="$RTX_CFG"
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
  rtx_long)
    base="$RTX_CFG"
    for c in 8192 16384 32768; do for b in 1 4 16; do
      [ $(( b * (c + 65) )) -le 180000 ] || continue
      run_point "$base" peak_bw   $b $c -e 's/hbm_bandwidth_efficiency: [0-9.]+/hbm_bandwidth_efficiency: 1.0/'
      run_point "$base" eff_0.823 $b $c
    done; done ;;
  *) echo "unknown sweep: $mode" >&2; exit 2 ;;
esac
