#!/usr/bin/env python3
"""Bytes per LLMSimulator operation from a real GPU kernel trace.

Input: the per-kernel CSV written by accelsim_trace_traffic.py for a dense
decoder model (Qwen3 / Llama layout: q/k/v, o, gate/up/down projections, an
LM head that may share the embedding table). Output: the op-bytes table read
by LLMSimulator's `simulation: op_bytes_file` option, one row per operation
keyed by LLMSimulator's module name:

  module, weight_bytes, other_bytes, kernels

weight_bytes: unique sectors read from the large weight tensors (projections,
embedding / LM-head table); other_bytes: unique non-weight sectors loaded
plus stored (activations, KV cache, intermediate results) plus the small
norm weights. Placement rule (A-S10b): tensors under SMALL_TENSOR_BYTES (the
RMSNorm weights, a few KiB) stay in HBM; a separate flash read of a few KiB
would cost a full read latency, and LLMSimulator does not model norms.

Each real kernel is assigned to one operation by its position in the kernel
sequence. A projection GEMV belongs to its own operation (from the weight
tensor it reads). Kernels between v_proj and o_proj (RoPE, KV-cache append,
QK^T, softmax, PV) belong to the attention operation; kernels between
gate_proj and down_proj other than up_proj (SiLU, multiply) belong to the
activation operation. Every other kernel (norms, residual adds, casts,
embedding lookup) belongs to the next projection; kernels after the LM head
(sampling) belong to the LM head.

Usage:
  python3 -I real_trace_to_op_bytes.py KERNELS.csv TENSORS.csv OUT.csv
(KERNELS.csv and TENSORS.csv as written by accelsim_trace_traffic.py)
"""
import csv
import re
import sys

ANCHORS = [("q_proj", "attn_qkv_proj"), ("k_proj", "attn_qkv_proj"),
           ("v_proj", "attn_qkv_proj"), ("o_proj", "attn_o_proj"),
           ("gate_proj", "gate_proj"), ("up_proj", "up_proj"),
           ("down_proj", "down_proj")]
MODULE = {
    "attn_qkv_proj": "::LLM::decoder_{L}::attention::attn_qkv_proj::Linear",
    "self_attention": "::LLM::decoder_{L}::attention::self_attention::AttentionGen",
    "attn_o_proj": "::LLM::decoder_{L}::attention::attn_o_proj::Linear",
    "gate_proj": "::LLM::decoder_{L}::feedforward::gate_proj::Linear",
    "activation": "::LLM::decoder_{L}::feedforward::activation",
    "up_proj": "::LLM::decoder_{L}::feedforward::up_proj::Linear",
    "down_proj": "::LLM::decoder_{L}::feedforward::down_proj::Linear",
    "lm_head": "::LLM::lm_head",
}
LM_HEAD_MIN_BYTES = 1 << 20   # embedding-table reads above this are the LM head
SMALL_TENSOR_BYTES = 1 << 20  # weight tensors below this size stay in HBM


def anchor_of(row):
    """(layer, op) if the kernel is a projection or the LM head, else None."""
    w = int(row["weight_ld_bytes"])
    for t in row["tensors"].split(";") if row["tensors"] else []:
        m = re.match(r"model\.layers\.(\d+)\.\w+\.(\w+)\.weight$", t)
        if m:
            for key, op in ANCHORS:
                if m.group(2) == key:
                    return int(m.group(1)), op
        if ("embed_tokens" in t or "lm_head" in t) and w >= LM_HEAD_MIN_BYTES:
            return -1, "lm_head"
    return None


def assign_modules(rows):
    """LLMSimulator module name for every kernel row, in order (rule above)."""
    modules = [None] * len(rows)
    pending, region = [], None   # region: the module that owns in-between kernels
    for i, r in enumerate(rows):
        a = anchor_of(r)
        if a is None:
            if region is not None:
                modules[i] = region
            else:
                pending.append(i)
            continue
        layer, op = a
        mod = MODULE[op].format(L=layer)
        for p in pending:
            modules[p] = mod
        pending = []
        modules[i] = mod
        if op == "attn_qkv_proj" and "v_proj" in r["tensors"]:
            region = MODULE["self_attention"].format(L=layer)
        elif op in ("gate_proj", "up_proj"):
            region = MODULE["activation"].format(L=layer)
        elif op == "lm_head":
            region = mod
        else:
            region = None
    assert not pending, f"{len(pending)} kernels after the last operation"
    return modules


def is_small(row, sizes):
    """True if every weight tensor the kernel reads stays in HBM (A-S10b)."""
    return bool(row["tensors"]) and all(sizes.get(t, 0) < SMALL_TENSOR_BYTES
                                        for t in row["tensors"].split(";"))


def main():
    kernels_csv, tensors_csv, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = list(csv.DictReader(open(kernels_csv)))
    sizes = {t["tensor"]: int(t["size_bytes"]) for t in csv.DictReader(open(tensors_csv))}
    table = {}   # module -> [weight, other, kernels]
    order = []
    for r, module in zip(rows, assign_modules(rows)):
        if module not in table:
            table[module] = [0, 0, 0]
            order.append(module)
        e = table[module]
        w = int(r["weight_ld_bytes"])
        small = is_small(r, sizes)
        e[0] += 0 if small else w
        e[1] += int(r["other_ld_bytes"]) + int(r["st_bytes"]) + (w if small else 0)
        e[2] += 1

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module", "weight_bytes", "other_bytes", "kernels"])
        for m in order:
            w.writerow([m, *table[m]])
    tw = sum(e[0] for e in table.values())
    to = sum(e[1] for e in table.values())
    tk = sum(e[2] for e in table.values())
    print(f"{len(order)} operations from {tk} of {len(rows)} kernels: "
          f"weights {tw / 1e6:.3f} MB, other {to / 1e6:.3f} MB")


if __name__ == "__main__":
    main()
