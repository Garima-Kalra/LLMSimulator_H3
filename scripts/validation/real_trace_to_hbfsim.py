#!/usr/bin/env python3
"""Replay a real GPU kernel trace in HBFSim and compare with LLMSimulator.

The real trace (Accel-Sim / NVBit format with manifest.json, e.g. the
Qwen3-1.7B decode trace bundled with accel-sim-hbf) is replayed kernel by
kernel: every kernel becomes one HBFSim batch, the next starts when it
finishes (one CUDA stream). Within a kernel:
  - weight sectors of the large tensors become 4 KiB flash page reads at their
    real addresses (offset from the HBF base of the manifest), in the order the
    trace first touches them;
  - all other sectors (activations, KV cache, intermediates, and the small norm
    weights, A-S10b) become HBM reads and writes of the same bytes.
Kernels are grouped into LLMSimulator operations with the rule of
real_trace_to_op_bytes.py, and each operation's HBFSim time (sum of its
kernels) is compared with the memory time in an LLMSimulator memory trace,
normally the run with simulation: op_bytes_file from the same real trace.
The hardware is matched exactly as in trace_to_hbfsim.py (hbfsim_match.py).

Usage:
  python3 -I real_trace_to_hbfsim.py TRACE_DIR KERNELS.csv TENSORS.csv \\
      LLMSIM_TRACE.csv OUT_DIR --layer 1 [hardware options]
--layer L: decoder layer L; -1 = the LM head. KERNELS.csv and TENSORS.csv as
written by accelsim_trace_traffic.py. --placement aligned moves each large
tensor to a stripe-aligned start (A-S4a) and keeps everything else real.
"""
import argparse
import bisect
import csv
import json
import math
import re
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbfsim_match  # noqa: E402
from accelsim_trace_traffic import SECTOR, iter_accesses  # noqa: E402
from real_trace_to_op_bytes import SMALL_TENSOR_BYTES, assign_modules  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("trace_dir", type=Path)
ap.add_argument("kernels_csv")
ap.add_argument("tensors_csv")
ap.add_argument("llmsim_trace")
ap.add_argument("out", type=Path)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--placement", default="real", choices=["real", "aligned"],
                help="real: weight pages at their real addresses; aligned: each large "
                     "tensor moved to start on a stripe boundary (a multiple of the "
                     "plane count, as LLMSimulator assumes), offsets within it kept")
hbfsim_match.add_hardware_args(ap)
a = ap.parse_args()
hbfsim, Transaction = hbfsim_match.import_hbfsim(a)

# ---- kernels of the chosen layer, with their LLMSimulator operation ----
rows = list(csv.DictReader(open(a.kernels_csv)))
modules = assign_modules(rows)
tag = "::LLM::lm_head" if a.layer < 0 else f"::LLM::decoder_{a.layer}::"
selected = [(r, m) for r, m in zip(rows, modules)
            if (m == tag if a.layer < 0 else m.startswith(tag))]
files = {int(re.match(r"kernel-(\d+)-", p.name).group(1)): p
         for p in a.trace_dir.glob("kernel-*.traceg*")}

# ---- weight address ranges: large tensors are in HBF, small ones in HBM ----
manifest = json.load(open(a.trace_dir / "manifest.json"))["weights"]
hbf_base = min(t["target"] for t in manifest)
large = sorted((t["target"], t["target"] + t["bytes"]) for t in manifest
               if t["bytes"] >= SMALL_TENSOR_BYTES)
starts = [lo for lo, _ in large]
stripe = a.stacks * a.planes_per_stack
aligned_base, nxt = [], 0          # page where each large tensor starts if aligned
for lo, hi in large:
    nxt = -(-nxt // stripe) * stripe
    aligned_base.append(nxt)
    nxt += -(-(hi - lo) // a.page)


def flash_page(addr):
    """Flash page of a weight address, or None if it is not in a large tensor."""
    k = bisect.bisect_right(starts, addr) - 1
    if k < 0 or addr >= large[k][1]:
        return None
    if a.placement == "aligned":
        return aligned_base[k] + (addr - large[k][0]) // a.page
    return (addr - hbf_base) // a.page


# ---- per kernel: flash pages in first-touch order, HBM bytes read / written ----
kernels = []
for r, m in selected:
    pages, seen = [], set()
    hbm_rd, hbm_wr = set(), set()
    for ev in iter_accesses(files[int(r["kernel_id"])]):
        if ev[0] != "mem":
            continue
        _, is_store, addr, width = ev
        for s in range(addr // SECTOR, (addr + width - 1) // SECTOR + 1):
            pg = None if is_store else flash_page(s * SECTOR)
            if pg is not None:
                if pg not in seen:
                    seen.add(pg)
                    pages.append(pg)
            else:
                (hbm_wr if is_store else hbm_rd).add(s)
    kernels.append(dict(id=int(r["kernel_id"]), module=m, pages=pages,
                        hbm_rd=len(hbm_rd) * SECTOR, hbm_wr=len(hbm_wr) * SECTOR))

# ---- LLMSimulator memory and op time per operation (its memory trace) ----
llm = OrderedDict()
for t in csv.DictReader(open(a.llmsim_trace)):
    if int(t["step"]) != 0:
        continue
    mod = t["op"].split(":", 1)[1]
    if mod in {k["module"] for k in kernels} and mod not in llm:
        llm[mod] = (float(t["memory_ns"]), float(t["op_ns"]), float(t["compute_ns"]))

# ---- replay ----
options = hbfsim_match.matched_options(a)
hbfsim_match.print_matched(a, options)
max_page = max((max(k["pages"]) for k in kernels if k["pages"]), default=0)
n_pages = sum(len(k["pages"]) for k in kernels)
print(f"  weight placement {a.placement} (HBF base {hbf_base:#x}), reads in flight no limit")
print(f"  {'LM head' if a.layer < 0 else f'layer {a.layer}'}: {len(kernels)} kernels, "
      f"{n_pages} flash pages\n")
per_module = OrderedDict()
next_hbm = 0
with hbfsim.open_session(a.system, options=options, out_dir=a.out, overwrite=True,
                         initial_hbf_logical_pages=max_page + 1) as s:
    for i, k in enumerate(kernels):
        tx = [Transaction(id=f"k{i}_{j}", target="HBF_LOGICAL", op="R", addr=pg * a.page,
                          bytes=a.page, issue_ns=0.0) for j, pg in enumerate(k["pages"])]
        for nbytes, op in ((k["hbm_rd"], "R"), (k["hbm_wr"], "W")):
            for c in range(math.ceil(nbytes / a.hbm_chunk)):
                b = int(min(a.hbm_chunk, nbytes - c * a.hbm_chunk))
                tx.append(Transaction(id=f"k{i}_{len(tx)}", target="HBM", op=op,
                                      addr=next_hbm, bytes=b, issue_ns=0.0))
                next_hbm += a.hbm_chunk
        elapsed = s.run(tx, completions=False).elapsed_ns if tx else 0.0
        k["hbfsim_ns"] = elapsed
        e = per_module.setdefault(k["module"], [0.0, 0, 0])
        e[0] += elapsed
        e[1] += len(k["pages"])
        e[2] += 1

# ---- compare per operation: memory, and op time = max(compute, memory) ----
print(f"{'operation':16s} {'kernels':>7s} {'pages':>7s} {'LLMSim mem us':>14s} "
      f"{'HBFSim us':>10s} {'ratio':>7s}")
llm_total = sim_total = 0.0
for mod, (ns, pages, nk) in per_module.items():
    mem, op_ns, comp = llm.get(mod, (0.0, 0.0, 0.0))
    short = mod.split("::")[-2] if mod.count("::") > 2 else mod.split("::")[-1]
    print(f"{short:16s} {nk:7d} {pages:7d} {mem/1e3:14.2f} {ns/1e3:10.2f} "
          f"{ns/mem if mem else float('nan'):7.4f}")
    llm_total += op_ns
    sim_total += max(comp, ns)
print(f"\n{'LM head' if a.layer < 0 else f'layer {a.layer}'}: LLMSimulator {llm_total/1e3:.1f} us, "
      f"HBFSim real-trace replay {sim_total/1e3:.1f} us, ratio {sim_total/llm_total:.4f}")
with open(a.out / "kernels.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kernel_id", "module", "flash_pages", "hbm_read_bytes", "hbm_write_bytes",
                "hbfsim_ns"])
    for k in kernels:
        w.writerow([k["id"], k["module"], len(k["pages"]), k["hbm_rd"], k["hbm_wr"],
                    k["hbfsim_ns"]])
