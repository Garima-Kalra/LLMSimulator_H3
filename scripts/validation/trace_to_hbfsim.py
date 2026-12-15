#!/usr/bin/env python3
"""Replay one decoder layer of an LLMSimulator memory trace in HBFSim.

Each memory phase of the layer (in LLMSimulator's order) becomes one HBFSim
batch; the next batch starts when the previous one finishes. Within a phase,
the HBM and flash parts run concurrently in HBFSim. Attention is split into
its two phases (K, then V), as LLMSimulator times it. Compute and all-reduce
times are taken from the trace (HBFSim models memory only).

HBFSim hardware is matched to the LLMSimulator config by --planes-per-stack,
--stacks, --t-r-us, --hbf-stack-gbs and --hbm-tbs (see the printed table).

Usage:
  python3 -I trace_to_hbfsim.py TRACE.csv OUT_DIR [--layer 0] [--inflight N]
      [--layout striped|site] [--hbfsim ~/tools/HBFSim]
--inflight N: at most N flash reads in flight per phase (read i waits for
read i-N), the GPU-issued case; 0 = no limit (a prefetcher outside the cores).
"""
import argparse
import csv
import math
import sys
from collections import OrderedDict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("out", type=Path)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--inflight", type=int, default=0)
ap.add_argument("--layout", default="striped", choices=["striped", "site"])
ap.add_argument("--align", type=int, default=-1,
                help="start every flash tensor on a multiple of this many pages "
                     "(-1 = the plane count, i.e. stripe-aligned as LLMSimulator "
                     "assumes; 1 = packed back to back)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbfsim_match  # noqa: E402
hbfsim_match.add_hardware_args(ap)
a = ap.parse_args()
hbfsim, Transaction = hbfsim_match.import_hbfsim(a)

# ---- read the layer's records, grouped into memory phases ----
rows = [r for r in csv.DictReader(open(a.trace)) if int(r["layer"]) == a.layer
        and int(r["step"]) == 0]
ops = OrderedDict()                       # (op, start) -> list of rows
for r in rows:
    ops.setdefault((r["op"], r["start_ns"]), []).append(r)

phases = []   # dict(name, parts, llm_mem_ns, op_ns, compute_ns, kind)
for (op, _), parts in ops.items():
    kind = op.split(":")[0]
    short = op.split("::")[-2] if op.count("::") >= 2 else op
    if kind == "ALL_REDUCE":
        phases.append(dict(name=short, kind="comm", parts=[], llm_mem_ns=0.0,
                           op_ns=float(parts[0]["op_ns"]), compute_ns=0.0))
        continue
    if kind == "ATTENTION_GEN" and any(p["part"].startswith("kv_") for p in parts):
        groups = [("attn_K", [p for p in parts if p["part"].endswith("_k")]),
                  ("attn_V", [p for p in parts if p["part"].endswith("_v")])]
        op_ns = float(parts[0]["op_ns"])
        for gi, (gname, g) in enumerate(groups):
            # LLMSimulator adds the private (HBM) and shared (flash) times.
            llm = sum(float(p["part_ns"]) for p in g)
            phases.append(dict(name=gname, kind="mem", parts=g, llm_mem_ns=llm,
                               op_ns=op_ns if gi == 0 else 0.0,
                               compute_ns=float(parts[0]["compute_ns"]) / 2))
        continue
    phases.append(dict(name=short, kind="mem", parts=parts,
                       llm_mem_ns=float(parts[0]["memory_ns"]),
                       op_ns=float(parts[0]["op_ns"]),
                       compute_ns=float(parts[0]["compute_ns"])))

align = a.stacks * a.planes_per_stack if a.align < 0 else max(1, a.align)

# ---- matched HBFSim configuration (shared with real_trace_to_hbfsim.py) ----
options = hbfsim_match.matched_options(a)
total_pages = 0
for ph in phases:
    for p in ph["parts"]:
        if p["tier"] == "HBF":
            total_pages = -(-total_pages // align) * align + int(float(p["pages"]))

hbfsim_match.print_matched(a, options)
print(f"  reads in flight   {'no limit' if a.inflight == 0 else a.inflight}, layout {a.layout}, "
      f"tensor start aligned to {align} pages")
print(f"  layer {a.layer}: {len(phases)} phases, {total_pages} flash pages\n")

# ---- replay ----
results = []
next_page = 0
next_hbm = 0
with hbfsim.open_session(a.system, options=options, out_dir=a.out, overwrite=True,
                         initial_hbf_logical_pages=total_pages) as s:
    for i, ph in enumerate(phases):
        if ph["kind"] == "comm":
            results.append((ph, 0.0))
            continue
        tx = []
        flash_ids = []
        for p in ph["parts"]:
            nbytes = float(p["bytes"])
            if p["tier"] == "HBF":
                next_page = -(-next_page // align) * align
                for k in range(int(float(p["pages"]))):
                    tid = f"p{i}_{len(tx)}"
                    deps = ()
                    if a.inflight and len(flash_ids) >= a.inflight:
                        deps = (flash_ids[-a.inflight],)
                    tx.append(Transaction(id=tid, target="HBF_LOGICAL", op="R",
                                          addr=next_page * a.page, bytes=a.page,
                                          issue_ns=0.0, dependencies=deps,
                                          stack=0 if a.layout == "site" else None))
                    flash_ids.append(tid)
                    next_page += 1
            else:
                n = max(1, math.ceil(nbytes / a.hbm_chunk))
                for k in range(n):
                    b = int(min(a.hbm_chunk, nbytes - k * a.hbm_chunk)) or a.hbm_chunk
                    tx.append(Transaction(id=f"p{i}_{len(tx)}", target="HBM",
                                          op="R" if p["direction"] == "R" else "W",
                                          addr=next_hbm, bytes=b, issue_ns=0.0))
                    next_hbm += a.hbm_chunk
        elapsed = s.run(tx, completions=False).elapsed_ns if tx else 0.0
        results.append((ph, elapsed))
        print(f"  {ph['name']:22s} LLMSim {ph['llm_mem_ns']/1e3:10.2f} us   "
              f"HBFSim {elapsed/1e3:10.2f} us   ratio {elapsed/max(ph['llm_mem_ns'],1e-9):7.4f}",
              flush=True)

# ---- layer totals: op time = max(compute, memory); comm from the trace ----
llm_layer = sum(ph["op_ns"] for ph, _ in results)
replay = 0.0
for ph, mem in results:
    if ph["kind"] == "comm":
        replay += ph["op_ns"]
    else:
        replay += max(ph["compute_ns"], mem)
print(f"\nlayer {a.layer}: LLMSimulator {llm_layer/1e3:.1f} us, HBFSim replay {replay/1e3:.1f} us, "
      f"ratio {replay/llm_layer:.4f}")
with open(a.out / "phases.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["phase", "kind", "llm_mem_ns", "hbfsim_mem_ns", "compute_ns", "llm_op_ns"])
    for ph, mem in results:
        w.writerow([ph["name"], ph["kind"], ph["llm_mem_ns"], mem, ph["compute_ns"], ph["op_ns"]])
