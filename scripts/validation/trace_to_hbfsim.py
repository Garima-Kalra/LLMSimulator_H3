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
ap.add_argument("--hbfsim", type=Path, default=Path.home() / "tools/HBFSim")
ap.add_argument("--system", default="eight-stack-baseline")
ap.add_argument("--stacks", type=int, default=8)
ap.add_argument("--planes-per-stack", type=int, default=256)
ap.add_argument("--t-r-us", type=float, default=20.0)
ap.add_argument("--hbf-stack-gbs", type=float, default=500.0)
ap.add_argument("--hbm-tbs", type=float, default=8.0)
ap.add_argument("--page", type=int, default=4096)
ap.add_argument("--hbm-chunk", type=int, default=4096)
ap.add_argument("--align", type=int, default=-1,
                help="start every flash tensor on a multiple of this many pages "
                     "(-1 = the plane count, i.e. stripe-aligned as LLMSimulator "
                     "assumes; 1 = packed back to back)")
a = ap.parse_args()

sys.path.insert(0, str(a.hbfsim))
import hbfsim  # noqa: E402
from hbfsim_client import Transaction  # noqa: E402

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
    if kind == "ATTENTION_GEN":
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

# ---- matched HBFSim configuration ----
# HBFSim flash geometry: 16 channels x dies-per-channel x 16 planes per die
# (16 = OCP HBF v0.7 maximum). The plane count per stack is matched through
# the dies per channel; with the default 256 planes this is the baseline (1).
channels = 16
planes_per_hbfsim_die = 16
dies_per_channel, rem = divmod(a.planes_per_stack, channels * planes_per_hbfsim_die)
assert rem == 0 and dies_per_channel >= 1, \
    f"--planes-per-stack must be a multiple of {channels * planes_per_hbfsim_die}"
# OCP HBF v0.7 (speed grade 2): at most 16 dies per stack, so at most
# 16 x 16 = 256 planes (banks) per stack. Larger stacks cannot be replayed.
assert dies_per_channel * channels <= 16, \
    f"{a.planes_per_stack} planes per stack exceeds the OCP HBF v0.7 maximum of 256"
options = {
    "hbf-dies-per-channel": dies_per_channel,
    "hbf-read-ns": int(round(a.t_r_us * 1000)),
    "hbf-channel-bw": a.hbf_stack_gbs / channels,          # GB/s per channel
    "hbm-pin-rate-gbps": a.hbm_tbs * 1e12 / a.stacks / 2048 * 8 / 1e9,
    "hbm-bandwidth-efficiency": 1.0,
    "hbf-thermal-enable": "false",
    "hbm-thermal-enable": "false",
}
total_pages = 0
for ph in phases:
    for p in ph["parts"]:
        if p["tier"] == "HBF":
            total_pages = -(-total_pages // align) * align + int(float(p["pages"]))

print("Matched hardware (LLMSimulator -> HBFSim):")
print(f"  flash planes      {a.stacks * a.planes_per_stack} ({a.stacks} stacks x {channels} channels x "
      f"{dies_per_channel} dies x {planes_per_hbfsim_die} planes)")
print(f"  t_R               {a.t_r_us} us")
print(f"  flash link/stack  {a.hbf_stack_gbs} GB/s  (hbf-channel-bw {options['hbf-channel-bw']} x {channels})")
print(f"  HBM               {a.hbm_tbs} TB/s (pin rate {options['hbm-pin-rate-gbps']:.5f} Gb/s, efficiency 1.0)")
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
        res = s.run(tx, completions=False)
        results.append((ph, res.elapsed_ns))
        print(f"  {ph['name']:22s} LLMSim {ph['llm_mem_ns']/1e3:10.2f} us   "
              f"HBFSim {res.elapsed_ns/1e3:10.2f} us   ratio {res.elapsed_ns/max(ph['llm_mem_ns'],1e-9):7.4f}",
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
