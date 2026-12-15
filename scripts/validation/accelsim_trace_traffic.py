#!/usr/bin/env python3
"""Global-memory traffic of a real GPU kernel trace (Accel-Sim / NVBit format).

Input: a directory with kernelslist.g, kernel-*.traceg[.xz] and manifest.json,
as bundled with accel-sim-hbf for Qwen3-1.7B (one BF16 decode forward pass,
batch 1, captured with NVBit). manifest.json lists every weight tensor with its
size and its address in the trace ("target"; weights are remapped to the HBF
range starting at 256 GiB).

For every kernel this counts the unique 32-byte sectors touched by global loads
and stores (the unit a GPU memory request is made of), split into weight
sectors (attributed to the named tensor) and other sectors (activations, KV
cache, indices). Unique sectors per kernel = the bytes the kernel must bring
from memory if nothing survives in cache between kernels, which holds for the
weights (each byte is read once per step).

Address decoding follows the NVBit tracer that wrote the files
(util/tracer_nvbit/tracer_tool/tracer_tool.cu): list (mode 0), base+stride
(mode 1, consecutive active lanes) and base+delta (mode 2, one delta per active
lane after the first).

Usage:
  python3 -I accelsim_trace_traffic.py TRACE_DIR OUT_PREFIX [--jobs 32]
Writes OUT_PREFIX_kernels.csv (one row per kernel) and OUT_PREFIX_tensors.csv
(bytes read per weight tensor, with the tensor size for comparison).
"""
import argparse
import bisect
import csv
import json
import lzma
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SECTOR = 32
MEM_OPS = re.compile(r"^(LDG|STG|ATOMG|RED|LDGSTS|LD|ST)(\.|$)")


def load_manifest(d):
    m = json.load(open(d / "manifest.json"))
    w = sorted(((t["target"], t["bytes"], t["name"]) for t in m["weights"]))
    return [x[0] for x in w], w


def decode(tokens, i, mask):
    """Return (addresses, next index). tokens[i] is the address mode."""
    mode = int(tokens[i]); i += 1
    lanes = [s for s in range(32) if mask >> s & 1]
    if not lanes:
        if mode == 0:
            return [], i
        return [], i + (2 if mode == 1 else 1)
    if mode == 0:
        addrs = [int(tokens[i + k], 16) for k in range(len(lanes))]
        return addrs, i + len(lanes)
    base = int(tokens[i], 16)
    if mode == 1:
        stride = int(tokens[i + 1])
        addrs = [base]
        for prev, s in zip(lanes, lanes[1:]):
            if s != prev + 1:
                break
            addrs.append(addrs[-1] + stride)
        return addrs, i + 2
    deltas = [int(tokens[i + 1 + k]) for k in range(len(lanes) - 1)]
    addrs = [base]
    for dlt in deltas:
        addrs.append(addrs[-1] + dlt)
    return addrs, i + 1 + len(deltas)


def iter_accesses(path):
    """Yield ("name", str), ("id", int) and ("mem", is_store, addr, width) in trace order."""
    opener = lzma.open if str(path).endswith(".xz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("-kernel name"):
                yield ("name", line.split("=", 1)[1].strip())
                continue
            if line.startswith("-kernel id"):
                yield ("id", int(line.split("=", 1)[1]))
                continue
            if not line or line[0] not in "0123456789abcdef":
                continue
            t = line.split()
            # [line_num] PC mask dest_num [dests] opcode src_num [srcs] mem_width [addr...]
            try:
                mask = int(t[1], 16)
                nd = int(t[2])
                op = t[3 + nd]
                ns = int(t[4 + nd])
                j = 5 + nd + ns
                width = int(t[j])
            except (ValueError, IndexError):
                continue
            if width == 0 or not MEM_OPS.match(op):
                continue
            addrs, _ = decode(t, j + 1, mask)
            is_store = op.startswith(("STG", "ST", "ATOMG", "RED"))
            for addr in addrs:
                if addr != 0:
                    yield ("mem", is_store, addr, width)
            yield ("inst", is_store)


def parse_kernel(args):
    path, starts, wlist = args
    name, kid = "", -1
    ld, st = set(), set()
    n_mem = 0
    for ev in iter_accesses(path):
        if ev[0] == "name":
            name = ev[1]
        elif ev[0] == "id":
            kid = ev[1]
        elif ev[0] == "inst":
            n_mem += 1
        else:
            _, is_store, addr, width = ev
            target = st if is_store else ld
            target.update(range(addr // SECTOR, (addr + width - 1) // SECTOR + 1))
    per_tensor = {}
    other_ld = 0
    for s in ld:
        a = s * SECTOR
        k = bisect.bisect_right(starts, a) - 1
        if k >= 0 and a < wlist[k][0] + wlist[k][1]:
            per_tensor[wlist[k][2]] = per_tensor.get(wlist[k][2], 0) + SECTOR
        else:
            other_ld += SECTOR
    return dict(kernel_id=kid, name=name, mem_insts=n_mem,
                weight_ld_bytes=sum(per_tensor.values()), other_ld_bytes=other_ld,
                st_bytes=len(st) * SECTOR, tensors=per_tensor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("out_prefix")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    starts, wlist = load_manifest(a.trace_dir)
    files = [a.trace_dir / l.strip() for l in open(a.trace_dir / "kernelslist.g")
             if l.strip().startswith("kernel-")]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(parse_kernel, [(f, starts, wlist) for f in files], chunksize=4))
    rows.sort(key=lambda r: r["kernel_id"])
    with open(f"{a.out_prefix}_kernels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel_id", "name", "mem_insts", "weight_ld_bytes", "other_ld_bytes",
                    "st_bytes", "tensors"])
        for r in rows:
            w.writerow([r["kernel_id"], r["name"], r["mem_insts"], r["weight_ld_bytes"],
                        r["other_ld_bytes"], r["st_bytes"],
                        ";".join(sorted(r["tensors"]))])
    read = {}
    for r in rows:
        for n, b in r["tensors"].items():
            read[n] = read.get(n, 0) + b
    with open(f"{a.out_prefix}_tensors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tensor", "size_bytes", "read_bytes"])
        for _, size, n in wlist:
            w.writerow([n, size, read.get(n, 0)])
    tw = sum(r["weight_ld_bytes"] for r in rows)
    to = sum(r["other_ld_bytes"] for r in rows)
    ts = sum(r["st_bytes"] for r in rows)
    print(f"kernels {len(rows)}; weight tensors {len(wlist)} "
          f"({sum(x[1] for x in wlist) / 1e9:.4f} GB stored)")
    print(f"weight loads {tw / 1e9:.4f} GB, other loads {to / 1e9:.4f} GB, stores {ts / 1e9:.4f} GB")


if __name__ == "__main__":
    main()
