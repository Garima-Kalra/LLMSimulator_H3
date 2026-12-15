"""Time one layer of decode attention when B requests share an S-token prefix.

Checks LLMSimulator's shared-KV assumption (the shared context is read once
per batch, not once per request) on the local GPU with FlashInfer kernels:

  per_request : paged decode; every request's page table points at the same
                physical prefix pages (as vLLM prefix caching stores them),
                so each request reads the prefix itself.
  cascade     : two-level cascade attention; the prefix is attended once for
                all B queries, then each request's private part, then merged.
  unshared    : every request has its own copy of the prefix (no sharing).

L2 is flushed before every timed call, as consecutive layers read different
KV. Prints/appends: mode, batch, shared, private, median us, KV bytes the mode
must read at least once, and the implied bandwidth.

Usage: python shared_prefix_attention.py OUT_CSV [--batches 1,4,16,64]
           [--shared 4096,16384,32768] [--private 1024] [--heads 16]
           [--kv-heads 8] [--head-dim 128] [--page 16] [--iters 30]
Defaults are Qwen3-1.7B's attention shape (16 query heads, 8 KV heads, 128).
Needs CUDA_HOME pointing at a CUDA >= 12.8 toolkit for FlashInfer's JIT.
"""
import csv, os, statistics, sys

import torch
import flashinfer


def arg(flag, default):
    if flag not in sys.argv:
        return default
    v = sys.argv[sys.argv.index(flag) + 1]
    return [int(x) for x in v.split(",")] if isinstance(default, list) else int(v)


out_csv = sys.argv[1]
BATCHES = arg("--batches", [1, 4, 16, 64])
SHARED = arg("--shared", [4096, 16384, 32768])
PRIVATE = arg("--private", 1024)
HQ, HKV, D = arg("--heads", 16), arg("--kv-heads", 8), arg("--head-dim", 128)
PAGE = arg("--page", 16)
ITERS = arg("--iters", 30)
dev, dt = "cuda", torch.bfloat16
tok_bytes = 2 * HKV * D * 2                      # K + V, bf16, one layer

ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)  # > 64 MB L2


def time_us(fn):
    fn()
    ts = []
    for _ in range(ITERS):
        flush.zero_()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)


def ints(x):
    return torch.tensor(x, dtype=torch.int32, device=dev)


new = not os.path.exists(out_csv)
f = open(out_csv, "a", newline="")
w = csv.writer(f)
if new:
    w.writerow(["mode", "batch", "shared", "private", "us", "min_bytes",
                "gbs_at_min_bytes"])

for S in SHARED:
    for B in BATCHES:
        sp, pp = S // PAGE, PRIVATE // PAGE
        q = torch.randn(B, HQ, D, dtype=dt, device=dev)
        results = []

        # shared prefix pages [0, sp), private pages after them
        n_pages = sp + B * pp
        kv = torch.randn(n_pages, 2, PAGE, HKV, D, dtype=dt, device=dev)
        priv = lambda i: list(range(sp + i * pp, sp + (i + 1) * pp))

        dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
        idx = sum((list(range(sp)) + priv(i) for i in range(B)), [])
        dec.plan(ints([i * (sp + pp) for i in range(B + 1)]), ints(idx),
                 ints([PAGE] * B), HQ, HKV, D, PAGE,
                 q_data_type=dt, kv_data_type=dt)
        results.append(("per_request", time_us(lambda: dec.run(q, kv)),
                        (S + B * PRIVATE) * tok_bytes))

        cas = flashinfer.MultiLevelCascadeAttentionWrapper(2, ws, "NHD")
        cas.plan([ints([0, B]), ints(list(range(B + 1)))],
                 [ints([0, sp]), ints([i * pp for i in range(B + 1)])],
                 [ints(list(range(sp))), ints(sum((priv(i) for i in range(B)), []))],
                 [ints([PAGE]), ints([PAGE] * B)],
                 HQ, HKV, D, PAGE, q_data_type=dt, kv_data_type=dt)
        results.append(("cascade", time_us(lambda: cas.run(q, kv)),
                        (S + B * PRIVATE) * tok_bytes))
        del kv, dec, cas

        if B * (sp + pp) * PAGE * tok_bytes < 12e9:
            kv = torch.randn(B * (sp + pp), 2, PAGE, HKV, D, dtype=dt, device=dev)
            un = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
            un.plan(ints([i * (sp + pp) for i in range(B + 1)]),
                    ints(list(range(B * (sp + pp)))), ints([PAGE] * B),
                    HQ, HKV, D, PAGE, q_data_type=dt, kv_data_type=dt)
            results.append(("unshared", time_us(lambda: un.run(q, kv)),
                            B * (S + PRIVATE) * tok_bytes))
            del kv, un

        for mode, us, nbytes in results:
            gbs = nbytes / (us * 1e-6) / 1e9
            w.writerow([mode, B, S, PRIVATE, f"{us:.2f}", int(nbytes), f"{gbs:.1f}"])
            print(f"S {S:6d} B {B:3d} {mode:12s} {us:9.2f} us  "
                  f"min bytes {nbytes / 1e6:8.1f} MB  {gbs:7.1f} GB/s", flush=True)
        f.flush()
        torch.cuda.empty_cache()
