"""Measure real decode step time with vLLM on the local GPU.

Step time = (T(1 + N new tokens) - T(1 new token)) / N, so prefill cancels.
Prompts are random token ids of exact length `ctx`; EOS is ignored so every
request generates exactly the requested tokens. Each point is repeated and
the median taken. Results are appended to a CSV as they are measured, so an
interrupted sweep keeps what it has.

Usage: python decode_sweep.py MODEL_DIR OUT_CSV [--eager] [--backend NAME] [--quick]
           [--batches 1,4,16] [--contexts 8192,16384] [--max-kv-tokens N]

--max-kv-tokens skips points whose batch x (context + new tokens) exceeds N,
so a long-context grid stays within the GPU's KV-cache capacity.

The default FlashAttention build ships PTX newer than this driver (CUDA 13.0)
accepts, so the backend is selectable (TRITON_ATTN works).
"""
import csv, os, statistics, sys, time

import numpy as np
from vllm import LLM, SamplingParams

model_dir, out_csv = sys.argv[1], sys.argv[2]
eager = "--eager" in sys.argv
backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else None
BATCHES = [1, 4, 16, 64]
CONTEXTS = [29, 1024, 4096]
if "--quick" in sys.argv:
    BATCHES, CONTEXTS = [1], [29]


def int_list(flag, default):
    if flag not in sys.argv:
        return default
    return [int(x) for x in sys.argv[sys.argv.index(flag) + 1].split(",")]


BATCHES = int_list("--batches", BATCHES)
CONTEXTS = int_list("--contexts", CONTEXTS)
MAX_KV_TOKENS = int_list("--max-kv-tokens", [0])[0]
N_NEW = 64
REPEATS = 3

llm = LLM(model=model_dir, dtype="bfloat16", enforce_eager=eager,
          gpu_memory_utilization=0.85, max_model_len=max(CONTEXTS) + N_NEW + 8,
          max_num_seqs=max(BATCHES), enable_prefix_caching=False, seed=0,
          attention_config={"backend": backend} if backend else None)
vocab = llm.get_tokenizer().vocab_size
rng = np.random.default_rng(0)


def timed(prompts, n):
    sp = SamplingParams(max_tokens=n, min_tokens=n, ignore_eos=True,
                        temperature=0.0)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    assert all(len(o.outputs[0].token_ids) == n for o in outs)
    return dt


new_file = not os.path.exists(out_csv)
with open(out_csv, "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["model", "backend", "eager", "batch", "context", "n_new",
                    "t1_s", "tN_s", "step_ms", "runs_step_ms"])
    for ctx in CONTEXTS:
        for b in BATCHES:
            if MAX_KV_TOKENS and b * (ctx + 1 + N_NEW) > MAX_KV_TOKENS:
                print(f"batch {b:3d} ctx {ctx:5d}: skipped (KV capacity)", flush=True)
                continue
            prompts = [{"prompt_token_ids":
                        rng.integers(100, vocab - 100, ctx).tolist()}
                       for _ in range(b)]
            timed(prompts, 2)  # warm-up (graphs, allocator)
            steps, t1s, tns = [], [], []
            for _ in range(REPEATS):
                t1 = timed(prompts, 1)
                tn = timed(prompts, 1 + N_NEW)
                t1s.append(t1); tns.append(tn)
                steps.append((tn - t1) / N_NEW * 1e3)
            med = statistics.median(steps)
            w.writerow([os.path.basename(model_dir.rstrip("/")), backend or "auto", eager, b, ctx,
                        N_NEW, f"{statistics.median(t1s):.6f}",
                        f"{statistics.median(tns):.6f}", f"{med:.4f}",
                        " ".join(f"{s:.4f}" for s in steps)])
            f.flush()
            print(f"batch {b:3d} ctx {ctx:5d}: {med:.3f} ms/step  {steps}",
                  flush=True)
