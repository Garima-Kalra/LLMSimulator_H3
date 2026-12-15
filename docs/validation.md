# Validation of LLMSimulator

LLMSimulator, as used here, is an **analytical** model: each operation takes
max(compute time, memory time), with compute = FLOPs / peak and memory =
bytes / bandwidth (or the flash plane model for HBF). It is not
cycle-accurate. This page compares it with a real GPU and with two
cycle-level simulators, one memory tier at a time, and records every
difference, its cause, and what was changed.

All comparisons use **Qwen3-1.7B** (BF16, Hugging Face revision `70d244c`),
the model HBF-Sim traced, so that one model serves all three references.

| Reference | What it checks | Result |
|---|---|---|
| Real GPU: vLLM on an RTX PRO 4500 (GDDR7) | GPU compute + GPU memory, measured | −3% to +13% after a measured memory efficiency |
| Ramulator2 (cycle-level DRAM) | HBM timing | Analytical model 20–24% faster; cause: refresh, row and bank timing |
| HBF-Sim (cycle-level GPU + HBF) | Flash timing for weights | Analytical flash rate is an upper bound; 10× faster than HBF-Sim at batch 1; cause identified, model change pending |

## 1. Real GPU (vLLM, RTX PRO 4500)

Decode step time = (T(1 + 64 tokens) − T(1 token)) / 64, median of 3 runs,
CUDA graphs on, Triton attention (the default FlashAttention build ships PTX
newer than the installed driver accepts). Measured data:
`results/validation/qwen3_rtx_pro_4500_vllm.csv`.

Without CUDA graphs (eager mode) each step pays 5–9 ms of CPU launch
overhead, which LLMSimulator does not model; graph runs are therefore the
comparison target.

| Batch | Context | Measured (ms) | Simulated, peak bandwidth | Measured / sim | Simulated, efficiency 0.823 | Measured / sim |
|---|---|---|---|---|---|---|
| 1 | 29 | 4.901 | 3.850 | 1.273 | 4.678 | 1.048 |
| 4 | 29 | 5.192 | 3.878 | 1.339 | 4.711 | 1.102 |
| 16 | 29 | 5.456 | 3.988 | 1.368 | 4.846 | 1.126 |
| 64 | 29 | 5.985 | 4.432 | 1.351 | 5.385 | 1.111 |
| 1 | 1024 | 5.149 | 3.977 | 1.295 | 4.833 | 1.065 |
| 4 | 1024 | 5.965 | 4.387 | 1.360 | 5.330 | 1.119 |
| 16 | 1024 | 7.845 | 6.026 | 1.302 | 7.322 | 1.071 |
| 64 | 1024 | 14.805 | 12.584 | 1.176 | 15.290 | 0.968 |
| 1 | 4096 | 5.585 | 4.370 | 1.278 | 5.310 | 1.052 |
| 4 | 4096 | 7.662 | 5.960 | 1.286 | 7.242 | 1.058 |
| 16 | 4096 | 14.591 | 12.319 | 1.184 | 14.968 | 0.975 |
| 64 | 4096 | 42.734 | 33.514 | 1.275 | 40.721 | 1.049 |

- At peak bandwidth (896 GB/s) the simulator is 18–37% fast: weights stream
  at about 78% of peak on the real GPU.
- `hbm_bandwidth_efficiency: 0.823` comes from a separate measurement (a
  1 GiB device copy reaches 737 of 896 GB/s), not from fitting these step times.
- Remaining gap: +10–13% at short context with batch > 1 (likely per-step
  sampling and scheduling work, not modelled); −3% at long context (KV
  streams at about 91%, better than the copy).
- Batch 64 at context 4096 does not fit in memory; vLLM and LLMSimulator cap
  the batch differently, so that point is not a clean comparison.

## 2. HBM: analytical model vs Ramulator2

One H100, HBM only; the same config with `use_ramulator` off and on.

| Batch | Context | Analytical (ms) | Ramulator2 (ms) | Ratio |
|---|---|---|---|---|
| 1 | 29 | 1.029 | 1.307 | 1.271 |
| 1 | 1024 | 1.063 | 1.392 | 1.310 |
| 16 | 1024 | 1.611 | 2.099 | 1.303 |
| 64 | 4096 | 10.091 | 12.655 | 1.254 |
| 128 | 2048 | 10.186 | 12.785 | 1.255 |

- Ramulator's scaled peak (5 stacks × 32 pseudo-channels × 32 bit × 5.2 Gb/s
  = 3.328 TB/s) is within 0.7% of the analytical 3.352 TB/s, so the gap is
  not a configuration mismatch.
- With refresh disabled the ratio falls to 1.10–1.12: refresh accounts for
  about 15 points (each of the two ranks' all-bank refreshes blocks the whole
  pseudo-channel), row and bank-group timing for the rest.
- Ramulator achieves 77–80% of peak, consistent with the real GPU (78% for
  weights).

## 3. Flash: analytical plane model vs HBF-Sim

HBF-Sim ([jager197/accel-sim-hbf](https://github.com/jager197/accel-sim-hbf))
replays a captured Qwen3-1.7B decode step (1,819 kernels, batch 1, 29-token
context) on an A100-class GPU model with the weights in one HBF stack. Our
replay reproduces its published result exactly: **352,434,530 cycles
(249.95 ms)**.

LLMSimulator at the same flash settings (`configs/validation/hbfsim_qwen3_1p7b.yaml`:
512 planes, 4 KiB pages, t_R 15 µs) gives **24.62 ms**: it reads
512 × 4 KiB per t_R = 139.8 GB/s, and 3.44 GB / 139.8 GB/s = 24.6 ms.

Cause of the 10× gap, from HBF-Sim's per-request log
(`scripts/validation/hbfsim_flash_stats.py`):

| | HBF-Sim as published (8 SMs) | Same trace, 108 SMs |
|---|---|---|
| Senses per distinct page | 1.00 | 2.30 (first large GEMV) |
| Busy subarrays (mean) | about 48 of 512 | about 219 |
| Limit | 32-B requests in flight capped at 2,048 (8 SMs × 64 warps × one 128-B load) | 2-entry page buffers evicted before pages are fully read |

HBF-Sim's Qwen3 configuration uses 8 SMs, so the GPU keeps too few requests
in flight to use the flash planes; with 108 SMs, requests from many SMs
interleave and the page buffers thrash. LLMSimulator assumes every sensed
page is fully used and all planes stay busy, so **its flash rate is an upper
bound**. A model term for requests in flight and page use is pending.

## Validation environment

Third-party tools are not part of this repository; the repository holds the
patches, pinned versions and setup scripts that rebuild them.

| Tool | Version used | Set up with |
|---|---|---|
| GPU, driver | RTX PRO 4500 Blackwell (sm_120), driver 580.178.04 (CUDA 13.0) | — |
| CUDA toolkit | 12.8 (`/usr/local/cuda-12.8`; sm_120 needs ≥ 12.8) | — |
| vLLM | 0.35.0 with PyTorch 2.14 (CUDA 13.0 build), Python 3.12 | `pip install -r scripts/validation/requirements.txt` (exact: `requirements-lock.txt`) |
| HBF-Sim | [jager197/accel-sim-hbf](https://github.com/jager197/accel-sim-hbf) commit `14753a5` + `patch/hbfsim_sm120.patch` | `scripts/validation/setup_hbfsim.sh` |
| NVBit + Accel-Sim tracer (only to capture new traces) | NVBit 1.8.2, tracer built for sm_120 | `scripts/validation/setup_nvbit_tracer.sh` |
| Ramulator2 | submodule `b526286` + `patch/ramulator2_pim.patch` | built with LLMSimulator |
| Model | Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `hf download Qwen/Qwen3-1.7B --revision <rev>` (not gated) |

Notes:

- vLLM's default FlashAttention kernels ship PTX newer than driver 580
  accepts (`cudaErrorUnsupportedPtxVersion`); the sweep uses
  `--backend TRITON_ATTN`. Set `CUDA_HOME` to CUDA 12.8 so vLLM's JIT
  kernels find a Blackwell-capable `nvcc`.
- `patch/hbfsim_sm120.patch` (5 lines) makes HBF-Sim accept traces captured
  on sm_120 GPUs, using its Ampere opcode table plus the two opcodes it
  lacks (LDCU → ULDC, VIMNMX → IMNMX). It is not needed for the bundled
  Qwen3 trace (captured on sm_86), and HBF-Sim's published Qwen3 result is
  reproduced exactly with it applied.

## Reproducing

```bash
# Tools (once)
bash scripts/validation/setup_hbfsim.sh ~/tools/accel-sim-hbf
python3 -m venv ~/venvs/vllm && ~/venvs/vllm/bin/pip install -r scripts/validation/requirements.txt

# LLMSimulator side (from the repo root, after building)
bash scripts/validation/run_llmsim_sweeps.sh rtx   # real-GPU comparison grid
bash scripts/validation/run_llmsim_sweeps.sh hbm   # analytical vs Ramulator2
(cd build && ./run ../configs/validation/hbfsim_qwen3_1p7b.yaml)

# Real GPU (needs vLLM and the model at revision 70d244c)
python scripts/validation/vllm_decode_sweep.py <model_dir> out.csv --backend TRITON_ATTN

# HBF-Sim (needs a built accel-sim-hbf with `make prepare-qwen` done)
HBFSIM_ROOT=<accel-sim-hbf> bash scripts/validation/hbfsim_replay.sh 8 out_sm8
HBFSIM_ROOT=<accel-sim-hbf> bash scripts/validation/hbfsim_replay.sh 108 out_sm108 141
python3 scripts/validation/hbfsim_flash_stats.py out_sm8/run/hbf.csv
```

`patch/hbfsim_sm120.patch` lets HBF-Sim replay traces captured on Blackwell
(sm_120) GPUs; it is not needed for the bundled Qwen3 trace.
