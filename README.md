# LLMSimulator with High-Bandwidth Flash (HBF)

A fork of [LLMSimulator](https://github.com/scale-snu/LLMSimulator) (SNU, MIT
licence) that adds **High-Bandwidth Flash** — stacked NAND flash placed next
to the GPU like HBM — as a second memory tier, to study long-context LLM
inference (e.g. Llama-3.1-405B with a 10M-token shared context) on fewer GPUs.
The starting point is the HBM + HBF hybrid of H3 (IEEE CAL 2026): weights and
the shared KV cache in HBF, private KV cache and activations in HBM.

**What kind of simulator this is.** Each operation's time is
max(compute, memory), with compute = FLOPs ÷ peak and memory = bytes ÷
bandwidth or, for flash, the plane model below. It is an **analytical** model,
not cycle-accurate. Its accuracy is checked against a real GPU and two
cycle-level simulators in [`docs/validation.md`](docs/validation.md).

## What this fork adds

| Feature | Where | Config keys (`system:` unless noted) |
|---|---|---|
| HBF tier: weights and shared KV in flash, private KV and activations in HBM | `src/module/tensor.cpp` | `use_hbf`, `hbf_bandwidth_scale` |
| HBM/HBF arrangements (cascaded, shared base die, side by side, HBF only) and die splits | `eval/test.cpp` | `architecture`, `hbm_sites`, `hbf_sites`, `hbm_dies_per_site`, `hbf_dies_per_site`, `dies_per_stack`, `shoreline_slots`, `link_topology` |
| Flash read latency and plane-level parallelism: rounds = ceil(pages ÷ planes), time = t_R + max(transfer, (rounds − 1)·t_R) | `src/hardware/layer_impl.cpp` (`hbfReadNs`) | `hbf_read_latency_us`, `hbf_parallel_model` (`ideal`\|`plane`), `hbf_planes_per_die`, `hbf_page_kb`, `hbf_multiplane`, `hbf_inflight_per_die_kb` |
| Latency hiding buffer (LHB) on the HBM base die, including undersized buffers and an idle-aware variant | `src/hardware/layer_impl.cpp` (`hbfReadNsDevice`) | `use_lhb`, `lhb_capacity_mb` (MiB), `lhb_idle_aware` |
| Data placement over sites and dies | `src/hardware/layer_impl.cpp` | `weight_layout`, `shared_kv_layout` (`striped`\|`site`\|`die`) |
| Shared (cache-augmented) context | `eval/test.cpp` | `simulation: context_window`, `cag_amortize_shared_compute` |
| HBF on any GPU, with the flash tier given explicitly | `eval/test.cpp` | `hbf_bandwidth_gbs`, `hbf_capacity_gib`, `hbf_stacks` |
| LM head charged its compute and weight read (vocab split over tensor-parallel GPUs) | `src/module/lm_head.cpp` | `simulation: lm_head_compute` |
| Measured fraction of peak memory bandwidth | `eval/test.cpp` | `hbm_bandwidth_efficiency` |
| Models: Qwen3-1.7B; GPU: RTX PRO 4500 | `src/model/model_config.h`, `src/hardware/hardware_config.h` | `model_name: qwen3_1p7B`, `gpu_gen: RTXPRO4500` |
| Config checking: unknown keys are errors, silent defaults are listed | `eval/validate_config.h` | — |

Every assumption the model relies on, and where its numbers come from, is
listed in [`ASSUMPTIONS.md`](ASSUMPTIONS.md).

## Build

Tested with g++ 13.3 and CMake 3.28 on Ubuntu 24.04.

```bash
git clone <this repository> && cd LLMSimulator_H3
git submodule update --init --recursive
cd src/dram/ramulator2 && git apply ../../../patch/ramulator2_pim.patch && cd ../../..
mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j
```

The patch adds the PIM memory-controller model to Ramulator2 (pinned at
commit `b526286`). CMake downloads yaml-cpp, spdlog and argparse.

## Run

```bash
cd build
./run ../configs/validation/hbfsim_qwen3_1p7b.yaml
```

`Total:` is the simulated time in ns for `iter` decode steps; a per-step CSV
is written to the config's `output_directory` (`data/` by default).

## Check

```bash
bash eval/check_configs/run_checks.sh     # expect: 20 passed, 0 failed
```

The 20 check configs (Llama-3.1-405B on 32 × B200, HBM/HBF splits 8H8F and
12H4F) pin the HBF model's results to the last digit; every change must keep
them passing. Expected values and what each config exercises are in
[`eval/check_configs/README.md`](eval/check_configs/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Simulator (upstream LLMSimulator + the HBF tier) |
| `eval/` | Entry point (`test.cpp`), config checking, regression configs |
| `configs/h3/` | Configs for the H3 reproduction and the HBM/HBF design-space study |
| `configs/validation/` | Configs matched to the real-GPU, Ramulator2 and HBF-Sim comparisons |
| `scripts/` | Config generators, sweeps, result extraction and plots; `scripts/validation/` reproduces [`docs/validation.md`](docs/validation.md) |
| `results/` | Result summaries and figures; `results/validation/` holds measured GPU data |
| `docs/` | Validation, report, paper drafts, literature notes |
| `patch/` | Ramulator2 patch; HBF-Sim patch for sm_120 traces |

## Credits and licence

Based on LLMSimulator by Sungmin Yun, Kwanhee Kyung and Juhwan Cho (Seoul
National University), which builds on the simulator of *Duplex: A Device for
Large Language Models with Mixture of Experts, Grouped Query Attention, and
Continuous Batching* (MICRO 2024). Memory timing uses a modified
[Ramulator 2.0](https://github.com/CMU-SAFARI/ramulator2). Released under the
MIT licence ([`LICENSE`](LICENSE)).
