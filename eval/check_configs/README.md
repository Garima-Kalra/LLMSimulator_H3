# Check configs: HBF flash timing model

Configs that verify the HBF flash timing model: read latency (t_R), plane
parallelism, latency hiding buffer (LHB), LHB capacity and idle-aware LHB.

Common setup: Llama-3.1-405B, 32 x B200 (TP 32, CP 4), cascaded HBM+HBF,
10M-token shared context, 1,000 input + 1,000 output tokens, 2 decode steps.

Run all checks from the repository root (after building): `bash eval/check_configs/run_checks.sh`.

Or run one config from `build/`:

    ./run ../eval/check_configs/<name>.yaml | grep "^Total:"

`Total` is the simulated time of 2 decode steps in ns (step time = Total / 2).

File names: `<flash model>_<LHB mode>_<HBM/HBF die split>_b<requests>`.

| Config | Checks | Expected Total (ns) |
|---|---|---|
| bandwidth_only_8H8F_b256 | H3 bandwidth-only model (no t_R) | 96,197,924.58 |
| bandwidth_only_8H8F_b512 | same, 512 requests | 144,898,019.04 |
| bandwidth_only_12H4F_b256 | same, 12H4F | 138,938,092.26 |
| ideal_lhb_tr20us_8H8F_b256 | ideal model + LHB hides t_R = 20 us fully: equals bandwidth-only | 96,197,924.58 |
| ideal_lhb_tr20us_12H4F_b256 | same, 12H4F | 138,938,092.26 |
| plane64_no_lhb_8H8F_b256 | plane model, 64 planes/die, no LHB | 486,040,005.34 |
| plane64_no_lhb_12H4F_b256 | same, 12H4F | 904,326,975.20 |
| plane64_lhb_8H8F_b256 | plane model, 64 planes/die, LHB | 451,033,020.13 |
| plane64_lhb_12H4F_b256 | same, 12H4F | 869,046,975.20 |
| plane512_lhb_8H8F_b256 | plane model, 512 planes/die, LHB | 96,205,988.58 |
| plane512_lhb_12H4F_b256 | same, 12H4F | 149,034,220.26 |
| ideal_lhb_cap_eq1_12H4F_b256 | LHB capacity = H3 Eq. 1 size (19.07 MiB/site): equals no cap | 138,938,092.26 |
| ideal_lhb_cap10mib_12H4F_b256 | LHB capacity 10 MiB/site | 217,786,324.93 |
| ideal_lhb_cap5mib_12H4F_b256 | LHB capacity 5 MiB/site | 383,534,156.96 |
| plane64_idle_aware_lhb_8H8F_b64 | idle-aware LHB, 64 requests | 438,593,902.34 |
| plane64_idle_aware_lhb_8H8F_b256 | idle-aware LHB, 256 requests | 471,053,897.95 |
| plane64_idle_aware_lhb_8H8F_b512 | idle-aware LHB, 512 requests | 517,897,738.50 |
| plane64_idle_aware_lhb_12H4F_b64 | same, 12H4F | 856,880,872.19 |
| plane64_idle_aware_lhb_12H4F_b256 | same, 12H4F | 889,204,618.46 |
| plane64_idle_aware_lhb_12H4F_b512 | same, 12H4F | 935,920,467.20 |
