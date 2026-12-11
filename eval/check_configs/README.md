# Redo check configs

Configs used to verify the redo of the post-28 Sep changes. Run from `build/`:

    ./run ../eval/redo_configs/<name>.yaml | grep "^Total:"

`Total` is the simulated time of 2 decode steps in ns (step time = Total / 2).

| Config | Checks | Expected Total (ns) |
|---|---|---|
| b256 | defaults = 28 Sep code (8H8F, batch 256) | 96,197,924.58 |
| v_8H8F_bwonly | ideal model + LHB = bandwidth-only | 96,197,924.58 |
| v_12H4F_bwonly | same, 12H4F | 138,938,092.26 |
| v_12H4F_p64_lhb | plane model, 64 planes, LHB | 869,046,975.20 |
| v_12H4F_p64_nolhb | plane model, 64 planes, no LHB | 904,326,975.20 |
| v_8H8F_p64_lhb | plane model, 8H8F, LHB | 451,033,020.13 |
| v_8H8F_p64_nolhb | plane model, 8H8F, no LHB | 486,040,005.34 |
| v4_cap10 | LHB capped at 10 MiB, 12H4F | 217,786,324.93 |
| v9_8H8F_b256 | idle-aware LHB, 8H8F, batch 256 | 471,053,897.95 |
| v9_12H4F_b512 | idle-aware LHB, 12H4F, batch 512 | 935,920,467.20 |
