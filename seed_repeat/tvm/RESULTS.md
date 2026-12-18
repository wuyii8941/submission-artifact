# TVM three-seed results

## Counting basis

Crash root causes use the seed-2026 mechanism rules (`mechanisms.py`) and the 97-entry `../tvm_port/mech_classes.json` (class new / related / known / design / drop). Counted roots = known + related + new. Design limitations and the one non-reproducing mechanism (drop) are listed but not counted. `U99_*` are crash signatures not matched by a rule; they are not counted. Only crashing programs are root causes here; OATest repeats are not settled.

## Seed 2026 (reference, from tvm_port/RESULTS.md)

| arm | counted | known | related | new | design | drop |
|---|---:|---:|---:|---:|---:|---:|
| A TorchFuzz | 35 | 3 | 7 | 25 | 2 | 0 |
| B LLM+TorchFuzz | 47 | 5 | 10 | 32 | 3 | 1 |
| C Ours | 63 | 7 | 10 | 46 | 3 | 1 |
| D Ours+LLM | 71 | 8 | 12 | 51 | 3 | 1 |
| OAT OATest | 8 | 1 | 1 | 6 | 0 | 0 |
| UNION A+B+C+D+OAT | 93 | 10 | 14 | 69 | 3 | 1 |

## Seed repeats and three-seed union

| arm | seed | confirmed cases | crash cases | counted | known | related | new | design | drop | unmatched programs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A TorchFuzz | 173173 | 6865 | 6445 | 35 | 3 | 7 | 25 | 2 | 0 | 2201 |
| A TorchFuzz | 941941 | 6755 | 6346 | 36 | 3 | 7 | 26 | 2 | 0 | 2288 |
| A TorchFuzz | **union** | — | — | 37 | 3 | 7 | 27 | 2 | 0 | — |
| B LLM+TorchFuzz | 173173 | 2230 | 2172 | 43 | 6 | 9 | 28 | 3 | 0 | 2 |
| B LLM+TorchFuzz | 941941 | 2003 | 1946 | 42 | 5 | 10 | 27 | 3 | 0 | 3 |
| B LLM+TorchFuzz | **union** | — | — | 56 | 6 | 11 | 39 | 3 | 1 | — |
| C Ours | 173173 | 3821 | 3640 | 60 | 6 | 11 | 43 | 2 | 0 | 723 |
| C Ours | 941941 | 4262 | 4068 | 55 | 6 | 11 | 38 | 3 | 0 | 1587 |
| C Ours | **union** | — | — | 75 | 8 | 11 | 56 | 3 | 1 | — |
| D Ours+LLM | 173173 | 2822 | 2583 | 67 | 6 | 12 | 49 | 3 | 0 | 9 |
| D Ours+LLM | 941941 | 2061 | 1871 | 61 | 5 | 11 | 45 | 2 | 0 | 4 |
| D Ours+LLM | **union** | — | — | 77 | 8 | 13 | 56 | 3 | 1 | — |

Per-seed repeat union across A–D: seed 173173: 75 (7/12/56), seed 941941: 74 (7/12/55).

All-arm 3-seed union (A–D): 85 (9/13/63), design 3, drop 1; with OATest seed 2026 added: 93 (10/14/69).

Per-arm mechanism ids are in `rootcauses.json` (`arms_union_3seed`, `arms_seed_2026`, `seed_repeat_groups`).

## OATest repeats

Seed 2026: 8 counted roots (1 known / 1 related / 6 new). Repeat seeds: not settled; evidence review in progress (historical classifier hits are leads, not final counts).

| seed | reps checked | pass replay + well-formed | historical classifier hit classes | excluded (precondition) | same OA4/#20499 family | pending |
|---|---:|---:|---:|---:|---:|---:|
| 173 | 102 | 15 | 4 | 1 | 5 | 9 |
| 941 | 89 | 8 | 2 | 1 | 1 | 6 |

## Coverage and K2 (three-seed mean ± sample sd)

`src/` gcov (full TVM source; line % / branch direction %, `Taken at least once`):

| arm | line % | branch % | replay tasks (3 seeds) |
|---|---:|---:|---:|
| A TorchFuzz | 27.44 ± 0.06 | 10.03 ± 0.04 | 29309 |
| B LLM+TorchFuzz | 28.77 ± 0.51 | 10.88 ± 0.35 | 18358 |
| C Ours | 29.68 ± 0.08 | 11.52 ± 0.06 | 28829 |
| D Ours+LLM | 29.61 ± 0.20 | 11.54 ± 0.10 | 28094 |

Relax transform component (all 56 `src/relax/transform` translation units):

| arm | line % | branch % |
|---|---:|---:|
| A TorchFuzz | 27.39 ± 0.01 | 10.76 ± 0.00 |
| B LLM+TorchFuzz | 27.90 ± 0.08 | 11.19 ± 0.05 |
| C Ours | 28.35 ± 0.06 | 11.50 ± 0.06 |
| D Ours+LLM | 28.14 ± 0.14 | 11.42 ± 0.07 |

Target — TVM CUDA default Relax transforms (15 units, 3,653 lines / 10,128 branch directions):

| arm | line % | branch % |
|---|---:|---:|
| A TorchFuzz | 60.41 ± 0.02 | 24.87 ± 0.01 |
| B LLM+TorchFuzz | 61.05 ± 0.24 | 25.56 ± 0.15 |
| C Ours | 61.83 ± 0.18 | 26.13 ± 0.18 |
| D Ours+LLM | 61.59 ± 0.20 | 26.13 ± 0.11 |

TVM OATest has no gcov recording. Per-seed values are in `data/tvm_gcov_per_seed.csv`.

K2 (distinct kernel decisions; program counts differ for B/D repeats because those runs reached fewer programs):

| arm | 2026 | 173173 | 941941 | 3-seed mean ± sd |
|---|---:|---:|---:|---:|
| A | 2663 | 2690 | 2682 | 2678.3 ± 13.9 |
| B | 1166 | 1214 | 1090 | 1156.7 ± 62.5 |
| C | 2697 | 2800 | 2686 | 2727.7 ± 62.9 |
| D | 2231 | 2153 | 2191 | 2191.7 ± 39.0 |
| OAT | 1568 | 1651 | 1466 | 1561.7 ± 92.7 |

