# PyTorch three-seed results

## Counting basis

Counts use the 2026-12-08 review basis, identical to Table 3: the five excluded ids M52, M57, M61, M62, M63 are removed from every arm and seed; retained catalog root ids are split into **known** (upstream report exists: main_union prior ids, 47 ids) and **new** (no upstream match: 16 ids). Study-local crash/numeric clusters are not counted. Seed 2026 values come from the 12-08 catalog review; seeds 173173/941941 apply the same excluded set and known/new lists to the seed-repeat adjudications.

Excluded from the independent count (and the reason):

- **M52** — Dynamic backward reproduces. No control separates the TypedExpr conversion failure from issue 208298.
- **M57** — The trigger supplies a Python scalar where torch.add documents a Tensor input. The documented form passes.
- **M61** — Issue 208279 is an indirect-dependency variant of the existing constant-folding guard from PR 173444.
- **M62** — Dynamic complex convolution backward reproduces CantSplit. No control separates it from the existing range-splitting reports.
- **M63** — Archived observations exist. The independent check verified eager padding only and did not establish the compiled result.

Reclassified as previously reported: M48 (207239), M53 (203795), M68 (206723), N06 (119883), N07 (82230).

## Unique root causes per arm and seed

Cell: total (known/new). WhiteFox was run for seed 2026 only.

| arm | seed 2026 | seed 173173 | seed 941941 | 3-seed union |
|---|---:|---:|---:|---:|
| A TorchFuzz | 5 (4/1) | 3 (2/1) | 3 (2/1) | 5 (4/1) |
| B LLM+TorchFuzz | 20 (16/4) | 17 (13/4) | 14 (12/2) | 27 (21/6) |
| C Ours | 38 (31/7) | 25 (24/1) | 26 (22/4) | 42 (34/8) |
| D Ours+LLM | 40 (33/7) | 29 (26/3) | 31 (26/5) | 47 (36/11) |
| OAT OATest | 5 (3/2) | 3 (2/1) | 2 (2/0) | 5 (3/2) |
| WF WhiteFox | 9 (7/2) | — | — | 9 (7/2) |
| union (arms run in that seed) | 63 (47/16) | 33 (28/5) | 34 (28/6) | 58 (43/15) (A–D+OAT); 63 (47/16) incl. WF |

Per-arm roots (2026 / 173173 / 941941 / union):

- **A TorchFuzz** — 2026: M30, M36, M38, M40, M56 [excluded: M57]; 173173: M30, M40, M56 [excluded: none]; 941941: M30, M40, M56 [excluded: M57]; union: M30, M36, M38, M40, M56
- **B LLM+TorchFuzz** — 2026: M07, M14, M15, M18, M19, M22, M23, M24, M25, M27, M28, M30, M33, M36, M40, M42, M47, M50, M51, M56 [excluded: M57]; 173173: M18, M19, M24, M25, M27, M28, M30, M34, M36, M39, M40, M42, M44, M45, M47, M56, M67 [excluded: M62]; 941941: M18, M19, M24, M25, M27, M28, M30, M36, M40, M41, M42, M56, M67, M68 [excluded: M62]; union: M07, M14, M15, M18, M19, M22, M23, M24, M25, M27, M28, M30, M33, M34, M36, M39, M40, M41, M42, M44, M45, M47, M50, M51, M56, M67, M68
- **C Ours** — 2026: M01, M02, M03, M04, M05, M06, M07, M09, M10, M12, M13, M14, M16, M21, M24, M25, M26, M27, M28, M30, M32, M33, M35, M36, M37, M39, M40, M42, M44, M45, M46, M47, M53, M56, M64, M66, M67, M68 [excluded: M52, M61, M62]; 173173: M01, M04, M09, M12, M13, M18, M19, M21, M24, M25, M26, M27, M30, M33, M34, M35, M36, M37, M39, M40, M42, M44, M53, M67, M68 [excluded: M61]; 941941: M01, M04, M09, M12, M13, M18, M19, M21, M24, M25, M26, M27, M30, M34, M35, M36, M37, M39, M40, M44, M45, M53, M56, M58, M67, M68 [excluded: M52]; union: M01, M02, M03, M04, M05, M06, M07, M09, M10, M12, M13, M14, M16, M18, M19, M21, M24, M25, M26, M27, M28, M30, M32, M33, M34, M35, M36, M37, M39, M40, M42, M44, M45, M46, M47, M53, M56, M58, M64, M66, M67, M68
- **D Ours+LLM** — 2026: M01, M03, M04, M05, M06, M07, M08, M09, M10, M12, M13, M14, M16, M17, M21, M24, M25, M26, M27, M28, M30, M32, M33, M35, M36, M37, M39, M40, M41, M42, M44, M45, M46, M49, M51, M53, M54, M64, M65, M68 [excluded: M52, M61, M63]; 173173: M01, M04, M09, M12, M13, M18, M19, M21, M24, M25, M26, M27, M28, M30, M32, M34, M35, M36, M37, M39, M40, M41, M42, M44, M45, M53, M56, M67, M68 [excluded: M61]; 941941: M01, M04, M09, M12, M13, M18, M19, M21, M24, M25, M26, M27, M28, M32, M33, M34, M35, M36, M37, M39, M40, M41, M42, M44, M45, M47, M53, M56, M66, M67, M68 [excluded: M61]; union: M01, M03, M04, M05, M06, M07, M08, M09, M10, M12, M13, M14, M16, M17, M18, M19, M21, M24, M25, M26, M27, M28, M30, M32, M33, M34, M35, M36, M37, M39, M40, M41, M42, M44, M45, M46, M47, M49, M51, M53, M54, M56, M64, M65, M66, M67, M68
- **OAT OATest** — 2026: M29, M31, M34, M59, M60 [excluded: none]; 173173: M29, M34, M59 [excluded: none]; 941941: M29, M34 [excluded: none]; union: M29, M31, M34, M59, M60
- **WF WhiteFox** — 2026: M06, M11, M12, M20, M27, M43, M48, M55, M58 [excluded: none]; 173173: —; 941941: —; union: M06, M11, M12, M20, M27, M43, M48, M55, M58

## Ablation (same counting basis)

| config | seed 2026 | seed 173173 | seed 941941 | 3-seed union |
|---|---:|---:|---:|---:|
| NS w/o structure | 5 (4/1) | 5 (4/1) | 4 (3/1) | 5 (4/1) |
| NC w/o conditions | 31 (24/7) | 21 (18/3) | 26 (23/3) | 39 (30/9) |
| NF w/o feedback | 39 (32/7) | 25 (23/2) | 27 (23/4) | 48 (39/9) |

The seed-2026 ablation retention counts match the 12-08 review; repeats count retained catalog M ids only (N01–N07 are seed-2026 ablation roots and appear only in the 2026 column). For M ids first seen in the repeat seeds, known/new follows the main-union classification.

## Seed-repeat adjudication (raw, before the 12-08 exclusions)

Catalog M roots reproduce the seed-2026 catalogue; study-local roots are new signature clusters (S crash, N numeric) and are not counted.

| group | cases | confirmed | excluded | catalog M roots | removed by 12-08 review | study-local roots | study-local cases |
|---|---:|---:|---:|---:|---|---:|---:|
| pt_A_s173173 | 1239 | 1208 | 31 | 3 | — | 61 | 1156 |
| pt_A_s941941 | 1283 | 1249 | 34 | 4 | M57 | 55 | 1186 |
| pt_B_s173173 | 1919 | 1751 | 168 | 18 | M62 | 249 | 895 |
| pt_B_s941941 | 1764 | 1601 | 163 | 15 | M62 | 235 | 929 |
| pt_C_s173173 | 2612 | 2301 | 311 | 26 | M61 | 117 | 597 |
| pt_C_s941941 | 2325 | 1977 | 348 | 27 | M52 | 106 | 555 |
| pt_D_s173173 | 2825 | 2497 | 328 | 30 | M61 | 144 | 890 |
| pt_D_s941941 | 2663 | 2269 | 394 | 32 | M61 | 160 | 728 |
| pt_OAT_s173 | 1192 | 530 | 662 | 3 | — | 25 | 477 |
| pt_OAT_s941 | 742 | 434 | 308 | 2 | — | 18 | 392 |
| pt_nostruct_s173173 | 1431 | 1339 | 92 | 5 | — | 43 | 675 |
| pt_nostruct_s941941 | 1521 | 1437 | 84 | 4 | — | 60 | 814 |
| pt_nocond_s173173 | 1394 | 1128 | 266 | 22 | M61 | 89 | 793 |
| pt_nocond_s941941 | 1276 | 987 | 289 | 27 | M61 | 79 | 632 |
| pt_nofb_s173173 | 2732 | 2394 | 338 | 26 | M61 | 138 | 701 |
| pt_nofb_s941941 | 2632 | 2317 | 315 | 28 | M61 | 136 | 701 |

## Coverage and K2 (three-seed mean ± sample sd)

Per-program metrics (lines/branches executed and distinct Inductor kernel names K2), 100k programs per arm/seed; ablation rows are three seeds too:

| arm | lines | branches | K2 |
|---|---:|---:|---:|
| A TorchFuzz | 87395 ± 356 | 16612 ± 95 | 22969 ± 19 |
| B LLM+TorchFuzz | 103240 ± 3485 | 21489 ± 1079 | 68069 ± 5911 |
| C Ours | 108228 ± 962 | 22915 ± 231 | 42411 ± 85 |
| D Ours+LLM | 112438 ± 2050 | 24356 ± 605 | 49532 ± 2267 |
| OATest | 80852 ± 44 | 14337 ± 21 | 33300 ± 3365 |
| NS w/o structure | 88466 ± 182 | 16905 ± 78 | 16736 ± 93 |
| NC w/o conditions | 107149 ± 749 | 22610 ± 184 | 39289 ± 96 |
| NF w/o feedback | 108467 ± 214 | 23031 ± 5 | 61697 ± 130 |

Target component — TorchInductor CUDA backend scheduling (7 files, 5,818 lines / 2,370 branch directions; three-seed mean ± sd, percent):

| method | line % | branch % |
|---|---:|---:|
| TorchFuzz | 46.06 ± 0.13 | 32.55 ± 0.14 |
| Ours | 51.33 ± 0.56 | 37.43 ± 0.59 |
| OATest | 46.64 ± 0.30 | 32.73 ± 0.02 |
| w/o structure | 46.85 ± 0.24 | 33.32 ± 0.10 |
| w/o conditions | 50.78 ± 0.74 | 36.78 ± 0.79 |
| w/o feedback | 51.67 ± 0.22 | 37.76 ± 0.22 |

Full component — TorchInductor Python (all `torch/_inductor` Python source; three-seed mean ± sd, percent):

| method | line % | branch % |
|---|---:|---:|
| TorchFuzz | 31.18 ± 0.15 | 17.58 ± 0.17 |
| Ours | 35.36 ± 0.40 | 22.37 ± 0.41 |
| OATest | 30.79 ± 0.04 | 17.24 ± 0.03 |
| w/o structure | 31.26 ± 0.05 | 17.65 ± 0.06 |
| w/o conditions | 35.12 ± 0.31 | 22.06 ± 0.31 |
| w/o feedback | 35.54 ± 0.03 | 22.58 ± 0.03 |

Component-scope three-seed means are recorded for A, C, OATest and the three ablations; B/D component rows exist for seed 2026 only. Per-seed values for every arm are in `data/per_seed.csv` (per-program metrics), `data/target_coverage_per_seed.csv`, `data/component_coverage_per_seed.csv`.

