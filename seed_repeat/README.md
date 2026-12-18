# Seed-repeat results (seeds 2026, 173173, 941941)

Results of the two additional seeds `173173` and `941941` next to the main seed `2026` already reported in `../main_eval_v1/` (PyTorch) and `../tvm_port/` (TVM). Only arms and seeds actually run are listed: WhiteFox has seed 2026 only; TVM OATest repeats are not settled (see `tvm/RESULTS.md`). PyTorch runs 100,000 programs per arm and seed; TVM runs 10,000.

## PyTorch — unique root causes (known/new)

2026-12-08 review basis (same as Table 3): excluded ids M52, M57, M61, M62, M63 removed; known = upstream report exists, new = none found; study-local clusters are not counted. Each cell: total (known/new).

| arm | seed 2026 | seed 173173 | seed 941941 | 3-seed union |
|---|---:|---:|---:|---:|
| A TorchFuzz | 5 (4/1) | 3 (2/1) | 3 (2/1) | 5 (4/1) |
| B LLM+TorchFuzz | 20 (16/4) | 17 (13/4) | 14 (12/2) | 27 (21/6) |
| C Ours | 38 (31/7) | 25 (24/1) | 26 (22/4) | 42 (34/8) |
| D Ours+LLM | 40 (33/7) | 29 (26/3) | 31 (26/5) | 47 (36/11) |
| OAT OATest | 5 (3/2) | 3 (2/1) | 2 (2/0) | 5 (3/2) |
| WF WhiteFox | 9 (7/2) | — | — | 9 (7/2) |
| union of arms run in that seed | 63 (47/16) | 33 (28/5) | 34 (28/6) | 58 (43/15) (A–D+OAT) |

With WhiteFox (seed 2026 only) the 3-seed union is 63 (47/16). Details, ablation table and coverage: `pytorch/RESULTS.md`; machine-readable root ids: `pytorch/rootcauses.json`.

## TVM — crash root causes (known/related/new)

Same crash-mechanism rules as the seed-2026 table; counted roots = known + related + new (design and drop are listed but not counted; `U99_*` are unmatched crash signatures, not counted). Each cell: total (known/related/new).

| arm | seed 2026 | seed 173173 | seed 941941 | 3-seed union |
|---|---:|---:|---:|---:|
| A TorchFuzz | 35 (3/7/25) | 35 (3/7/25) | 36 (3/7/26) | 37 (3/7/27) |
| B LLM+TorchFuzz | 47 (5/10/32) | 43 (6/9/28) | 42 (5/10/27) | 56 (6/11/39) |
| C Ours | 63 (7/10/46) | 60 (6/11/43) | 55 (6/11/38) | 75 (8/11/56) |
| D Ours+LLM | 71 (8/12/51) | 67 (6/12/49) | 61 (5/11/45) | 77 (8/13/56) |
| OATest | 8 (1/1/6) | not settled | not settled | 8 (2026 only) |
| union | 93 (10/14/69) | — | — | 85 (9/13/63) A–D; 93 (10/14/69) incl. OATest 2026 |

Details and coverage: `tvm/RESULTS.md`; root ids: `tvm/rootcauses.json`.

## Files

- `pytorch/RESULTS.md`, `pytorch/rootcauses.json`
- `tvm/RESULTS.md`, `tvm/rootcauses.json`
- `data/` — per-seed and three-seed coverage / K2 / line / branch CSVs
- `validation/README.md` — validation experiments and their results, raw receipts in `validation/`
