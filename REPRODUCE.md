# Reproducing Paper Results

This document maps each major paper claim to the script that reproduces it,
along with expected runtime on a single NVIDIA T4 / A6000 GPU class.

## Quick reference

| Paper element | Script | Approx. budget |
|---|---|---|
| Table I (`tab:bug-summary`) | `data/confirmed_bugs/` + paper text | (catalog only) |
| Table II (`tab:pipeline-gap`, RQ1 4 h replay coverage of 30 PT/Inductor root causes) | `evaluation/rq1_effectiveness/baseline_replay/launch_4h_runs.sh` + `attribute_table2.py` | 4 h × 5 methods in parallel |
| Table III (`tab:budget-split`, RQ2 efficiency) | `evaluation/rq2_efficiency/launch_template_runs.sh` + `build_timecurve.py` | 4 h × 5 seeds × 4 modes |
| Table IV (`tab:rq3-contribution`, RQ3 ablation) | see RQ3 section below | derived from RQ2 runs |
| Table V (`tab:components`, RQ3 BugsInDLLs validation) | `evaluation/rq3_ablation/bugsindlls/run_bugsindlls_batch.py` | configurable |
| Figure 1 (`fig:inductor-regions`) | static (paper) | – |
| Figure 2 (`fig:behavior-gap`) | static (paper) | – |
| Figure 3 (`fig:overview`) | static (paper) | – |
| Figure 4 (`fig:rq2-efficiency`) | `evaluation/rq2_efficiency/run_benchmark.py` + `evaluation/extract_curves.py` | RQ2 budget |
| `main_eval_v1` — six-arm PyTorch campaign, root-cause catalog, ablation | `main_eval_v1/` (see its README) | 100k programs per arm × 6 |

## RQ1 — Effectiveness (campaign bugs)

See `data/confirmed_bugs/{pytorch, tensorflow, iree, tvm}/`. Each
subdirectory holds minimized reproducers for the bugs reported in the
paper. Each reproducer's header comment lists the exact stack version
that triggers it.

### Single-bug reproducer (recommended)

`tools/run_repro.sh <bug-dir>` is a stack-aware dispatcher that picks the
right interpreter, sets stack-specific environment (e.g. `LD_LIBRARY_PATH`
for TVM, `TF_CPP_MIN_LOG_LEVEL` for TensorFlow), and runs the canonical
`.py` in the bug directory. Set these once per shell:

```bash
export DOF_PT_PYTHON=/path/to/pt-nightly/venv/bin/python
export DOF_TF_PYTHON=/path/to/tf-nightly/venv/bin/python
export DOF_TVM_HOME=/path/to/tvm-install
export DOF_IREE_PYTHON=/path/to/iree-venv/bin/python
```

then:

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_003_slice_scatter_backward
tools/run_repro.sh data/confirmed_bugs/tvm/bug_001_gemv_keyerror
```

### All bugs at once

`tools/run_all_repros.sh [stack]` loops over every reproducer (optionally
filtered to one stack), writes per-bug logs and a summary CSV under
`results/repro_run_<timestamp>/`. Each repro gets a 5-minute soft cap
(override with `DOF_REPRO_TIMEOUT`).

```bash
tools/run_all_repros.sh                 # all 86 bugs
tools/run_all_repros.sh pytorch         # just the PT bugs
```

Exit-code convention: `0` means the reproducer ran to completion (some
bugs use stdout markers like "BUG CONFIRMED" / "MISMATCH" rather than a
non-zero exit); non-zero means the bug manifested as a crash or error;
`124` is the dispatcher timeout.

## RQ2 — Efficiency (historical benchmark)

```bash
cd evaluation/rq2_efficiency
./launch_template_runs.sh        # 5 seeds × 4 modes × 4 h budget
                                 # ~12 h wall-clock on 8 GPUs in parallel
python build_timecurve.py        # produces the cross-seed efficiency CSV
python plot_kd_rootcause.py      # plots Figure 4
```

Random worker is wrapped with restart-on-crash logic
(`launch_random_restart.sh`) because random sampling occasionally
triggers CUDA illegal memory access in the generated programs.

**Pre-computed data for Table III columns:**

| Column | Source file |
|---|---|
| Bugs reached (2 h / 4 h) — targeted / random / nnsmith / whitefox | `data_rootcause_5seed.csv` (5-seed mean) |
| Bugs reached (2 h / 4 h) — FreeFuzz | see note below |
| Kernels reached (2 h) | `results_sat_pilot/*_seed42.json` → first `timeseries` entry where `time_sec ≥ 7200` → `["sat"]["1"]` |
| Kernels reached (4 h) | `results_sat_pilot/*_seed42.json` → last `timeseries` entry where `time_sec ≤ 14400` → `["sat"]["1"]` |
| Kernels stressed (2 h) | same entries as above → `["sat"]["10"]` |
| Kernels stressed (4 h) | same entries as above → `["sat"]["10"]` |

> **FreeFuzz bugs-reached (2.6 / 2.0):** The raw FreeFuzz runs are in
> `results_freefuzz_5seed/`; per-seed JSON files track how many programs
> triggered new kernel fingerprints, not root-cause–matched bug counts.
> Converting fingerprints to the same root-cause denominator used by the
> other columns requires the FreeFuzz API-model library to map triggered
> APIs to the benchmark's 48 ground-truth bug signatures.
> To reproduce: (1) clone the FreeFuzz repository and set
> `KERNELFUZZ_FREEFUZZ_SRC` to its source root; (2) use the root-cause
> matcher bundled in that project (analogous to
> `evaluation/rq3_ablation/bugsindlls/run_and_match_bugsindlls.py` but
> targeting the RQ2 benchmark's `ground_truth_bugs.csv` denominator)
> to map each seed's triggered APIs to the 48 ground-truth bug signatures.
> Without this library, the raw `unique_bugs` field in the FreeFuzz JSONs
> reflects fingerprint-level counts, not the root-cause–matched
> 2.6 / 2.0 values in the paper.

> **Checkpoint-timing note:** The `results_sat_pilot/` JSON files record
> one checkpoint every ~10 s, so the first checkpoint at or after 7200 s
> and the last at or before 14400 s may land a few seconds off the boundary.
> Paper values were read from these same checkpoints; expected deviation
> is ≤ 4 kernels (e.g., FreeFuzz 4 h kernels-reached: artifact 367 vs.
> paper 366 — the FreeFuzz run finished at t=14339 s, one checkpoint before
> the 4 h mark, so the paper rounds to the nearest available checkpoint).

> **"8 bugs not reached by any baseline" (evaluation §RQ2):** This count
> is computed as `targeted_union(4h) − baseline_union(4h)` = 16 − 8 = 8,
> where `baseline_union` is the union of Random, NNSmith, and WhiteFox
> (verified in `data_rootcause_union.csv`). FreeFuzz is also a baseline
> but its root-cause–matched bugs are a subset of Random's coverage:
> FreeFuzz finds at most 3 bugs (2.6 mean), all of which trigger APIs that
> Random also exercises across its 8 matched root causes, so including
> FreeFuzz does not change the union count of 8.

See `evaluation/rq2_efficiency/README.md` for the full data-source map.

## RQ3 — Ablation (generation + oracle contribution)

The component ablation (Table IV / `tab:rq3-contribution`) is derived
from the same RQ2 benchmark runs by toggling the generation mode
(targeted vs random) and the oracle (full differential vs forward-only).
The summary JSON is at
`evaluation/rq3_ablation/results/ablation_rootcause_summary.json`;
`evaluation/rq3_ablation/results/README.md` documents how each row maps
to a `(mode, oracle)` pair and how the paper's crash-only rows are
derived from the benchmark's silent-correctness construction.

The external BugsInDLLs validation (Table V / `tab:components`) is a
separate driver:

```bash
cd evaluation/rq3_ablation/bugsindlls
python run_bugsindlls_batch.py
```

The reference-free / metamorphic rediscovery results reported in the
appendix are backed by JSON files under
`evaluation/rq3_ablation/metamorphic_results/`.

## RQ4 — Portability (IREE / TVM)

The 24 IREE + TVM bugs are evidenced by the per-bug reproducers in
`data/confirmed_bugs/iree/` and `data/confirmed_bugs/tvm/`. Supporting
discovery-campaign logs for the TF/XLA primary campaign live in
`evaluation/rq4_portability/results/`.

```bash
cd evaluation/rq4_portability
./run_tf_1800s_parallel.sh    # TF/XLA budget-controlled discovery campaign
# IREE / TVM bug-level repros live in data/confirmed_bugs/{iree,tvm}/
```

## main_eval_v1 — PyTorch campaign

`main_eval_v1/` is a self-contained PyTorch campaign: six arms (TorchFuzz,
LLM+TorchFuzz, Ours/TFK, Ours+LLM, OATest, WhiteFox) × 100,000 generated
programs on `torch 2.16.0.dev20261125+cu132`, with fresh-process replay,
minimization and manual root-cause adjudication, plus a component ablation at
the same budget. `main_eval_v1/README.md` has the per-arm commands and the
code layout; `main_eval_v1/PREREG.md` is the frozen protocol.

| Result | Where |
|---|---|
| Per-arm counts, coverage, rejected reasons, the 68 root causes (M01–M68) | `main_eval_v1/results/rootcauses_main.md` (`.json` for machine reading) |
| Minimized reproducer per root cause | `main_eval_v1/results/repro/Mxx.py` |
| Line/branch coverage and K2 curves | `main_eval_v1/results/coverage/` |
| Component ablation (NS/NC/NF) and discovery curves | `main_eval_v1/results/ablation/` |
| Per-arm campaign state (config, triage, signatures) | `main_eval_v1/results/arm_summaries/<arm>/` |

## Expected outputs

- CSVs under `results/` (created at run time)
- Per-run JSONs under `evaluation/<rq>/results_*/`
- Aggregated tables printed to stdout

## Known limitations

- Some random-generation runs (RQ2 baseline) hit transient CUDA errors
  and require the restart wrapper. Total wall-clock for the random
  baseline may exceed the 4-hour budget by a few minutes.
- External datasets (WhiteFox tests, BugsInDLLs corpus) must be
  obtained from their original projects; see `INSTALL.md`.
