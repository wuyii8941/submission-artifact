# PyTorch campaign — main evaluation (`main_eval_v1`)

Six arms × 100,000 generated programs on one PyTorch build (seed 2026), with
fresh-process replay, minimization and manual root-cause adjudication, plus a
component ablation at the same budget. This directory contains the campaign
code, the arm configurations, and the curated results behind the tables and
figures.

## Setting

- Target: `torch 2.16.0.dev20261125+cu132` (git `823c872fd535d181d5431fb54c38110b32459776`),
  CUDA 13.2, `triton 3.9.0+gitb7ddcf86`, `torch.compile` with the Inductor backend.
- Hardware: 16 × Tesla T4 (`sm_75`), 2 workers per GPU.
- Every generated program is executed eagerly first. A program that eager
  rejects is counted invalid and is not executed compiled. Otherwise it is
  exported with `torch.export` and compiled; forward outputs (and, for the
  Python arms, gradients) are compared with eager against a float64
  reference, and integer outputs must match exactly.
- Every alarm is replayed in a fresh process (2/2 required) and minimized.
  Discarded classes (all recorded in `results/rootcauses_main.md`): NaN/inf
  comparison artifacts, RNG differences, eager-backend failures, unsupported
  features, harness artifacts, OOM, precision-only differences (1-ulp
  sensitivity, TF32, `emulate_precision_casts`), integer wraparound/overflow,
  tie-sensitive indexing.
- Protocol: [`PREREG.md`](PREREG.md) (frozen before the formal runs).
  Environment: [`ENV.md`](ENV.md).

## Arms

| Arm | Label | What it is |
|---|---|---|
| A | TorchFuzz | Released TorchFuzz generator, used unchanged (dynamic shapes, fullgraph). |
| B | LLM+TorchFuzz | Model in the loop: it chooses TorchFuzz requests and writes programs itself. |
| C | **Ours (TFK)** | Kernel-signature-guided generation: conditions (sizes including `2^k±1` and learned switch points, rank, layouts, value classes, execution contexts), OpInfo/foreach/HOP operator injection, a rare-signature corpus with switch-point probes. |
| D | Ours+LLM | C plus the model in the loop. |
| OAT | OATest | Faithful port of OATest to this build (399 loadable donors / 345 clusters, NNSmith seeds). |
| WF | WhiteFox | WhiteFox's own pipeline regenerated on this build (StarCoder 4-bit GPTQ, 78 targeted optimizations). |

## Code layout

```
code/tfk/            campaign supervisor, generator, conditions, observer (K1/K2/K3
                     kernel signatures), oracle/triage, replay, minimization, live
                     coverage, worker
code/arms/           arm configurations (tfk_full.json for C/D, tf_native.json for A)
code/llm/            model controller and prompt material for B/D
code/baselines/      OATest generator/oracle and WhiteFox regeneration drivers
code/vendor/torchfuzz/  frozen TorchFuzz snapshot the campaign generated from
code/cov_v1_ref/     coverage measurement reference (line/branch definition)
code/scripts/        launch, monitoring, post-processing, GPU allocation
code/analysis/       main table and curve generation (main_table.py, final.py, cov_k2.py)
```

## Results

- `results/rootcauses_main.md`, `results/rootcauses_main.json` — per-arm
  counts, coverage, rejected candidates by reason, and the **68 distinct root
  causes** (M01–M68; 44 class 1 = already reported upstream, 24 class 2 = new),
  with notes on the adjudication.
- `results/repro/Mxx.py` — one minimized reproducer per root cause; all were
  replayed 2/2 in fresh processes.
- `results/coverage/` — real-time per-program line/branch coverage and K2
  curves for A–D (`{A,B,C,D}.json`), `summary.md` with the six-arm table and
  curve values, `curves.png`/`curves.pdf`, and per-arm unions in `merged/`.
- `results/k2/` — K2 definition checks, normalized series, and the
  `k2curve_*.json` per arm.
- `results/ablation/` — `RESULTS.md` (component ablation: NS = −structure,
  NC = −conditions, NF = −feedback, each 100k; oracle-side ablation computed
  from C), `rc_discovery.json` (program count at which each root cause is
  first reached), `rc_sets.json`.
- `results/arm_summaries/<arm>/` — `manifest.json` (arm configuration and run
  metadata), `triage.json` (alarm clusters and labels), and, where recorded,
  `final_state.json` and `sig_hits.json` (kernel-signature hits used by the
  feedback scheduler).

## Reproducing

From `main_eval_v1/code`, with `P` the Python of a matching torch build:

```bash
# A: vanilla TorchFuzz
$P -I tfk/campaign.py --arm arms/tf_native.json --python $P --gpus 0 \
    --per-gpu 2 --seconds 2000000 --seed 2026 --max-programs 100000 --out runs/A_s2026 --cov

# C: TFK
$P -I tfk/campaign.py --arm arms/tfk_full.json --python $P --gpus 0 \
    --per-gpu 2 --seconds 2000000 --seed 2026 --max-programs 100000 --out runs/C_s2026 --cov

# B / D: model in the loop (needs an API key file; see --key-file)
$P -I llm/controller.py --arm B --python $P --gpus 0,1 --per-gpu 2 \
    --seconds 2000000 --seed 2026 --budget 100000 --turns 1500 --out runs/B_s2026 --cov

# OATest / WhiteFox: see scripts/job_oat.sh and scripts/job_wf_regen.sh
```

Post-processing (same pipeline for every arm): replay → triage → minimize →
diagnostic variants; see `tfk/replay.py`, `tfk/triage.py`, `tfk/minimize.py`.
Tables and curves: `python -I analysis/main_table.py`, `analysis/cov_k2.py`,
`analysis/final.py`.

Paths inside the scripts and recorded JSONs reflect the original environment
(`/data1/tzh/...`); adjust them to the artifact root.

## What is not included

- Raw run directories (~80 GB of per-program sources, results, caches and
  worker logs). Everything needed for the reported tables and figures is in
  `results/`.
- API keys for the model arms; B/D need a key file at run time.
- Copies of third-party dependencies (`anthropic` SDK, `coverage`, the pip
  packages used by the WhiteFox driver); install them from upstream. The
  frozen TorchFuzz snapshot used as the generator is included under
  `code/vendor/torchfuzz/`.

The reported main evaluation and the ablation use seed 2026.
`PREREG.md` documents the full three-seed plan. Results for the other two
seeds (173173 and 941941), using the same counting basis, are in
`../seed_repeat/` (PyTorch and TVM results, coverage/K2 and validation).
