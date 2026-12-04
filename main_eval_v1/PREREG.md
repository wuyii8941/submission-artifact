# PREREG — main_eval_v1 formal runs (written 2026-11-26, before any formal run)

This file fixes the settings of the 18 formal runs. It implements PLAN.md (§2–§5) as amended by
PLAN.md "偏差记录" up to 2026-11-26. Its sha256, PLAN.md's and the code's are in `FROZEN.json`.
Changes after freezing are appended to PLAN.md 偏差记录, never edited here.

## 1. Target and hardware
- Env `/data1/tzh/conda-envs/main_eval_cu132_1125` (python 3.11.18, always `python -I`).
- torch **2.16.0.dev20261125+cu132**, git **823c872fd535d181d5431fb54c38110b32459776**, CUDA 13.2, triton 3.9.0+gitb7ddcf86. Same build for every arm, every worker, replay and minimisation.
- 16 × Tesla T4 (sm75), driver 580.95.05, **2 workers per GPU**. Jobs start only on idle GPUs (no compute process of any user, < 500 MiB used).
- Temp/caches only under /data1/tzh (TMPDIR=/data1/tzh/tmp, per-slot Inductor/Triton caches inside each run dir).

## 2. Arms (6) × seeds (2026, 2027, 2028) = 18 runs
Outputs: `main_eval_v1/runs/<arm>_s<seed>`, log `runs/<arm>_s<seed>.log`, real PID `runs/<arm>_s<seed>.pid`.
All commands run from `main_eval_v1/code`; `P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python`;
`G` = the GPU list assigned by `launch_all.sh`; `S` = seed; `--seconds 2000000` is a safety cap only.

| Arm | Label in paper | GPUs | Budget (stop rule) | Command |
|---|---|---|---|---|
| A | TorchFuzz | 1 | 100,000 programs | `$P -I tfk/campaign.py --arm arms/tf_native.json --python $P --gpus G --per-gpu 2 --seconds 2000000 --seed S --max-programs 100000 --out runs/A_sS --cov` |
| OAT | OATest (faithful port, F1–F8) | 2 | 100,000 generated programs | `bash scripts/job_oat.sh S G runs/OAT_sS` = `gen_oatest.py --n 100000 --seed S --gpus <each G three times>` then `scripts/run_external.py --tasks runs/OAT_sS/prep/tasks.jsonl --out runs/OAT_sS --gpus G --per-gpu 2 --python $P --seed S --seconds 2000000 --cov` |
| WF | WhiteFox (regenerated on the target nightly with WhiteFox's own loop) | all 16, phase 2 | **100,000 generated programs** | `bash scripts/job_wf_regen.sh runs/WF_regen` = `baselines/wf_regen/wf_feedback.py --seeds 2026,2027,2028 --budget 100000` (vLLM on GPUs 0–14, trigger probes GPU 15 + 16 CPU) then per seed `wf_regen/wf_convert_regen.py` + `scripts/run_external.py --tasks runs/WF_regen/prep/tasks_sS.jsonl --out runs/WF_sS --gpus <6/5/5 GPUs> --per-gpu 2 --python $P --seed S --seconds 2000000 --cov` |
| B | LLM+TorchFuzz | 2 | 100,000 programs | `$P -I llm/controller.py --arm B --python $P --gpus G --per-gpu 2 --seconds 2000000 --seed S --budget 100000 --turns 1500 --cost-cap 120 --min-turn-interval 150 --out runs/B_sS --cov` |
| C | **Ours** (TFK) | 1 | 100,000 programs | `$P -I tfk/campaign.py --arm arms/tfk_full.json --python $P --gpus G --per-gpu 2 --seconds 2000000 --seed S --max-programs 100000 --out runs/C_sS --cov` |
| D | **Ours+LLM** | 2 | 100,000 programs | `$P -I llm/controller.py --arm D --python $P --gpus G --per-gpu 2 --seconds 2000000 --seed S --budget 100000 --turns 1500 --cost-cap 120 --min-turn-interval 150 --out runs/D_sS --cov` |

Arm notes
- **LLM arms (B, D)**: model `claude-opus-5-5`, same third-party relay and key file for both (`tfk_v1/secrets/anthropic_key`), `--turns 1500`, `--cost-cap 120` USD, `--min-turn-interval 150` s (kept, user decision 2026-11-26), budget 100,000 programs. A run ends at the first of: 100,000 programs, 1,500 turns, $120. If a run stops on turns or cost before 100k, it is reported at the programs reached (not extended). Outage back-off and `--resume-from` are allowed; every resume is logged in 偏差记录.
- **OATest**: faithful port (main_eval_v1/oatest: 399 loadable donors / 345 clusters from the nightly's pass tests, 40 NNSmith seeds 2026–2065). The seed is the driver RNG; budget counts generated programs, including synth failures (counted invalid, not executed). Oracle slots: 3 per GPU (6 for the 2 GPUs, ≥ the batch of 5 programs per donor; user decision 2026-11-26; speed only, verdicts unchanged).
- **Reproducibility (accepted upstream limitation, user decision 2026-11-26)**: a rerun with the same seed is not program-identical. Upstream TorchFuzz seeds split/chunk/cat parameters with `hash((size, torch.dtype))`, and `torch.dtype` hashes by object address (~20% of tool programs differ between reruns of A/B/C/D); C's feedback scheduling also depends on slot completion order. TorchFuzz is not patched. Every program's source is logged in `results/*.jsonl`, so replay, triage and minimisation are unaffected; different seeds produce disjoint programs.
- **WhiteFox** (user decision 2026-11-26, option (b); supersedes the released-corpus plan, whose artifacts are kept in `whitefox/superseded_corpus/`): WhiteFox's own pipeline re-run on the target nightly. Generation LLM StarCoder 4-bit GPTQ (`/data1/tzh/models/starcoder-GPTQ`, TheBloke/starcoder-GPTQ from bigcode/starcoder; env `forkcert-vllm`, vllm 0.9.2, fp16, max_model_len 8192, 1 GPU per server), sampling exactly as `starcoder_gen.py` (n=10, temperature 1.0, top_p 1.0, max_tokens 4096, WhiteFox EOF stop strings). Requirement step: WhiteFox's step 1 re-run on the nightly (`wf_regen/req_regen/extract_nightly.py` re-extracts the source snippets in WhiteFox's format; `summarize.py` = gpt4.py with `gpt-4.1-2025-04-14` substituted for the retired gpt-4-0613, temperature 0, max_tokens 512; 79 descriptions, $0.25; OpenAI calls via the local HTTPS_PROXY). Outputs in `whitefox/req_new/`: step-1 prompts `req2test/<opt>.txt` (WhiteFox nl2test template, builder reproduces the 61 released files byte for byte), feedback prompts `template-torch/feedback-loop-NL.txt` + `req/<opt>/<opt>_1.txt`; `wf_feedback.py` reads them via `REQ_DIR`. Optimizations: **78** targeted (user decision 2026-11-26: `fuse_conv_bn` removed like the 6 below, because `pre_grad.fuse_fx` returns early when grad is enabled, so it can never fire on the nightly; its description stays in req_new but is not prompted) = 79 described: 55 of the 61 released ones + the 24 new nightly sfdp patterns `sfdp=6..29` (`_sfdp_pattern_{k+1}`, the mapping match.py already defines). Excluded because their implementation is gone on the nightly: `replace_fx`, `cat_mm`, `cat_addmm` (no definition left) and `binary_unary=4/6/10` (linear binary+relu fusion no longer registered). Other new nightly passes (new mkldnn patterns, b2b_gemm, pad_mm, split_cat, ...) have no WhiteFox optimization key and are not targeted. The released sfdp=1 snippet (textually `_sfdp_pattern_3`) is corrected to `_sfdp_pattern_2`. Details: PLAN.md 偏差记录 2026-11-26 "WhiteFox 需求描述重新生成".
  - **Feedback loop** = WhiteFox's: per step, one prompt per optimization × 10 samples; with triggering examples, 3 examples chosen by `prompt_gen.select_examples(use_rl=True)` (Thompson sampling over Beta(α,β), prior (1,1)); update exactly as `torch-exec/eval/match.py` (α += hits, β += 10 − hits for the selected examples; new triggering programs deduplicated by `(model_code, input_code)` and added with the floor-average (α,β) of the updated selected examples). Step-synchronous per seed; numpy RNG seeded with S; vLLM sampling seed derived from (S, step, shard).
  - **Trigger** (WhiteFox: instrumented torch logs each optimization whose rewrite fires; a file `<opt>_<j>` triggers name iff `<opt>_<j>` starts with name; CPU ∪ CUDA): re-implemented without patching torch (`wf_regen/wf_trigger.py`): wrap `{Lowering,Graph,Replacement}PatternEntry.apply` (fires when a match is accepted) and log handler / search-fn names and the pattern repr; the 5 pre-grad function passes are wrapped and count when they rewrite the graph. Names map to keys as in match.py (`_sfdp_replacement_{k+1}`→`sfdp=k`, `match_mapping.txt` reprs for mkldnn after normalising `mkldnn.` prefix, `_users=N` and the decomposed silu form; 39/42 mkldnn keys map, the 3 unmappable ones are the excluded opts). Probe = WhiteFox CodeParser, `torch.manual_seed(420)`, `func.train(False)`, `no_grad`, eager then `torch.compile`, `TORCHINDUCTOR_PERMUTE_FUSION=1` (as run_torch.py); compilation stops after the FX passes. CPU probe sets `inductor.config.freezing=True` because the nightly runs mkldnn pointwise fusions and fuse_conv_bn only under freezing.
  - **Budget**: 100,000 generated programs per seed = 78 × 10 = 780 per step, 128 full steps + step 129 truncated to 160 (fixed optimization order). Valid / executed counts are outcomes. Seeds are independent generations. All 100k (in generation order) are converted with `wf_convert_new.convert` (WhiteFox CodeParser, 60 s alarm; rank parity → mode as before) and executed through the shared worker with live coverage and K2. Conversion failures count as invalid, not executed.
- **Ordering**: phase 1 = the 15 runs of A, C, OAT, B, D; phase 2 = WhiteFox (3 seeds, all 16 GPUs), started only after every phase-1 job has exited and all 16 GPUs are idle.

## 3. Oracle (all arms identical)
Unchanged `tfk.worker.run_task` from the frozen code snapshot (copied into each run dir): eager validity check, forward + gradient comparison against Inductor, fp64 reference, task timeout 180 s, worker recycle 300. Post-processing: `tfk/replay.py` 2/2 fresh-process replay, `tfk/triage.py`, `tfk/minimize.py` (scripts/postproc_me.sh), same for every arm.

## 4. Metrics (exactly PLAN.md §4)
- **Root causes**: candidates that reproduce 2/2 in fresh processes, are minimised and are not benign, deduplicated by mechanism by one person. New and known bugs reported separately.
- **Coverage**: line and branch coverage of torch/{_inductor,_dynamo,_functorch,_decomp,_refs,_prims,fx} (cov_v1 scope), collected **live for every program** (`--cov`, tfk/livecov.py, coverage.py branch=True) with **`compile_threads=1`**; no sampling. Branch = arc whose source line has >1 exit in coverage.py's static parse of the installed file. Per-program increments are unioned in task-id order (analysis/cov_k2.py). Reported: total lines, total branches, curves vs. program count, lines/branches unique to each arm. A worker killed on timeout reports no coverage for that program (same rule for all arms).
- **K2**: Inductor kernel names with the trailing `_<digits>` stripped (`triton_red_fused_add_sum_3` → `triton_red_fused_add_sum`). Only Inductor-generated kernels are counted: `@triton.jit def triton_*` (incl. Triton templates; `_triton_helper_fn_*` excluded) and `cpp_*` kernels bound via `async_compile.cpp*`. Extern/library calls are not counted. Same observer (tfk/observe.py) for every arm. Reported: distinct count, curve vs. program count, names unique to each arm.
- **Auxiliary**: valid-program fraction (invalid = conversion/synthesis failure, gen_failed, eager_invalid, unsupported), wall-clock time, GPU time, LLM cost. Reference only.

- **Main table** (frozen script): `$P -I analysis/main_table.py --root runs --out runs/main_table.json --rc <root-cause map>` computes every column above per run, the 3-seed mean/range, unique sets, curves on the executed and generated axes (identical for A/B/C/D), values at N = 61,000, and the statistics of §5 (C and D each vs A, OAT, WF, B; D vs C).

## 5. Statistics
Per metric: mean and range over the 3 seeds. Arm comparisons: Mann–Whitney U and Vargha–Delaney Â12. n = 3 per arm; limited power is stated in the paper. WhiteFox seeds are independent regenerations, like the other arms.

## 6. Out of scope / deferred
- G6 (pt211 control set): **deferred by user** (2026-11-26); not a gate for this run.
- Ablations: not run in this round. OATest "enhanced" variant: appendix upper bound only, not part of the 18 runs.

## 7. Launch
`main_eval_v1/launch_all.sh` (requires user approval). Phase 1: queue OAT, A, C, B, D (seeds 2026→2028); each job starts when enough idle GPUs exist; GPUs are released when the job PID exits. Phase 2: after PHASE1_DONE, wait for 16 idle GPUs, then `scripts/job_wf_regen.sh runs/WF_regen` (generation resumable per step; execution into runs/WF_s2026..2028). Existing `runs/<job>` dirs are never overwritten.

Monitor (read-only, hourly, started by hand right after launch_all.sh): `setsid nohup bash code/scripts/monitor_main.sh > /dev/null 2>&1 < /dev/null &` → `runs/monitor.log`.

## 8. Expected duration and cost (from P7 pilots, with live coverage, 2 workers/GPU; estimates, not stop rules)
| Arm | GPUs/run | Rate | Per run | 
|---|---|---|---|
| A | 1 | ~2,270 programs/GPU·h | ~44 h |
| C | 1 | ~2,250 programs/GPU·h | ~44 h |
| WF (phase 2, 3 seeds together) | 16 | gen: 780 programs/step/seed (pilot: 550/step, 625–797 s/step on 3 GPUs); 129 steps/seed; exec ~8,000 programs/GPU·h | gen 20–30 h + exec ~3 h ≈ 23–34 h for all 3 seeds (same 300k programs; fewer, larger steps), $0.25 API (requirements, one-off) |
| OAT | 2 | gen ~0.77 s/program with 6 oracle slots (3 per GPU; smoke2: 100 programs in 77 s) ≈ 21 h + exec ~1,050 programs/GPU·h × ~67–93k executed on 2 GPUs ≈ 32–44 h | ~55–65 h |
| B | 2 | pacing-limited: ~83 programs/turn, ≥150 s/turn → ~1,200 turns | ~52 h, ~$70 |
| D | 2 | ~100 programs/turn, ~152 s/turn → ~1,000 turns | ~42 h, ~$54 |
With all 16 GPUs free: phase 1 (15 runs) ≈ 96 h (OAT ~55–65 h; queue head-of-line: OAT×3, A×3, C×3, B s2026/s2027 start at once; B s2028, D s2026/s2027 start when A/C free GPUs at ~44 h, D s2028 when B frees at ~52 h; last runs end ≈ 94–96 h), ≈ 1,330 GPU·h; phase 2 (WhiteFox) ≈ 23–34 h, ≈ 370–540 GPU·h. Total ≈ 5–5.5 days wall if no other user holds GPUs. LLM cost ≈ $370 for the 6 LLM runs (B 3 × ~$70, D 3 × ~$54; hard cap 6 × $120 = $720); WhiteFox's only paid API use is the one-off requirement step ($0.25).
