# Environment (main_eval_v1)
- Env: /data1/tzh/conda-envs/main_eval_cu132_1125 (python 3.11.18; run with -I)
- torch 2.16.0.dev20261125+cu132, git 823c872fd535d181d5431fb54c38110b32459776, CUDA 13.2
- triton 3.9.0+gitb7ddcf86 (pulled by the torch wheel), numpy 2.4.6
- Index: https://download.pytorch.org/whl/nightly/cu132 (latest at 2026-11-26; cu130 index stops at dev20261102)
- Driver 580.95.05, 16x Tesla T4 (sm75)
- coverage 7.17.5 (cov_v1 copy, main_eval_v1/code/covdeps)
- scipy 1.17.1 (pip, 2026-11-26; statistics in analysis/main_table.py only). Installed with --no-cache-dir; torch/numpy/triton unchanged (pip freeze adds only scipy).
- WhiteFox helper deps: main_eval_v1/code/wfdeps (frozen copy of tfk_v1/baselines_v1/pydeps: astunparse 1.6.3, six 1.17.0, packaging 26.4, wheel 0.48.0)
- Abandoned, unused: /data1/tzh/conda-envs/main_eval_1125 (aborted cu130 install)

## Verification checks
- K2 probe (checks/k2_probe.py, GPU15): 6/6 programs match names parsed from Inductor output code (pointwise, red, per, mm+extern, max-autotune mm, scan).
- Coverage probe (checks/cov_probe2.py, fresh processes, 3 programs): live deltas union 65,063 lines / 88,657 arcs vs single-session reference 64,972 / 88,531. Reference is deterministic (2 runs, 0 diff). Live is a strict superset (+91 lines, +126 arcs, 0.14%), all in async_compile / triton_heuristics / compile-worker code.
