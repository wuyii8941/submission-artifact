# RQ1: Effectiveness

The historical paper reports the original campaign inventory. The current
public appendix counts upstream reports under a broader PR-inclusive status
policy and a specified author/report scope.

| Stack | Frozen paper inventory | Current reports (2026-12-19 JST) |
|---|---:|---:|
| PyTorch/Inductor | 31 | 39 |
| TensorFlow/XLA | 31 | 35 |
| IREE | 7 | 7 |
| TVM | 17 | 32 |
| **Total** | **86** | **113** |

The [current appendix](../../confirmed-bugs/README.md) records Fixed 106 / Open 7;
Fixed includes ongoing and closed/unmerged code-repair PRs. Its 93.8% share
describes that policy, not a landed-fix rate. Source directories, GitHub issue
state and repair evidence are linked per report.

The historical 102-directory reproducer corpus and previous snapshots remain
in `../../data/confirmed_bugs/`. The current report reuses 93 of those sources
and adds 20 source indexes, some without a packaged executable. Historical
experiment measurements and campaign attribution are not expanded by adding
upstream reports. Run `python3 tools/check_confirmed_bugs.py` from the root
to validate both inventories.

## Table II — 4-hour baseline replay

Table II (`tab:pipeline-gap`) compares DeepOpFuzz against four baselines
(Random, FreeFuzz, NNSmith, WhiteFox) under a 4-hour wall-clock budget
on PyTorch 2.11 with a shared eager-vs-compiled differential oracle.
Each method's saved trigger programs are attributed to the 30
PyTorch/Inductor root causes derived from the campaign bugs, and the
table reports distinct root causes hit per Inductor stage.

The driver, attribution script, cached reference results, and the
generated LaTeX snippet live under [`baseline_replay/`](baseline_replay/).
See `baseline_replay/README.md` for the reproduction recipe and the
methodology footnote about NNSmith's structural ceiling.
