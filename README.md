# DeepOpFuzz — Anonymized Artifact

This is the artifact for the paper *DeepOpFuzz: Operation-Guided Fuzzing for
Deep Learning Compiler Stacks*, anonymized for double-blind review.

## What's in this repository

```
kernelfuzz/         Core fuzzing framework (generation, oracles, kernel tracing)
evaluation/         Scripts for the experiments reported in the paper
  rq1_effectiveness/ RQ1 — historical experiment and current-report index
  rq2_efficiency/    RQ2 — historical benchmark (5 seeds × 4 modes × 4h)
  rq3_ablation/      RQ3 — reuses rq2_efficiency runs + BugsInDLLs
    bugsindlls/      External API-level benchmark (Table V, tab:components)
  rq4_portability/   RQ4 — TensorFlow / IREE / TVM cross-framework
  baselines/         WhiteFox / NNSmith replay helpers for RQ2
data/
  confirmed_bugs/   Historical 102-entry reproducer corpus and snapshots
confirmed-bugs/     Current public status appendix (2026-12-19, Japan time):
                    113 reports; Fixed 106, Open 7 under its stated PR policy
```

## Getting started

See `INSTALL.md` for environment setup and `REPRODUCE.md` for the mapping
from each paper claim (table/figure/RQ answer) to the script that reproduces
it.

## Notes for reviewers

- All paths referencing `${ARTIFACT_ROOT}` should be set to the location
  of this repository on your machine (or any writable directory used as
  the working root).
- External dependencies (PyTorch, IREE, TVM, BugsInDLLs corpus, WhiteFox
  pre-generated tests) are described in `INSTALL.md`. Download URLs point
  to the official upstream projects.
- Historical reproducer directory names remain anonymized. The current
  status appendix identifies the upstream reports and their repair evidence.

The [current status appendix](confirmed-bugs/README.md), checked on
2026-12-19 (Asia/Tokyo), contains 39 PyTorch/Inductor, 35 TensorFlow/XLA,
32 TVM and 7 carried-forward IREE reports. Its **106 Fixed** comprise
84 with fix records, 15 with ongoing repair PRs and 7 with only closed,
unmerged repair PRs. **Fixed is a reporting category under this policy; it
does not imply that all 106 fixes landed.** There are 7 Open reports and
33 representative issues still open on GitHub. Fixed share is 93.8%.

The historical 102-entry reproducer corpus remains intact. The current report
reuses 93 of those source directories and adds 20 source indexes; indexes
without a bundled standalone script say so. Neither inventory updates nor
upstream status establish raw experiment attribution or remeasure the paper's
historical results. Validate counts, sources and snapshots with
`python3 tools/check_confirmed_bugs.py`.
