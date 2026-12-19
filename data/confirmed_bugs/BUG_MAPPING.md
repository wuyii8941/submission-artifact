# Current report and historical reproducer mapping

The current [2026-12-19 report (Japan time)](../../confirmed-bugs/README.md)
has **113 reports: Fixed 106, Open 7** — PyTorch/Inductor 39,
TensorFlow/XLA 35 (including OpenXLA), TVM 32, and IREE 7 carried forward.

The current policy counts 84 reports with a fix record, 15 with an ongoing
code-repair PR, and 7 with only closed/unmerged code-repair PRs as Fixed.
It does not imply that all 106 repairs landed. There are 33 representative
issues still open on GitHub. The report-to-source mapping is in
[status.json](../../confirmed-bugs/status.json).

## Retained historical corpus

This directory retains the original **102-entry** paper86 + additions13 +
additions3 reproducer inventory. Its metadata is preserved in
[catalog.json](catalog.json), its previous mapping in
[BUG_MAPPING_20261216.md](BUG_MAPPING_20261216.md), and its former repair
classification in [the Dec 16 snapshot](../../rebuttal/bug_fix_status_20261216.json).

The current report uses 93 of these source directories and 20 new source
indexes in confirmed-bugs/sources/. The remaining 9 historical entries are
retained outside the current supplied reporting scope. See
[the scope reconciliation](../../confirmed-bugs/SCOPE.md).
Neither historical copies nor linked parent/same-cause reports add to the
current total. A source index without a bundled reproducer says so.

Validate both inventories with `python3 tools/check_confirmed_bugs.py`.
The historical batch runner operates on these 102 directories; the report
update does not claim a new framework replay or campaign-run attribution.
