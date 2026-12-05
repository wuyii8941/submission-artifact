# Coverage data

Only the merged mechanism table (`mechanisms.json`) is committed here. The raw
dumps are large and are kept with the experiment data on the lab machine
(about 315 MB in total), not in Git:

| Raw data | Approx. size | Notes |
|---|---|---|
| gcov `.gcov` files for TVM `src/` | 57 MB | line / branch coverage behind the `src/` columns of `RESULTS.md` |
| per-program K2 decisions, Ours | 56 MB | `hour*.jsonl`, one kernel-name decision set per program |
| per-program K2 decisions, TorchFuzz | 74 MB | same format |
| per-program K2 decisions, B | 62 MB | same format |
| per-program K2 decisions, D | 46 MB | same format |
| OATest replay output | 22 MB | `results.jsonl` |

`mechanisms.json` is the merged Ours/TorchFuzz mechanism table used by
`ROOTCAUSES.md`: one entry per mechanism, with the per-arm program counts and
the classification tags that feed `mech_classes.json`.

The summary numbers derived from all of the above are in `RESULTS.md`
(sections 0.1 and 0.3).
