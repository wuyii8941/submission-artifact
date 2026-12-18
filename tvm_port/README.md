# TVM 10k Campaign

Cross-framework campaign that imports PyTorch programs into Apache TVM and
compiles them for CUDA:

```
torch.export  ->  tvm.relax.frontend.torch.from_exported_program  ->  tvm.compile(target="cuda")
```

Target: apache/tvm `main` @ `84657c01` (0.28.dev0), CUDA 13.2, T4 (sm75).
Five groups x 10,000 programs (seed 2026): Ours, TorchFuzz, OATest,
LLM+TorchFuzz (B), Ours+LLM (D). The PyTorch nightly
(2.16.0.dev20261125+cu132) supplies the programs and the eager reference only.
Repeat seeds 173173 and 941941, with the same mechanism rules and coverage
tables, are in `../seed_repeat/tvm/RESULTS.md`.

The [TVM architecture and reproduction guide](ARCHITECTURE.md) describes the current worker, the versions used by the seed repeats, portable treatment configuration and the fixed CUDA Relax coverage scope.

## Results

- 14,147 crashing programs from the four `torch.export` arms replay 2/2 in
  fresh processes and collapse to 97 mechanisms; **93 counted root causes**
  (69 new / 14 related / 10 known), plus 3 design limitations and 1
  mechanism that did not reproduce on the third run.
- Component split: TVM compiler internals 47, PyTorch front-end 38,
  OATest internals 8.
- K2 (per-program kernel-name decisions, all programs): Ours 2,697,
  TorchFuzz 2,663, OATest 1,570, B 1,166, D 2,231.
- `src/` line / branch coverage: Ours 29.6% / 11.5%, TorchFuzz 27.5% / 10.0%,
  B 29.0% / 11.1%, D 29.4% / 11.5%.

## Contents

| Path | Contents |
|---|---|
| `RESULTS.md` | Final results: coverage tables, root-cause tables, OATest verdict, numeric root causes |
| `ROOTCAUSES.md` | Mechanism <-> issue draft <-> minimal repro <-> failure site (file:line) <-> upstream issue <-> controls |
| `candidates.json`, `mech_classes.json` | Per-mechanism bucket counts and representative programs; per-mechanism class (new / related / known / design / drop) |
| `drafts/` | 36 issue drafts, each with a self-contained torch-only reproducer |
| `repros/` | 36 minimal reproductions, each verified 2/2 in fresh processes |
| `coverage/mechanisms.json` | 75 Ours/TorchFuzz mechanisms after merging (program counts per arm) |
| `code/` | Program generation, eager reference, and the `torch.export` -> Relax worker code |

Raw coverage dumps are excluded from Git (about 315 MB: gcov `.gcov` files for
`src/`, per-program K2 JSONL decisions, and OATest replay output). The summary
numbers derived from them are in `RESULTS.md`; see `coverage/README.md`.
