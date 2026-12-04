# K2 sanity check (2026-12-01)

Question: is B's K2 lead (61,366 vs D 47,002) caused by a dedup or naming problem?

## Definition actually used (code/tfk/observe.py)
K2 = distinct Inductor kernel names (`triton_*` from `@triton.jit def`, `cpp_*` from `async_compile.cpp`) with the trailing `_<n>` stripped.
On this nightly the name is `<kind>_fused_<sorted, deduplicated original-ATen op names of every node fused into the kernel>` (utils.get_fused_kernel_name, descriptive_names="original_aten"); `kernel_name_max_ops=10` exists in config but is not used, so names are not truncated.

## Checks
- Names re-segmented into ATen/prims op names: 100% parse for A/B/OAT/WF, all but 4 (C) / 1 (D). No leftover counters, hashes or user identifiers, so the suffix stripping and the cross-program dedup are correct. **No dedup or naming bug.**
- But K2 counts exact op *sets* per kernel, so it grows combinatorially with long random fused chains, and view/constant ops and the per/red choice (size-dependent) create extra names.

| arm | K2 | merge per/red | + drop view/copy ops | + drop constant ops | op pairs co-fused | distinct ops in kernels | share of names seen in 1 program | kernels with >=6 ops |
|---|---|---|---|---|---|---|---|---|
| A | 22,949 | 21,802 | 9,966 | 7,823 | 1,156 | 64 | 0.62 | 0.25 |
| B | 61,366 | 58,968 | 47,430 | 43,422 | 11,970 | 247 | 0.82 | 0.34 |
| C | 42,494 | 39,720 | 29,123 | 25,381 | 15,625 | 347 | 0.62 | 0.17 |
| D | 47,002 | 43,641 | 31,918 | 28,086 | 16,993 | 351 | 0.68 | 0.19 |
| OAT | 29,982 | 26,675 | 13,715 | 13,064 | 2,131 | 77 | 0.43 | 0.37 |
| WF | 6,052 | 5,756 | 4,087 | 4,016 | 2,682 | 182 | 0.65 | 0.21 |

Growth 50k -> 100k programs (k2curve_*.log): K2 B +27,835, C +18,748, D +20,317; op pairs B +1,977, C +3,130, D +3,246; ops B +20, C +8, D +3.
B: only 58,320/100,000 programs produce any kernel, yet 82% of its names occur in exactly one program.

## Reading
K2 is computed correctly. B's lead is real under the pre-registered definition and survives normalization (43,422 vs 28,086), but it comes from many distinct long op combinations built from a smaller op vocabulary (247 ops vs 351). At the op level and op-pair level, D > C > B > all others.
Scripts: k2stats.py, k2norm.py (k2norm.json), k2curve.py (k2curve_<arm>.log).
