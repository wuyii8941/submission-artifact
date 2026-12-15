# #<anon>: slice_scatter backward gradient corruption (variant)

- **Issue**: <upstream issue, anonymized for review>
- **Status**: Closed as duplicate; canonical entry: `../bug_005_slice_scatter_backward/`
- **Related**: #<anon> (bug_013), #<anon> (bug_007)
- **Root Cause**: stride-0 broadcasting path triggered when slice_scatter's overwritten region excludes index 0, causing incorrect gradient scaling in Inductor's backward codegen.
- **Distinction from #<anon>**: #<anon> zeroes the gradient when the overwritten slice *includes* index 0 (constant-fold at coordinate 0). #<anon> produces incorrect gradient scaling when the slice *excludes* index 0 (different stride-0 broadcasting path).

## Counting correction (2026-12-16)

Upstream marked this report as a duplicate. It remains in the frozen paper86
inventory for traceability and is excluded from independent report totals.
The historical distinction above is not evidence of a separate accepted root.
