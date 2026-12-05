# [DLight] `Reduction` rule reorders a fused reduction whose binding is not partially affine (`embedding` followed by `sum`)

### 🐛 Describe the bug

`F.embedding(ids, w)` with a 3-D index tensor and every extent `Dim.AUTO`, followed by a
reduction over the middle axis (`sum(dim=1)`), imports and lowers, then aborts while the
DLight `Reduction` rule schedules the reduction block:

```
ScheduleError: An error occurred in the schedule primitive 'reorder'.
Error message: The block s_tir.SBlock#0 is required to have an partial affine binding under ax0_ax1_ax2_fused_0
```

The rule's `_sch_inner_spatial` (`python/tvm/s_tir/dlight/gpu/reduction.py:311-355`) fuses
the spatial loops and reorders them against the reduction loop:

```python
s = sch.fuse(*s)
sch.reorder(s, r)
```

`reorder` verifies the block binding under the fused loop with `CheckPartialAffineBinding`
(`src/s_tir/schedule/analysis/analysis.cc:604`, error string at `:618-628`), which requires
the block's `iter_values` to form an affine (surjective iter-map) function of the fused loop
variable. For this program they do not: the embedding gather is fused into the reduction's
write-back block, and its bounds are expressed with `min`/`max` over symbolic divisions, e.g.

```
v0 = T.min(ax0_ax1_ax2_fused_0 // s39, (ax0_ax1_ax2_fused_0 * 4 + 3) // (s39 * 4))
     + ax1_ax2_ax3_fused // (...)
Ts.where(T.min(...) + ... < s23 and ... < s39)
```

With symbolic extents `DetectIterMap` cannot invert that binding, so the affinity check
fails. With static extents the bounds fold to constants and the same schedule applies. The
rule has already mutated the schedule (fused and bound loops) when it raises; it should have
declined the function — as the rule loop expects (`dlight/base/transform.py:99-110` only
advances to the next rule when `apply` returns `None`) — leaving the block to the fallback
schedule.

```python
import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, ids):
        w = torch.ones((6, 4), dtype=torch.float64, device="cuda")
        return F.embedding(ids, w).sum(dim=1)


ids = torch.randint(0, 6, (5, 5, 18), device="cuda")
ep = torch.export.export(M(), (ids,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
    print([ln for ln in lines if ln.startswith("Error message:")][0])
```

Output:

```
ScheduleError: ScheduleError: An error occurred in the schedule primitive 'reorder'.
Error message: The block s_tir.SBlock#0 is required to have an partial affine binding under ax0_ax1_ax2_fused_0
```

- Fails: `embedding` of a 3-D all-symbolic index tensor, then `sum(dim=1)` (or `nansum(dim=1)`).
- Passes: the same program with static `ids`; with only one of the three index extents
  dynamic; with a 4-D all-symbolic index tensor; a plain 4-D input with all extents dynamic
  reduced over `dim=1` (no gather producer); and `embedding` followed by `softmax` (no
  reduction over `dim=1`).

Expected: `Reduction.apply` should verify that the block is partially affine under the loop
it fuses (`IsPartialAffineBinding` / `DetectIterMap`) and return `None` so the fallback
schedule handles it, instead of leaving the schedule half-mutated and raising. The same
program with static shapes compiles, so this is a dynamic-extent-only failure of the rule's
applicability check.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
