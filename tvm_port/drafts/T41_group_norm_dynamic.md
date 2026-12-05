# [dlight] general-reduction schedule binds a loop whose subtree is not compact dataflow (`group_norm` with dynamic shapes)

### 🐛 Describe the bug

`F.group_norm(x, 1, weight=w, bias=b)` with symbolic shapes compiles to a single reduction
block, and the dlight general-reduction rule
(`python/tvm/s_tir/dlight/gpu/general_reduction.py`) applies its multi-block reduction
schedule to it. After the split/reorder it calls `sch.bind(tx, "threadIdx.x")`
(`general_reduction.py:222`), but the loop's subtree is not compact dataflow, so the s_tir
schedule primitive rejects it:

```
Error message: The queried subtree root ir.For#0 in SRef tree does not have compact dataflow, because its child block s_tir.SBlock#1 on SRef tree is neither a local complete block nor a local reduction block.
```

The analysis detail says the reduction block violates condition #5 ("the reduction block
vars are not used to index the output tensors") once the reduced extent is symbolic: the
group-norm reduction was split into `(ax0_fused, ax1_0*256 + ax1_1)` with an out-of-bound
`Ts.where`, so the block no longer matches either the local-complete or the local-reduction
definition. The same program with static shapes compiles, so the rule works on the shape it
was written for and only crashes on the symbolic-extent variant.

```python
import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, w, b):
        return F.group_norm(x, 1, weight=w, bias=b)


x = torch.randn(16, 11, dtype=torch.float16, device="cuda")
w = torch.randn(11, dtype=torch.float16, device="cuda")
b = torch.randn(11, dtype=torch.float16, device="cuda")
d = Dim.AUTO
ep = torch.export.export(M(), (x, w, b), dynamic_shapes=({0: d, 1: d}, {}, {}), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
Error message: The queried subtree root ir.For#0 in SRef tree does not have compact dataflow, because its child block s_tir.SBlock#1 on SRef tree is neither a local complete block nor a local reduction block.
```

- Fails: `group_norm` with symbolic batch and channel extents (`Dim.AUTO` on both dims);
  appending matmuls does not change the failure.
- Passes: the same `group_norm` with static shapes.
- The failure is in schedule application, i.e. after a successful import.

Expected: the general-reduction rule should verify that the block it schedules satisfies
the `bind` preconditions (compact dataflow / local reduction) and return `None` so the
fallback schedule is used, instead of raising a `ScheduleError` for a legal program. The
symbolic-extent path also needs its `Ts.where` predicated block to remain a recognizable
reduction block.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
