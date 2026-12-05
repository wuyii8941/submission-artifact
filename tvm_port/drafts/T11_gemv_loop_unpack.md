# [dlight] GEMV inner-reduction schedule crashes on block structures its applicability check does not exclude

### 🐛 Describe the bug

The GEMV rule's applicability check (`python/tvm/s_tir/dlight/gpu/gemv.py:47-83`) accepts a
function with `block_info.iters` of length 2 or 3 and a vector input, then calls
`sch_inner_reduction`. That function unconditionally unpacks four loops
(`python/tvm/s_tir/dlight/gpu/gemv.py:324`):

```python
batch, s, r, c = sch.get_loops(block=block)
```

When a broadcast is fused into the reduction, the block is enclosed by an extra spatial
loop and the unpack raises instead of the rule declining:

```
ValueError: too many values to unpack (expected 4)
```

A broadcasted matrix multiplied by a mask and reduced (`triu` over an expanded view,
below) is enough to hit it. The same failure is reached by the `triu` fuzz program in the
pilot campaign (`0.28.dev0`, CUDA backend, default dlight scheduling).

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.triu(x[0:1].expand(5, 10, 5), 2).sum(dim=-1)


x = torch.randn(5, 10, 5, dtype=torch.float16, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: too many values to unpack (expected 4)
```

- Fails: `expand`/broadcast fused into `triu` + `sum` (`broadcast_to` in the imported graph).
- Passes: `triu(x[0:1], 2).sum(dim=-1)` without the expand, and
  `x[0:1].expand(5, 10, 5).sum(dim=-1)` without the `triu`; both compile.
- The reduction is legal; the import succeeds and the crash is in the dlight schedule
  application.

Expected: `sch_inner_reduction` should verify that `sch.get_loops(block)` has the shape it
assumes (four loops, or the normalized `[batch, s, r, c]` form) and return `None` so the
next rule (general reduction or fallback) is tried, instead of raising an unpack error.

### Second crash site in the same rule

The same applicability gap produces a different error on a different block structure.
`sch_inner_reduction` also fuses the two innermost loops of the cached read
(`gemv.py:178-181`):

```
fused_load = sch.fuse(*cache_loops[-2:])
```

When the block's iteration structure makes one of those loops annotated — the rule has
already bound `blockIdx`/`threadIdx` and vectorized a load loop earlier in the same function
— `fuse` refuses the annotated loop (`loop_transformation.cc:250`,
`HasAnnotationOrThreadBindingError`):

```
ScheduleError: An error occurred in the schedule primitive 'fuse'.
Error message: The primitive can't be applied because the loop ir.For#0 has annotation or thread binding
```

This is reached by a program whose function contains several matmul blocks at float64
(`op:hsplit:` sample, `(188, 31) @ (31,)` GEMV inside a chain of matmuls); it crashes at
`gemv.py:181` instead of `:324`. Both sites are the same defect: the rule's applicability
check (`gemv.py:47-83`) admits blocks whose iteration structure the inner-reduction
schedule cannot handle, and the failure surfaces as an internal schedule error instead of
the rule declining and the fallback being used.


### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
