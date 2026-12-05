# [Relax][PyTorch frontend] `torch.clamp` with a symbolic (SymInt-derived) bound fails in `broadcast_to`: `the given one is ir.PrimType`

### 🐛 Describe the bug

`_clamp` accepts a tensor bound by testing `isinstance(a_max, int | float)`. Anything else is assumed to be an FX value and resolved through `self.env` (`base_fx_graph_translator.py:392-400`):

```python
if isinstance(a_max, fx.Node):
    a_max = self.env[a_max]
...
a_max = self.block_builder.emit(relax.op.broadcast_to(a_max, self.shape_of(x)))
x = self.block_builder.emit(relax.op.minimum(x, a_max))
```

Under dynamic shapes a scalar expression such as `x.size(0) - 1` survives export as a scalar, and `self.env[...]` yields a `relax.PrimValue` (type `PrimType`), not a tensor. `broadcast_to` requires a Tensor, so `InferTypeBroadcastTo` throws (`src/relax/op/tensor/manipulate.cc:242`).

Clamping indices or values to a runtime-known extent (`clamp(i, 0, n - 1)`, `clamp(x, lo, hi)` with bounds read from an input's shape) is a common pattern, so it should not be a hard import failure: `minimum`/`maximum` broadcast a scalar fine in Relax, and the bound can be materialized as a 0-dim tensor or passed as a scalar operand to `relax.op.clip`.

The identical code appears for `a_min` (`base_fx_graph_translator.py:379-386`), so both bounds are affected.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.clamp(x, 0, x.size(0) - 1)


x = torch.randn(20, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: broadcast_to requires the input data to be Tensor. However, the given one is ir.PrimType
```

- Fails: dynamic shape with a bound derived from a `SymInt` (`max=x.size(0) - 1`, `min=x.numel() // 2`, …), for either bound.
- Passes: a Python scalar bound (`torch.clamp(x, 0, 4.0)`), and a bound passed as a 0-dim tensor input (that path resolves to a Tensor and broadcasts).

Expected: the module compiles (the bound is a scalar and needs no broadcast), or the frontend converts the `PrimValue` to a 0-dim tensor before broadcasting.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
