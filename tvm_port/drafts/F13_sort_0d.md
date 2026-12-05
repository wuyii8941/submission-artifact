# [Relax][PyTorch frontend] `torch.sort` on a 0-D tensor fails: `GatherElements requires axis to be within the input dimension range [0, -1]`

### 🐛 Describe the bug

`torch.sort(x, 0)` on a 0-D tensor is valid PyTorch — the tensor is already sorted, so it is returned unchanged with index 0 — and it survives `torch.export` as `aten.sort.default(x, 0)`. The frontend lowers `sort` to `argsort` plus `gather_elements` (`base_fx_graph_translator.py:2590-2598`):

```python
indices = self.block_builder.emit(relax.op.argsort(x, dim, descending, dtype="int64"))
values = self.block_builder.emit(relax.op.gather_elements(x, indices, axis=dim))
```

`argsort` accepts axis 0 here, but `gather_elements` requires `0 <= axis < ndim`; with `ndim == 0` the valid range printed is `[0, -1]` and construction throws (`InferTypeGatherElements`, `src/relax/op/tensor/manipulate.cc:2390`):

```
ValueError: GatherElements requires axis to be within the input dimension range [0, -1]. However, the given axis is 0
```

For a 0-D input the correct lowering is trivial — `values = x`, `indices = const(0, "int64")` with shape `()` — and it avoids relying on either op accepting a vacuous axis.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.sort(x, 0)[0]


x = torch.randn((), device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: GatherElements requires axis to be within the input dimension range [0, -1]. However, the given axis is 0
```

- Fails: `torch.sort` / `torch.argsort` on a 0-D tensor (any `dim` value that export normalizes to 0).
- Passes: `torch.sort` on a 1-D or higher tensor, including dim 0.

Expected: a 0-D sort returns the input as values and a 0-D zero as indices, matching eager.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
