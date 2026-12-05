# [Relax][Torch frontend] `torch.slice_scatter` rejects mixed dtypes that PyTorch promotes

### 🐛 Describe the bug

PyTorch's `slice_scatter` promotes `src` to the dtype of `data`: with `data` of dtype
`float32` and `src` of dtype `float16` (or `float64`), `torch.slice_scatter` returns a
`float32` result. The Torch frontend passes `src` to `relax.op.slice_scatter` unchanged
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:2412`, emit at
`:2456-2458`), and the op's type inference requires the two operands to have identical
dtypes (`src/relax/op/tensor/manipulate.cc:3198-3204`), so a valid graph fails at import:

```
TypeError: SliceScatter op requires the input data to have the same type as src. However, the given types are data: T.float32, src: T.float16
```

`torch.export` keeps `aten.slice_scatter.default` as-is, so any program that calls
`slice_scatter` with a differently-typed `src` is rejected, even though eager runs it and
casts the source.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, s):
        return torch.slice_scatter(x, s, 0, 1, 3)


x = torch.zeros(6, dtype=torch.float32, device="cuda")
s = torch.ones(2, dtype=torch.float16, device="cuda")
ep = torch.export.export(M(), (x, s), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: SliceScatter op requires the input data to have the same type as src. However, the given types are data: T.float32, src: T.float16
```

- Fails: `float32` data with a `float16` or `float64` `src` (10/10 programs in the
  `slice_scatter` fuzz bucket reproduce), static or dynamic shapes.
- Passes: same-dtype `slice_scatter`. The mutation form `y[1:3] = s` also imports, because
  `run_decompositions()` leaves `aten.copy` in front of the `slice_scatter`, and
  `aten.copy` already casts `s` to `y`'s dtype; only a direct `slice_scatter` (or any graph
  whose `src` reaches the op uncast) hits the check.

Expected: cast `src` to `data`'s dtype in `_slice_scatter` before emitting the op (the
same way the frontend handles other promotions, e.g. `_promote_common_dtype` and
`promote_binary_op_args`). Torch's rule for this op is cast-to-`data`, not a common
promoted dtype: `slice_scatter(float32, float16)` is `float32`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
