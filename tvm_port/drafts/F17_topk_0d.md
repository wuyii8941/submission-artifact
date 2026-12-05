# [Relax] `relax.op.topk` crashes type inference on a rank-0 input (`IndexError: Index 0 out of bounds 0`)

### 🐛 Describe the bug

PyTorch allows `topk` on a 0-D tensor: `torch.topk(torch.tensor(3.0), 1, 0)` returns a 0-D value and a 0-D index. Importing that program crashes inside Relax type inference before any lowering happens. The frontend call is ordinary (`base_fx_graph_translator.py:2675`):

```python
relax.op.topk(x, k=k, axis=dim, largest=largest, ret_type="both", dtype="int64")
```

Constructing the `Call` re-runs the op's type inference, `InferTypeTopK` (`src/relax/op/tensor/sorting.cc:175`), which assumes the input has at least one dimension:

```cpp
int axis = attrs->axis;
if (axis < 0 && ndim > 0) {          // 0-D input: axis is left untouched
  axis += ndim;
}
...
ffi::Array<PrimExpr> out_shape = data_shape->values;
const auto* int_dim = out_shape[axis].as<IntImmObj>();   // line 199
```

For a rank-0 input `data_shape` is a `ShapeExpr` with **zero** values (so the `data_shape == nullptr` branch is not taken), and `out_shape[axis]` indexes an empty array:

```
IndexError: Index 0 out of bounds 0
```

(`seq_base.h:86`). The default `axis=-1` path fails the same way, with `Index -1 out of bounds 0`, because the `axis += ndim` normalization is explicitly skipped when `ndim == 0`.

`InferTypeTopK` needs a rank-0 case: the result shape is the empty shape (k is irrelevant for a single element) and both outputs carry the input's rank, exactly as the `data_shape == nullptr` branch already does for unknown shapes.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.topk(x, 1, 0)


x = torch.randn((), device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
IndexError: Index 0 out of bounds 0
```

- Fails: `torch.topk` on a 0-D tensor, with `dim=0` (`Index 0`) and with the default `dim=-1` (`Index -1`).
- Passes: `torch.topk` on a 1-D tensor along `dim=0`.

Expected: the 0-D `topk` imports and compiles (or, if unsupported, is rejected with a proper diagnostic instead of an out-of-bounds index).

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
