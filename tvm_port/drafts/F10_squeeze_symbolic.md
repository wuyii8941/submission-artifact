# [Relax] `squeeze` with symbolic extents in `axis` drops them, collapsing dynamic tensors to the wrong rank

### 🐛 Describe the bug

`torch.export` decomposes `aten.squeeze.default` into `aten.squeeze.dims` with an explicit axis list, and when the input has symbolic dimensions that list contains **all** dimensions:

```python
class M(torch.nn.Module):
    def forward(self, x):
        return torch.reshape(torch.squeeze(x), [8, 20])

x = torch.randint(5, 30, (1, 160), device="cuda", dtype=torch.int32)
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO},),
                         strict=False).run_decompositions()
# %squeeze = call_function[target=torch.ops.aten.squeeze.dims](args = (%x, [0, 1]))
# squeeze meta (eager, hinted shapes): (160,)
```

ATen semantics for an explicit axis are "remove the axis only if its extent is 1, otherwise it is a no-op". Relax's type inference instead treats an **unknown** extent as removable (`src/relax/op/tensor/manipulate.cc:1430-1438`):

```cpp
for (int i = 0; i < static_cast<int>(axes.size()); ++i) {
  const auto* int_len = shape_value.value()[axes[i]].as<IntImmObj>();
  // If a dimension is not 1, silently skip it (no-op), matching PyTorch behavior.
  if ((int_len != nullptr && int_len->value == 1) || int_len == nullptr) {
    axis_removal_mask[axes[i]] = true;
  }
}
```

With a symbolic extent (`int_len == nullptr`) the dimension is removed, so for a `(s0, s1)` input `R.squeeze(x, axis=[0, 1])` is inferred as rank 0. That is wrong even for the traced input `(1, 160)`, where PyTorch produces rank 1:

```
ValueError: Reshape expects the new shape to be convertible from the old shape. However, the old shape is R.shape([]), with product T.int64(1), while the new shape is R.shape([8, 20]), with product T.int64(160)
```

The collapse is silent in the type system; it only surfaces later when a consumer relies on the rank or product (here `reshape`). Any graph built on a dynamic `squeeze` gets a wrong result type — and if no consumer checks, the module is built with an incorrect shape.

The same collapse breaks a following `permute_dims`. A dynamic `(s0, s1, 1, s2)`
tensor squeezed over the all-axis list `[0, 1, 2, 3]` (what `torch.export` emits
for `aten.squeeze.default`) is inferred as rank 0, and the next `permute` is
rejected at import:

```
ValueError: PermuteDims expects the number of input axes to equal the ndim of the input tensor. However, the tensor ndim is 0 while the given number of axes is 3
```

Both symptoms have the same cause: the symbolic axes are removed by the type
inference instead of being kept.

A symbolic extent must be kept: remove an axis only when it is statically known to be 1 (`int_len != nullptr && int_len->value == 1`). For the truly polymorphic case (axis extent unknown and not provably 1), the safest inference is the no-op (keep the dimension), which matches ATen for every runtime shape where the extent is not 1; if a data-dependent rank is unacceptable, the importer should reject the program with a clear diagnostic rather than invent a rank.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.reshape(torch.squeeze(x), [8, 20])


x = torch.randint(5, 30, (1, 160), device="cuda", dtype=torch.int32)
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: Reshape expects the new shape to be convertible from the old shape. However, the old shape is R.shape([]), with product T.int64(1), while the new shape is R.shape([8, 20]), with product T.int64(160)
```

- Fails: both dimensions dynamic (`Dim.AUTO` on each) — the symbolic axes are removed and the tensor collapses to rank 0.
- Passes: the same program with only `dim 0` dynamic (`dim 1` static at 160) and with fully static shapes, where the non-symbolic extent is preserved and the import returns `R.Tensor((8, 20), dtype="int32")`.

Expected: the import succeeds because the traced shapes are compatible; the `squeeze` result keeps a rank that agrees with ATen.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
