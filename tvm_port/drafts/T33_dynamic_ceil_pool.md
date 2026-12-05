# [Relax][VM] `max_pool2d` with `ceil_mode=True` on symbolic extents aborts in `VMShapeLower` because its output shape holds a conditional

### 🐛 Describe the bug

PyTorch's pooling accepts `ceil_mode=True`, which rounds the output size up and then
corrects the case where the last window would start inside the padding. `torch.export`
keeps that as the aten op, and the Torch frontend emits `relax.nn.max_pool2d`
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:1635-1672`). The output size
is computed by `InferTypePool2D` (`src/relax/op/nn/pooling.cc:371`, registered for
`relax.nn.max_pool2d` at `:475`); with `ceil_mode` it stores the correction itself in the
returned shape (`:414-421`):

```cpp
PrimExpr invalid_last_h = (raw_out_h - 1) * stride >= input_h + padding;
PrimExpr invalid_last_w = (raw_out_w - 1) * stride >= input_w + padding;
out_NCHW_shape.push_back(analyzer->Simplify(if_then_else(invalid_last_h, raw_out_h - 1, raw_out_h)));
out_NCHW_shape.push_back(analyzer->Simplify(if_then_else(invalid_last_w, raw_out_w - 1, raw_out_w)));
```

When a spatial extent is symbolic, the simplifier turns the correction into `ceildiv`
written with a conditional, and the conditional ends up inside the tensor type's shape:

```
R.Tensor((s77, s27, T.if_then_else(s53 % T.int64(3) == T.int64(0), s53 // T.int64(3), s53 // T.int64(3) + T.int64(1)), ...))
```

`VMShapeLower` cannot compile that shape: its slot collector rejects any call that
`IsRelaxOwnedCall` classifies as Relax-owned (`src/relax/backend/vm/vm_shape_lower.cc:88-97`,
check at `:168-170`):

```
ValueError: Check failed: (!IsRelaxOwnedCall(call)) is false: VM shape expressions cannot compile a Relax-owned Call: T.if_then_else(...)
```

With static extents the same conditional folds to an integer constant in
`analyzer->Simplify`, so the failure is specific to symbolic shapes.

```python
import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.max_pool2d(x, 2, 3, 0, 1, ceil_mode=True)


x = torch.randn(2, 3, 9, 11, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: Check failed: (!IsRelaxOwnedCall(call)) is false: VM shape expressions cannot compile a Relax-owned Call: T.if_then_else(s53 % T.int64(3) == T.int64(0), s53 // T.int64(3), s53 // T.int64(3) + T.int64(1))
```

- Fails: `ceil_mode=True` with any symbolic spatial extent — `H`, `W`, or both (the batch
  and channel extents need not be dynamic).
- Passes: the same pooling with `ceil_mode=False`; the same call with static shapes; the
  default pooling form. The same `if_then_else` construction exists in `InferTypePool1D`
  (`:275-283`) and `InferTypePool3D` (`:592-596`), so the same failure applies to
  `max_pool1d`/`max_pool3d`; for some kernel/stride/padding combinations the simplifier can
  prove the correction impossible (e.g. `avg_pool2d(x, 3, 2, 1, ceil_mode=True)`), and those
  compile.

Expected: an output size that depends on runtime extents must be computable at run time.
Either the ceil-mode correction should be built in a form the VM shape slots can lower (a
floordiv/select form without a Relax-owned call node), or `VMShapeLower` should lower such
scalar calls instead of aborting.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
