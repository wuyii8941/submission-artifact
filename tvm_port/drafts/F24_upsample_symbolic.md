# [Relax][Torch frontend] `F.interpolate(..., scale_factor=...)` crashes on symbolic shapes: `_upsample_impl` reads `.value` from a shape `Var`

### 🐛 Describe the bug

`F.interpolate` with `scale_factor` (and no explicit `size`) computes its output size inside
the frontend from the *sample* shape of the input, by reading `.value` off every spatial
extent (`python/tvm/relax/frontend/torch/exported_program_translator.py:304-318`):

```python
if size is None:
    shape = self.shape_of(x)
    assert isinstance(shape, relax.ShapeExpr)
    if isinstance(scale_factor, tuple | list):
        ...
        size = tuple(
            int(shape[i].value * scale_factor[i - 2]) for i in range(2, len(shape))
        )
    else:
        size = tuple(int(shape[i].value * scale_factor) for i in range(2, len(shape)))
```

Under dynamic shapes `shape[i]` is a symbolic `Var`, and the import aborts with

```
AttributeError: 'Var' object has no attribute 'value'
```

before any Relax operator is built. `relax.op.image.resize2d` already accepts a symbolic
size: `SizeLike = PrimExprLike | tuple[PrimExprLike, ...]`
(`python/tvm/relax/op/image/image.py:32`), it wraps the tuple into a `ShapeExpr`, and
`InferTypeResize2D` copies `size_value->values` into the output shape
(`src/relax/op/image/resize.cc:215-221`), so a symbolic extent is a first-class output
shape. The frontend can therefore emit `tirx.floor(shape[i] * scale_factor)` (int64)
instead of forcing the constant through `.value`. A manually built
`relax.image.resize2d(x, size=(h * 2, w * 2))` on a symbolic `h`/`w` compiles, which
confirms the lowering path exists.

```python
import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)


x = torch.randn(2, 4, 12, 17, device="cuda")
dyn = ({d: torch.export.Dim.AUTO for d in range(4)},)
ep = torch.export.export(M(), (x,), dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
AttributeError: 'Var' object has no attribute 'value'
```

- Fails: `interpolate(..., scale_factor=2)` and `scale_factor=2.0`, any `mode`, whenever a
  spatial dimension of `x` is marked `Dim.AUTO`. The failure is in the importer, so no
  pass ever runs.
- Passes: the same module exported without dynamic shapes (`COMPILE_OK`), and
  `interpolate(..., size=(9, 23))` under the same dynamic shapes (`COMPILE_OK`), since the
  explicit-size path never reads `.value`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
