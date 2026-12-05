# [Relax][PyTorch frontend] `_squeeze` crashes with `object of type 'NoneType' has no len()` when the input has no `ShapeExpr`

### 🐛 Describe the bug

Under symbolic shapes, a binary op between the input and a **constant tensor with a literal leading extent** comes back with a shape-less struct info — `R.Tensor(dtype="float32", ndim=2)` with no `ShapeExpr`. That alone is already a problem (the same graph without the squeeze dies later in `CodeGenVM`: `R.add(x, alloc, ty=R.Tensor(dtype="float32", ndim=2))` is never legalized), but the frontend turns it into an unrelated-looking crash first.

`_squeeze` validates the requested axes by taking `len()` of the input's shape (`base_fx_graph_translator.py:2631-2638`):

```python
if dim is not None:
    rank = len(self.shape_of(x))          # line 2632
```

`Node.shape_of` returns `None` when the struct info has no `ShapeExpr`, so `len(None)` raises. `torch.export` rewrites `torch.squeeze(x)` into `aten.squeeze.dims` with an explicit `[0, 1]` list (the rank is known at trace time), so `dim` is not `None` and the guard is always entered.

Two fixes are needed:

1. `_squeeze` (and every other `len(self.shape_of(x))` user) must treat an unknown shape as "cannot validate" instead of crashing — either skip the range check or report that the operator cannot be imported with a shape-less input. Two more sites are reachable from the same shape loss and crash the same way: `_embedding_impl` reads `weight.ty.shape.values[-1]` (`base_fx_graph_translator.py:1524`; `AttributeError: 'NoneType' object has no attribute 'values'` when the weight comes from `torch.minimum(x, torch.full((202, 5), ...))`) and `_batch_norm` reads `self.shape_of(x)[1]` (`exported_program_translator.py:138`; `TypeError: 'NoneType' object is not subscriptable` when the input comes from `torch.addmm(x, torch.full((16, 9), ...), torch.full((9, 5), ...))`).
2. The underlying shape loss should not happen for `x + const`: the binary-op type inference produces a `TensorStructInfo` without a shape when one operand has a symbolic shape and the other a static one. `full((1, 1))` (a scalar broadcast) is fine, `full((15, 1))` is not, which points at the broadcast/unification of the two extents.

The shape loss is not specific to the frontend, and it is what makes the
program uncompilable even after `_squeeze` is guarded:

- `InferBinaryBroadcastShape` returns `kUnknown` when it can prove neither
  equality nor a literal-1 broadcast for a pair of extents
  (`src/relax/op/op_common.cc:147`), and `InferTypeBroadcast` then falls back
  to `TensorType(output_dtype, output_ndim, vdevice)`
  (`src/relax/op/tensor/binary.cc:126`). `torch.maximum(torch.full((1, 30), v,
  float32), x_fp16)` with `x` fully dynamic imports as
  `R.maximum(lv, x, ty=R.Tensor(dtype="float32", ndim=2))`, and the following
  `F.silu` aborts in `emit_te` with
  `AssertionError: emit_te now only supports Tensor that has ShapeExpr shape`.
- `concat` loses the shape the same way: with
  `torch.cat([torch.full((5, 1, 2), v, float16), x], dim=2)` and dynamic `x`,
  `CheckConcatOutputShape` cannot prove `5 == s0`, so `InferTypeConcat` takes
  the `shape_unknown || !output_shape.has_value()` fallback
  (`src/relax/op/tensor/manipulate.cc:474-485`) and emits
  `R.Tensor(dtype="float16", ndim=3)`. The `R.concat` call is then refused by
  `CodeGenVM` (`cannot emit this Relax operator directly`), and feeding the
  result to `torch.gather` aborts with the same
  `AssertionError: emit_te ... ShapeExpr shape`
  (`legalize_ops/manipulate.py:188-189` → `python/tvm/relax/utils.py:235`).

Conversely, every case where the extent can be proved keeps its `ShapeExpr`
and compiles: `x + x` (same symbol on both sides), `x + y` (both symbolic),
`x + 1.5`, `full((1, 1))`, and a literal `1` against a symbol. Each program
above is only valid at the sample extent (a literal extent fixed by a constant
cannot vary with a free symbol), so the expected outcome is an explicit
"cannot infer the broadcast/concat shape" diagnostic on the op that cannot be
typed, not a shape-less tensor whose first downstream consumer dies with an
internal assertion.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.squeeze(x + torch.full((15, 1), 1.0))


x = torch.randn(15, 1)   # CPU tensors: no CUDA constant is involved
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: object of type 'NoneType' has no len()
```

- Fails: `squeeze` (or any rank-checking op) applied to a binary op between a symbolic-shape input and a constant tensor with a matching non-trivial extent (`torch.full((15, 1), ...)`, `torch.ones(15, 1)`), or between two tensors whose extents cannot be unified.
- Passes: the same expression without the constant tensor (`x + 3`, `x * 2.0`), and a constant with a broadcastable extent (`torch.full((1, 1), ...)`).

Expected: the import either validates the axes correctly against the symbolic shape, or fails with a clear "input has no shape" message; it should not pass through `len(None)`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
