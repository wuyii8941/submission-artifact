# [Relax] `FuseOps` places a fused call above the shape binding that produces its symbolic argument, and `VMShapeLower` then fails

### 🐛 Describe the bug

An integer `.item()` that is used together with a constant tensor makes the Relax block reference its shape variable before the binding that computes it. `_item` (`base_fx_graph_translator.py:3154-3162`) imports an integer scalar as a shape value:

```python
scalar = self.block_builder.emit(relax.op.reshape(scalar, [1]))
shape_value = self.block_builder.emit(relax.op.tensor_to_shape(scalar))
dim = tirx.Var(f"{node.name}_dim", "int64")
self.block_builder.match_cast(shape_value, relax.ShapeType([dim]))
return dim
```

So the program below binds a constant tensor, then a shape variable, and adds them:

```
lv:  R.Tensor((11,), "int64") = R.full(...)                 # the constant
...
lv4: R.Shape(ndim=1)        = R.tensor_to_shape(...)
lv5: R.Shape([dim])         = R.match_cast(lv4, R.Shape([dim]))
lv6: R.Tensor((11,), "int64") = R.add(lv, dim)
```

`FuseOps` groups `full` + `add` into `fused_full_add(dim)` and emits the call at the position of the group's **tensor** binding — the constant `full` — even though the call also depends on `dim`, which is bound later:

```
lv  = R.call_tir(Module.fused_full_add, (_local_scalar_dense_dim,), ...)   # uses dim
lv1 = R.call_tir(Module.fused_full1_cast_reshape, [], ...)
lv4: R.Shape(ndim=1) = R.tensor_to_shape(lv1)
lv5: R.Shape([_local_scalar_dense_dim]) = R.match_cast(lv4, ...)           # produces dim
```

The symbolic operand is a `PrimExpr`, not a Relax value, so the dependency walk that orders the fused call does not see it. `VMShapeLower` then requires the variable's heap slot to have been computed (`src/relax/backend/vm/vm_shape_lower.cc:514`) and aborts:

```
RuntimeError: Check failed: (slot->value_computed) is false: PrimExpr _local_scalar_dense_dim in function Module.main has not been computed
```

The failure is order-dependent in a way that confirms the mechanism: if the `.item()` expression is evaluated before the constant tensor in the source, the `match_cast` precedes the constant's binding, the fused call lands after it, and the same program compiles. The fused call must be emitted after **all** of its operands, including shape/symbolic arguments — either by preserving the relative order of the bindings it replaces, or by extending the dependency analysis to `match_cast`-bound variables.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        t = torch.full((11,), 3, dtype=torch.int64)
        s = torch.full((), 1, dtype=torch.int32).item()
        return t + s


x = torch.ones(11, dtype=torch.int64, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: (slot->value_computed) is false: PrimExpr _local_scalar_dense_dim in function Module.main has not been computed
```

- Fails: a constant tensor plus an `.item()` scalar when the tensor is evaluated first (`t = full(...); s = full(()).item(); return t + s`).
- Passes: the same expression with the operands swapped (`s = full(()).item(); return full(...) + s`); an `.item()` scalar added to a runtime input (`x + s`); and the constant variant with a runtime-input scalar instead of `.item()`.

Expected: both orderings compile and produce the same result; a fused call never reads a shape variable before the binding that computes it.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
