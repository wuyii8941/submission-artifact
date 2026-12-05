# [Relax][Torch] `conv2d` with `groups=x.shape[1]` crashes at import because `relax.op.conv2d` evaluates a symbolic `groups` in a Python `if`

### 🐛 Describe the bug

With dynamic shapes, `groups=x.shape[1]` is exported as a symbolic size node that is passed straight into `aten.conv2d`:

```
%sym_size_int_2 = call_function[target=aten.sym_size.int](args = (%x, 1), kwargs = {})
%conv2d = call_function[target=aten.conv2d.default](args = (%x, %wd, None, [1, 1], [1, 1], [1, 1], %sym_size_int_2), kwargs = {})
```

The frontend translates `aten.sym_size.int` with `_sym_size_int` (`base_fx_graph_translator.py:3167-3180`), which returns the symbolic extent itself when it has no `.value`:

```python
shape_dim = shape[dim]
if hasattr(shape_dim, "value"):
    return self.block_builder.emit(relax.const(shape_dim.value, dtype="int32"))
return shape_dim
```

`_conv2d_impl` then forwards that expression as `groups` to `relax.op.conv2d`, whose Python wrapper runs a numeric validation on it (`python/tvm/relax/op/nn/nn.py:253`):

```python
if groups <= 0:
    raise RuntimeError("The number of groups must be positive")
```

For a symbolic `groups`, `groups <= 0` builds a `PrimExpr`, Python's `if` calls its `__bool__`, and the import aborts with

```
ValueError: Cannot use and / or / not operator to Expr, hint: use tvm_tirx.ir.prim.all / tvm_tirx.ir.prim.any, if it is None checking, use node is not None
```

A symbolic group count cannot be represented at all: `Conv2DAttrs.groups` is a plain `int` (`include/tvm/relax/op/nn.h:52`), so the correct behavior is either to resolve the value while importing (the group count is determined by the static weight shape in the common depthwise pattern) or to reject it with an explicit diagnostic, not to fail inside a boolean context in the op-construction helper.

```python
import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, w):
        return F.conv2d(x, w, None, stride=1, padding=1, groups=x.shape[1])


x = torch.randn(2, 8, 24, 24, device="cuda")
w = torch.randn(8, 1, 3, 3, device="cuda")
dyn = ({d: torch.export.Dim.AUTO for d in range(4)}, {})
ep = torch.export.export(M(), (x, w), dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: Cannot use and / or / not operator to Expr, hint: use tvm_tirx.ir.prim.all / tvm_tirx.ir.prim.any, if it is None checking, use node is not None
```

- Fails: `groups=x.shape[1]` with any dimension of `x` marked `Dim.AUTO`.
- Passes: the same module exported without dynamic shapes (the size is then a constant, `COMPILE_OK`).
- Control: `groups=8` with the same dynamic shapes imports successfully; it then hits an unrelated undefined-symbol CUDA codegen failure (`identifier "s53" is undefined`) that is tracked separately.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
