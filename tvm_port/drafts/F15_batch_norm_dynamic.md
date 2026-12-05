# [Relax][PyTorch frontend] Dynamic-shape `batch_norm` fails: `int() argument must be ... not 'Var'`

### 🐛 Describe the bug

`_batch_norm` derives the channel count by converting the channel dimension of the input's shape to a Python int (`exported_program_translator.py:138`):

```python
x = self.env[node.args[0]]
channel = int(self.shape_of(x)[1])
```

With a `Dim.AUTO` on the channel axis, `self.shape_of(x)` is a symbolic `ShapeExpr` whose element 1 is a `tir.Var`, so `int()` raises:

```
TypeError: int() argument must be a string, a bytes-like object or a real number, not 'Var'
```

The channel count is *statically known from the parameters* even when the input's dimension is marked dynamic: `weight`, `bias`, `running_mean` and `running_var` all have shape `[C]`, and the FX node for `native_batch_norm` even carries `C` as a constant argument (`node.args[4]`). The same `int(self.shape_of(x)[1])` pattern is used at `exported_program_translator.py:196` (`_batch_norm_legit_functional`), `:214` (`_batch_norm_legit_no_stats`) and `:1408`, and in `fx_translator.py:315`, so all of them fail the same way; the fix should take the channel from the static metadata (parameter shape / constant argument) and only fall back to the shape when it is genuinely static.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, mean, var, weight, bias):
        return torch.nn.functional.batch_norm(x, mean, var, weight, bias, training=False)


x = torch.randn(10, 17, device="cuda")
args = (x, torch.randn(17, device="cuda"), torch.rand(17, device="cuda") + 1,
        torch.randn(17, device="cuda"), torch.randn(17, device="cuda"))
dyn = ({0: Dim.AUTO, 1: Dim.AUTO}, None, None, None, None)
ep = torch.export.export(M(), args, dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: int() argument must be a string, a bytes-like object or a real number, not 'Var'
```

- Fails: `batch_norm` with a dynamic channel axis (also with the batch axis only dynamic when the export keeps the channel as a `Var`).
- Passes: fully static shapes (`batch_norm` compiles normally).

Expected: the module compiles with the channel count taken from the static parameter shapes.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
