# [Relax][PyTorch frontend] `F.group_norm` without weight/bias fails: `Mismatched type on argument #2 ... Expected Array<ir.Expr> but got Array[index 1: None]`

### 🐛 Describe the bug

`torch.nn.functional.group_norm(x, num_groups)` makes the affine parameters optional (`weight=None`, `bias=None`), and export turns it into `aten.native_group_norm` with `None` in the weight/bias slots. `_native_group_norm` resolves them with a default of `None` (`exported_program_translator.py:268-269`):

```python
gamma = self.env.get(node.args[1], None) if len(node.args) > 1 else None
beta = self.env.get(node.args[2], None) if len(node.args) > 2 else None
```

and passes them straight to `relax.op.nn.group_norm`. The Python wrapper always builds a 3-argument call (`python/tvm/relax/op/nn/nn.py:2382`):

```python
return _Call("relax.nn.group_norm", [data, gamma, beta], attrs=...)
```

so the `ir.Call` constructor rejects the `None` entries:

```
TypeError: Mismatched type on argument #2 when calling:
`ir.Call(0: Optional<ir.Type>, 1: ir.Expr, 2: Array<ir.Expr>, 3: Optional<ir.Attrs>, 4: Array<ir.Type>, 5: ir.Location) -> ir.Call`.
Expected `Array<ir.Expr>` but got `Array[index 1: None]`
```

`relax.nn.group_norm` has `center` and `scale` attributes precisely to express the no-affine case, and the channel count is available (`node.args[4]` for `native_group_norm`, or the static extent of the input), so the importer can materialize `ones(C)` / `zeros(C)` constants and pass `center=gamma is not None, scale=beta is not None`. At minimum it should not build an ill-typed `Call`.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        # no weight / bias: F.group_norm(x, num_groups)
        return torch.nn.functional.group_norm(x, 1)


x = torch.randn(4, 1, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: Mismatched type on argument #2 when calling: `ir.Call(0: Optional<ir.Type>, 1: ir.Expr, 2: Array<ir.Expr>, 3: Optional<ir.Attrs>, 4: Array<ir.Type>, 5: ir.Location) -> ir.Call`. Expected `Array<ir.Expr>` but got `Array[index 1: None]`
```

- Fails: `F.group_norm(x, g)` with no affine parameters, any rank/dtype.
- Passes: `F.group_norm(x, g, weight, bias)` with both tensors supplied (they are ordinary inputs or parameters).

Expected: the module compiles; group norm without affine is normalization only.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
