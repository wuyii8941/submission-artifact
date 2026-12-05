# [Relax][Torch frontend] `scalar_tensor` of a runtime scalar aborts with `value has to be scalar or Tensor`

### 🐛 Describe the bug

A scalar read out of a tensor at runtime (`.item()`) is exported as `aten.item.default` and
then used by scalar overloads such as `aten.xlogy.Scalar_Self`. The frontend's default
`run_decompositions()` rewrites that overload into the tensor form and introduces
`prims.scalar_tensor.default` over the runtime scalar:

```
aten._local_scalar_dense.default (x,)
aten.full.default ([], 1)
prims.scalar_tensor.default (_local_scalar_dense,)
aten.eq.Scalar (scalar_tensor, 0)
aten.log.default (full,)
aten.mul.Tensor (scalar_tensor, log)
aten.scalar_tensor.default (0,)
aten.where.self (eq, scalar_tensor_1, mul)
...
```

`_scalar_tensor` (`python/tvm/relax/frontend/torch/exported_program_translator.py:1396-1402`)
assumes its operand is a Python number and forwards it to `relax.const`:

```python
def _scalar_tensor(self, node: fx.Node) -> relax.Var:
    args = self.retrieve_args(node)
    scalar_value = args[0]
    dtype = self._convert_data_type(
        node.kwargs.get("dtype", torch.get_default_dtype()), self.env
    )
    return self.block_builder.emit(relax.const(scalar_value, dtype))
```

For the decomposed `prims.scalar_tensor` the operand is a 0-D Relax expression, and
`relax.const` accepts only Python numbers, numpy values, or a `tvm_tirx.runtime.Tensor`
(`python/tvm/relax/expr.py:550-580`), so it raises at `expr.py:578`:

```
ValueError: value has to be scalar or Tensor
```

Both `aten.scalar_tensor.default` and the `prims.` form resolve to this handler
(`exported_program_translator.py:1816`), so the decomposed node is the one that fails.
`scalar_tensor` of a runtime scalar is already a 0-D tensor in Relax, so the handler should
return that value (casting to the requested `dtype`) instead of calling `relax.const`; only
constant operands need a constant.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.xlogy(x.item(), torch.ones((), dtype=torch.float32))


x = torch.randn((), dtype=torch.float32, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: value has to be scalar or Tensor
```

- Fails: a runtime scalar (`.item()`) consumed by a scalar-position operator that
  decomposes through `scalar_tensor` (`xlogy` here); static or `Dim.AUTO` shapes behave
  the same, and `capture_scalar_outputs` makes no difference (`aten.item.default` is
  emitted as a `SymFloat` either way).
- Passes: the same expression with a literal scalar, `torch.xlogy(3.0, x)`, imports
  (`COMPILE_OK`), because its `scalar_tensor` operand is a constant.
- `run_ep_decomposition=False` avoids this crash but then reports
  `Unsupported function types ['xlogy.Scalar_Self']`, so the program has no working path.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
