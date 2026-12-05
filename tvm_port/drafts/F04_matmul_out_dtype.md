# [Relax][PyTorch frontend] `aten.matmul` is imported with `out_dtype="float32"`, silently downcasting float64/float16 inputs

### 🐛 Describe the bug

`matmul.default` and `mm.default` are mapped to a partially-applied Relax matmul with a hardcoded `out_dtype` (`exported_program_translator.py:1873-1877`):

```python
"matmul.default": self._binary_op(
    partial(relax.op.linear_algebra.matmul, out_dtype="float32"), operator.matmul
),
"mm.default": self._binary_op(
    partial(relax.op.linear_algebra.matmul, out_dtype="float32"), operator.matmul
),
```

Every matrix multiply is therefore imported as a float32 op, whatever the input dtype is. For a float64 module the imported function declares and returns float32:

```
def main(a: R.Tensor((2, 3), dtype="float64"), b: R.Tensor((3, 4), dtype="float64"))
    -> T.Tuple(R.Tensor((2, 4), dtype="float32")):
    lv: R.Tensor((2, 4), dtype="float32") = R.matmul(a, b, out_dtype="float32", ...)
```

That is a silent precision loss on its own (float16 and bfloat16 are promoted the same way), and it also breaks any graph that mixes the matmul result with a constant of the original dtype: `to(torch.float64)` around the matmul is a no-op at trace time and is eliminated, so the constant stays float64 while the imported matmul is float32. `layer_norm` then rejects the operands:

```
TypeError: ... name="relax.nn.layer_norm" ... requires all the input tensors to have the same dtype.
However, the gamma has dtype T.float64 which is other than the input data's dtype T.float32
```

The `out_dtype` should follow the input dtypes (`None` keeps them) instead of being forced; the special case exists for fp16 accumulation, which should be expressed explicitly (e.g. only when both operands are fp16 and the target wants fp32 accumulation).

```python
import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


a = torch.randn(2, 3, dtype=torch.float64, device="cuda")
b = torch.randn(3, 21, dtype=torch.float64, device="cuda")
ep = torch.export.export(M(), (a, b), strict=False)
print("imported return type:", from_exported_program(ep)["main"].ret_ty)


class N(torch.nn.Module):
    def forward(self, a, b):
        m = torch.matmul(a, b)
        return F.layer_norm(m, (21,), torch.full((21,), 1.0, dtype=torch.float64, device="cuda"))


ep2 = torch.export.export(N(), (a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep2), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
```

Output:

```
imported return type: T.Tuple(R.Tensor((2, 21), dtype="float32"))
TypeError: ir.Op(loc=UnknownLoc(), ty=T.Missing(), index=916, name="relax.nn.layer_norm", doc="", args_info=(ir.ArgumentInfo(name="data", doc="Input to which layer_norm will be applied."), ir.ArgumentInfo(name="gamma", doc="The gamma scale factor."), ir.ArgumentInfo(name="beta", doc="The beta offset factor.")), attrs_type_key="relax.attrs.LayerNormAttrs", ty_args_info=(), var_args_info=None, var_ty_args_info=None) requires all the input tensors to have the same dtype. However, the gamma has dtype T.float64 which is other than the input data's dtype T.float32
```

- Fails: float64 `matmul`/`mm` (silently returns float32); float16/bfloat16 `matmul` (silently promoted to float32); a graph that combines the result with a constant of the original dtype (hard `TypeError`).
- Passes: float32 matmul, and an all-float32 `layer_norm(matmul(...))` graph (the `out_dtype` coincides with the inputs).

Expected: the imported matmul keeps the input dtype; fp16 accumulation is requested explicitly, never by default for every dtype.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
