# [Relax][topi] `gather` aborts compilation when the index tensor is empty along the gather axis

### 🐛 Describe the bug

Gathering with an empty index tensor is valid in PyTorch — `torch.gather(x, 0, idx)` with `idx` of shape `(0, 2)` returns an empty `(0, 2)` tensor. TVM imports this as `relax.gather_elements`, whose legalization calls `topi.gather` (`python/tvm/relax/transform/legalize_ops/manipulate.py:187-189`):

```python
@register_legalize("relax.gather_elements")
def _gather_elements(bb: BlockBuilder, call: Call) -> Expr:
    ...
    return bb.call_te(topi.gather, call.args[0], int(call.attrs.axis), call.args[1])
```

`topi.gather` then contains an unconditional lower bound on the index extent (`include/tvm/topi/transform.h:1526-1533`):

```cpp
if (indices->shape[axis].as<IntImmObj>()) {
  size_t indices_dim_i = static_cast<size_t>(GetConstInt(indices->shape[axis]));
  TVM_FFI_ICHECK_GE(indices_dim_i, 1);
}
```

so any constant zero-length index axis aborts compilation with

```
RuntimeError: Check failed: indices_dim_i >= 1 (0 vs. 1) :
```

The check has no purpose for this case: the output shape is `indices->shape`, i.e. `(0, 2)`, and the `compute` body is never evaluated, so the gather is well defined and produces exactly what eager PyTorch produces. Zero-length axes are common in generated/traced models (empty selections, `torch.remainder` over an empty index tensor, as in the original program below). The assertion should be removed, or relaxed to accept an empty index axis.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, idx):
        return torch.gather(x, 0, idx)


x = torch.ones((2, 2), dtype=torch.int8, device="cuda")
idx = torch.zeros((0, 2), dtype=torch.int64, device="cuda")
ep = torch.export.export(M(), (x, idx), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: indices_dim_i >= 1 (0 vs. 1) :
```

- Fails: `gather` with a zero-length index axis, static or with `Dim.AUTO` on either tensor.
- Passes: the same program with one element along that axis (`idx` of shape `(1, 2)`).

The original failing program builds the empty index tensor with `torch.remainder(torch.full((0, 2), 1, dtype=torch.int64), x.size(0))`, so the empty gather also appears through data-dependent index generation.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
