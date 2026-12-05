# [Relax][Scan] `cumsum` / `cumprod` on a 0-D tensor raise `IndexError` in the sort/scan dispatcher and in topi

### 🐛 Describe the bug

PyTorch accepts a scan over a 0-D tensor: `torch.cumsum(torch.tensor(3.0), dim=0)` returns
`tensor(3.)`, and `dim=-1` and `torch.cumprod` behave the same way (the scan of a single
element is the element). The Torch frontend imports the program as `R.cumsum` on a rank-0
`R.Tensor(())`, and `tvm.compile` aborts with `IndexError` before any kernel is built.
Neither the dispatcher nor topi is prepared for rank 0:

- For `dim=-1`, `SortScanDispatcher.visit_call_` normalizes the axis against
  `len(shape)` (`python/tvm/relax/backend/dispatch_sort_scan.py:159-161`), which leaves
  the axis at `-1` for a rank-0 input, and the kernel-shape construction then indexes
  `shape[-1]` (`:181`) → `IndexError: ShapeExpr index out of range`.
- For `dim=0`, the dispatcher forwards the axis unchanged to
  `builder_.call_te(topi.gpu.cumsum, ..., axis, ...)` (`dispatch_sort_scan.py:230`).
  `topi.gpu.scan.exclusive_scan` computes `ndim = len(data.shape)` = 0
  (`python/tvm/topi/gpu/scan.py:669`) and, because `axis != ndim - 1`, calls
  `swap(list(range(ndim)), axis)` (`scan.py:676`), where `swap`
  (`python/tvm/topi/utils.py:533-535`) evaluates `[arr[-1]]` on the empty list →
  `IndexError: list index out of range`.

Expected: a scan over a rank-0 tensor is the identity, so it should lower to the input
tensor itself (`R.cumsum(x, axis=0)` on `R.Tensor(())` → `x`), or at minimum be rejected
with an explicit "scan requires rank >= 1" diagnostic when the operator is typed, rather
than reaching the TE builder and raising a bare `IndexError`.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.cumsum(x, dim=0)


x = torch.tensor(3.0, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
IndexError: list index out of range
```

- Fails: 0-D `cumsum` with `dim=0` (dies in `topi.utils.swap`) and with `dim=-1` (dies in
  the dispatcher's shape indexing); 0-D `cumprod` with `dim=0` fails the same way.
- Passes: `cumsum` on 1-D (`dim=0`), 2-D (`dim=0`, `dim=1`) and 3-D (`dim=1`) inputs.
- The same module with the 0-D tensor replaced by a 1-element 1-D tensor compiles.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
