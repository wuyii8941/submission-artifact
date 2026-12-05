# [DLight] `Matmul` schedule aborts with `Check failed: (!info.dom.IsNothing())` when the row or batch extent is zero

### 🐛 Describe the bug

PyTorch matmul accepts empty matrices: `torch.matmul(a, b)` with `a` of shape `(0, 2)` returns an empty `(0, 10)` tensor, and the same holds for a zero-length batch dimension. TVM imports the operator as `relax.matmul`; the CUDA pipeline legalizes it and then runs `dl.ApplyDefaultSchedule(dl.gpu.Matmul(), dl.gpu.GEMV(), ...)` (`python/tvm/relax/backend/cuda/pipeline.py:44-52`). `Matmul.apply` (`python/tvm/s_tir/dlight/gpu/matmul.py:527`) tiles the reindexed loops and moves the result/cache-read blocks with

```python
sch.reverse_compute_at(l2g, tx, preserve_unit_loops=True)   # matmul.py:630
sch.compute_at(block, ko, preserve_unit_loops=True)         # matmul.py:640
```

When the row (or batch) loop has extent zero, the moved block's iteration domain is empty. `CalculateBlockVarDomain` (`src/s_tir/schedule/primitive/compute_at.cc:639`) then aborts on

```cpp
TVM_FFI_ICHECK(!info.dom.IsNothing());   // compute_at.cc:683
```

`ApplyDefaultSchedule`'s rule loop only advances to the next rule when `apply` returns `None` (`python/tvm/s_tir/dlight/base/transform.py:99-110`); `Matmul.apply` has no zero-extent guard, so the assertion escapes instead of letting `dl.gpu.Fallback()` schedule the empty block.

The condition is specifically an empty *iteration* space: a zero-K matmul `(2, 0) @ (0, 10)` compiles, and a zero-N matmul `(2, 2) @ (2, 0)` fails earlier in an unrelated integer constant-fold bug (`Check failed: pb->value != 0 : Divide by zero`, same mechanism as the separately reported divide-by-zero fold).

Expected: an empty matmul compiles (its result is empty), or `Matmul.apply` declines the function (returns `None`) when a row/batch extent is zero, so the fallback schedule handles it.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


a = torch.randn(0, 2, dtype=torch.float32, device="cuda")
b = torch.randn(2, 10, dtype=torch.float32, device="cuda")
ep = torch.export.export(M(), (a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: (!info.dom.IsNothing()) is false:
```

- Fails: zero rows (`(0, 2) @ (2, 10)`) and zero batch (`(0, 2, 2) @ (0, 2, 10)`), with static or `Dim.AUTO` shapes.
- Passes: `(2, 2) @ (2, 10)`, `(1, 2, 2) @ (1, 2, 10)`, and zero K (`(2, 0) @ (0, 10)`).
- With the other DLight rules alone, the same module schedules `Matmul` → `FAIL`, `GEMV`/`Reduction`/`GeneralReduction`/`Fallback` → `OK`, confirming `Matmul` as the failing rule.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
