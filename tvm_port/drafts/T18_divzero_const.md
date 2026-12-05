# [TIR] Constant folding aborts compilation on a zero divisor instead of declining to fold

### 🐛 Describe the bug

`TryConstFold<prim::Div>` (`include/tvm/ir/prim/const_fold.h`, `Div` specialization) folds a division whenever one operand is known constant. When only the denominator is constant, it asserts that the constant is non-zero instead of leaving the expression alone:

```cpp
if (pb) {
  if (pb->value == 1) return a;
  TVM_FFI_ICHECK_NE(pb->value, 0) << "Divide by zero";   // line 253
}
if (fa && fb) {
  TVM_FFI_ICHECK_NE(fb->value, 0) << "Divide by zero";   // line 256
  ...
}
```

A float division by a constant zero is a perfectly valid IEEE-754 program: PyTorch evaluates `torch.div(x, torch.zeros(()))` to `+inf`/`-inf`/`NaN`, and it is common for a divisor to be built as an expression that folds to zero, e.g. `torch.full((), 1, dtype) - torch.full((), 1, dtype)`. Folding has two valid outcomes here — leave the `Div` in place so the backend produces the same result as the source program, or reject the program with a user-facing diagnostic. An `ICHECK` inside the constant folder is neither: it turns an ordinary imported graph into a hard internal failure during `tvm.compile`, before any lowering decision is made.

The same construct with an integer denominator reaches the same check (`pb` at line 253) through `1 - 1` folding to `0`:

```
RuntimeError: Check failed: pb->value != 0 (0 vs. 0) : Divide by zero
```

The fix is to `return std::nullopt` when the constant divisor is zero, exactly as the folder already does for other non-foldable cases, so that the division survives to code generation. The sibling folds (`Mod`, `FloorDiv`, `FloatMod`, …) contain the same `ICHECK`s at lines 243-337 and have the same behavior.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.div(x, torch.zeros((), dtype=torch.float32, device="cuda"))


x = torch.ones((), dtype=torch.float32, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: fb->value != 0 (0 vs. 0) : Divide by zero
```

- Fails: float32 `torch.div(x, <constant 0.0>)` (a valid program, expected `inf`); int16 `torch.div(x, torch.full((), 1) - torch.full((), 1))` (`pb` at line 253).
- Passes: the same graph with a non-zero constant divisor (`torch.ones(())`, `2 - 1`), and the same graph with the divisor passed as a tensor input (`torch.div(x, y)`, `y = 0.0` at runtime), which is not folded.

Expected: constant folding declines to fold a zero divisor and compilation succeeds; the zero divisor is either left for the runtime or reported as a proper user error, never as an internal `Check failed`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
