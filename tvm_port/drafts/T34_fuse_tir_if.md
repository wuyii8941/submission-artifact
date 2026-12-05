# [Relax][FuseTIR] a dynamic `narrow` whose begin is a conditional aborts fusion: "Only call_tir and call_tir_inplace are supported in primitive function"

### 🐛 Describe the bug

`torch.narrow` accepts a runtime start index, and `torch.export` lowers it to
`aten.slice` with a clamped begin: when the begin can be negative, the graph computes it
with a conditional (for the program below the begin is `n - k` with `k = (n + 1) // 2`, so
the graph carries `if_then_else(begin < 0, begin + n, begin)`).

After the Torch frontend and legalization, `FuseTIR` groups the elementwise producers and
builds a primitive function whose slice index contains that conditional. The pass's
`RelaxToTIRVarMapCollector::VisitExpr_(const CallObj*)`
(`src/relax/transform/fuse_tir.cc:354`) requires every call it meets inside the primitive
function to be `call_tir` or `call_tir_inplace`, and aborts on the scalar conditional:

```
RuntimeError: Check failed: (call->op.same_as(call_tir_op_) || call->op.same_as(call_tir_inplace_op_)) is false: Only call_tir and call_tir_inplace are supported in primitive function, but got: T.if_then_else(...)
```

The conditional is a pure scalar expression (it indexes the input tensor); it is not an
unlowered Relax function call. The program is legal under dynamic shapes, and the same
graph with static shapes compiles.

```python
import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        n = x.shape[0]
        k = (n + 1) // 2
        a = x.narrow(0, 0, k)
        b = x.narrow(0, n - k, k)
        return (a * 2.0, torch.tanh(b) + 1.0)


x = torch.randn(9, 12, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: (call->op.same_as(call_tir_op_) || call->op.same_as(call_tir_inplace_op_)) is false: Only call_tir and call_tir_inplace are supported in primitive function, but got: T.if_then_else(s77 - (s77 + T.int64(1)) // T.int64(2) < T.int64(0), s77 * T.int64(2) - (s77 + T.int64(1)) // T.int64(2), s77 - (s77 + T.int64(1)) // T.int64(2))
```

- Fails: the dynamic two-output program above. The conditional must reach a *fused*
  primitive function: returning the two narrow results directly (no elementwise consumer)
  compiles, and a single-output dynamic `narrow` compiles.
- Passes: static shapes; one dynamic `narrow`; two dynamic `narrow`s whose results are
  returned without a fused elementwise consumer.

Expected: `FuseTIR` should accept scalar `if_then_else` expressions in a primitive
function (they are lowered as part of the indices), or decline to fuse groups whose
arguments contain such calls. Only unlowered calls to Relax *functions* should abort the
pass.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
