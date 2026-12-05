# [Relax] `relax.cat` with a zero-length operand yields a fused PrimFunc with no kernel scope and fails `VerifyMemory`

### 🐛 Describe the bug

Concatenating a tensor with an empty tensor is a legitimate PyTorch idiom (`torch.cat([x, torch.zeros(0)]...)`, building optional parts of a sequence), and the frontend imports it as `R.concat(x, lv)` where `lv` is a zero-length `R.full`. Legalization and fusion then produce a PrimFunc whose body is straight-line host-style code with **no `T.Kernel` scope**:

```python
@Ts.function
def fused_concatenate(x: T.Tensor((1,), T.float32),
                      T_concat_intermediate: T.Tensor((1,), T.float32)):
    T_concat_intermediate = T.alloc_tensor(ty_args=[T.Tensor((1,), T.float32)])
    x_1 = T.decl_tensor(x.data, ty_args=[T.Tensor((1,), T.float32)])
    T_concat_intermediate_1 = T.decl_tensor(...)
    T_concat_intermediate[0] = x_1[0]                  # plain store, no thread binding
```

Because the concatenated extent collapses to 1 and one input has extent 0, the `cat` TE schedule degenerates to a serial copy instead of a thread-bound kernel, and `FuseTIR` keeps that shape. `tirx.VerifyMemory` (`src/tirx/analysis/verify_memory.cc:248`) then refuses to lower it:

```
Memory verification failed with the following errors:
    Variable `T_concat_intermediate` refers to GPU memory, but is accessed outside a GPU kernel scope.
    Variable `x` refers to GPU memory, but is accessed outside a GPU kernel scope.
  Did you forget to bind?
```

The concatenate TE should skip zero-extent operands when building the copy loop (so the remaining schedule still gets its thread bindings), and the fusion/`SplitHostDevice` path should never emit a device PrimFunc without a kernel scope for a tensor-to-tensor op.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.cat([x, torch.zeros(0, device="cuda")], 0)


x = torch.randn(1, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Memory verification failed with the following errors:
    Variable `T_concat_intermediate` refers to GPU memory, but is accessed outside a GPU kernel scope.
```

- Fails: `relax.cat` with any zero-extent operand (a literal empty tensor, `x[:0]`, an empty constant), static or dynamic shapes.
- Passes: the same graph with all operands non-empty (`torch.cat([x, torch.ones(3, device="cuda")], 0)`), which compiles.

Expected: an empty operand contributes nothing and the concatenation still lowers to a normal kernel.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
