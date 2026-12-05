# [Relax][PyTorch frontend] A dynamic dimension whose exported symbol folds to a constant is named after its value, emitting invalid CUDA (`int64_t 5`)

### 🐛 Describe the bug

With `torch.export`, a dimension marked `Dim.AUTO` that is also pinned by a literal elsewhere in the graph comes back as a `torch.SymInt` whose sympy expression is a **constant**:

```python
class M(torch.nn.Module):
    def forward(self, x):
        return x.reshape(5, 1)      # pins the dynamic dim to 5

ep = torch.export.export(M(), (torch.randn(5, device="cuda"),),
                         dynamic_shapes=({0: Dim.AUTO},), strict=False)
# placeholder meta shape: (SymInt(expr=5),)   range_constraints: {}
```

`create_input_vars` turns *every* `torch.SymInt` into a fresh symbolic TIR variable named after the symbol (`exported_program_translator.py:2205-2215`), and `_process_derived_symbol` returns `str(symbol)` for anything that is not a `sympy.Symbol`/`Add`/`Mul` (`:2108-2111`). A `sympy.Integer(5)` therefore becomes

```
_5 = T.dynamic("5", dtype="int64")          # R.Tensor((_5,), dtype="float32")
```

The dimension is genuinely static — it should have become the literal `5` — but it is carried as a dynamic extent, so the generated TIR function takes it as a scalar kernel argument and CUDA codegen prints its name verbatim into the signature:

```
extern "C" __global__ void __launch_bounds__(1024) reshape_kernel(
    float* __restrict__ T_reshape_ptr, float* __restrict__ x_ptr, int64_t 5);
```

NVRTC then rejects the file with `expected a ")"` pointing at the parameter list, and the whole module fails to compile. Two independent problems meet here:

1. `create_input_vars` should treat a constant-valued `SymInt` as a static extent (`relax_shape.append(int(symbol))`), not as a dynamic variable. This also removes a spurious kernel parameter and its host-side binding.
2. Even for genuine symbols, the name must be a valid C identifier; the codegen path uses `Var.name` verbatim, so any symbol name that is not an identifier (torch auto-names are usually `sNN`, but nothing guarantees it) produces uncompilable CUDA.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return x.reshape(5, 1)


x = torch.randn(5, device="cuda")
# Dim.AUTO on the one dimension; the literal reshape size pins the symbol to 5
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: NVRTC compilation failed:
tvm_kernels.cu(80): error: expected a ")"
  extern "C" __global__ void __launch_bounds__(1024) reshape_kernel(float* __restrict__ T_reshape_ptr, float* __restrict__ x_ptr, int64_t 5);
```

- Fails: `Dim.AUTO` plus any literal that pins the dimension (`x.reshape(5, 1)`, `reshape(5, ...)`, a view with a concrete size) — the import succeeds and the failure appears only at CUDA compile time.
- Passes: the same graph with a static input shape, and a dynamic input reshaped with `-1` (`x.reshape(-1, 1)`), where the symbol keeps its `sNN` name and no constant-named parameter appears.

Expected: the module compiles; a constant extent is a literal, and a symbolic extent never becomes an invalid identifier.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
