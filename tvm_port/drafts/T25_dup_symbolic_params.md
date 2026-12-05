# [Relax][FuseTIR] `RemoveUnusedParameters` promotes a scalar parameter again as a shape parameter, so the fused TIR function defines the same symbolic var twice

### 🐛 Describe the bug

The program below reduces a dynamic 2-D tensor to 1-D and then applies an elementwise op whose
scalar operand is built from a runtime extent (`a.shape[0] + 1`). Fusion puts the two operations
into one primitive relax function whose parameters are

```
def fused_add_floor_mod(lv: R.Tensor((s52 * s20,), "int64"), s97: int64,
                        tir_vars: R.Shape([s20, s52])):
```

`s97` is a scalar parameter (the runtime extent), and `tir_vars` exists because the tensor
dimension `s52 * s20` is a compound expression rather than a plain variable.

`FuseTIR()` is a `Sequential` (`src/relax/transform/fuse_tir.cc:1166-1175`) and its first
transformation is `RemoveUnusedParameters()`. `tir_vars` is not a free variable of the body, so it
is dropped; the pass then re-promotes every symbolic variable it believes is still needed
(`src/relax/transform/remove_unused_parameters.cc:85-110`). "Already defined" is computed with
`DefinableTIRVarsInType` over the remaining parameter *types* (`:90-94`), and "still needed" with
`FreeSymbolicVars(func->body)` over the body alone (`:98`). Neither treats a **scalar (PrimType)
parameter** as defining its own symbolic variable: `DefinableTIRVarsInType` only extracts plain
tensor dimensions, and `SymbolicVarCollector::VisitExpr_(VarObj)`
(`src/relax/analysis/type_analysis.cc:1431-1439`) reports a PrimType variable as free unless it was
visited as a definition — function parameters are never seeded. So `s97`, which is still a
parameter, is promoted a second time:

```
params = [lv, s97, param_s97: R.Shape([s97]), param_s20: R.Shape([s20]), param_s52: R.Shape([s52])]
```

(The promoted parameters come from an unordered set, so their order varies between runs.)

`FuseTIR` then builds the `s_tir` function. `CollectFunctionParams` pushes a PrimType parameter
as-is (`src/relax/transform/fuse_tir.cc:844-845`) and expands a ShapeType parameter into its values
(`:848-851`), so the same Var is appended twice; `ConstructFunc` builds the parameter array from
that list (`:885-893`). The function therefore binds `s97` twice, and the first DLight rule that
schedules it constructs a `Schedule`, whose well-formedness check defines every parameter once
(`src/s_tir/analysis/check_well_formed.cc:404-412`, message at `:332`) and aborts:

```
RuntimeError: ValueError: TIR is ill-formed, due to multiple nested definitions of variable s97. It was first defined at <root>.params[1], and was re-defined at <root>
```

```python
import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, b, a):
        flat = b.reshape(-1)
        return torch.remainder(flat + 1, a.shape[0] + 1)


b = torch.randint(0, 9, (4, 5), device="cuda", dtype=torch.int64)
a = torch.randint(1, 9, (7,), device="cuda", dtype=torch.int64)
ep = torch.export.export(M(), (b, a),
                         dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO}, {0: Dim.AUTO}),
                         strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
```

Output:

```
RuntimeError: ValueError: TIR is ill-formed, due to multiple nested definitions of variable s97. It was first defined at <root>.params[1], and was re-defined at <root>
```

- Fails: any fused group that combines a tensor parameter with a compound dynamic dimension and a
  scalar parameter that is used in the body. A second fusable operation is required — the
  `flat + 1` above. The number of duplicated parameters follows the number of scalar parameters of
  the group.
- Passes: the same program with static shapes; the same expression without the second fusable
  operation (`flat = b.reshape(-1)` followed by `torch.remainder(flat, a.shape[0] + 1)` only),
  because no primitive function is formed and the promotion never runs; programs whose dynamic
  extent appears as a plain tensor dimension, because no `tir_vars` parameter is created, so
  nothing is removed and the pass returns early (`remove_unused_parameters.cc:80-84`).

Expected: `RemoveUnusedParameters` should not promote a symbolic variable that is already a
parameter of the function. The pass should treat a PrimType parameter as defining its Var (for
example by seeding `FreeSymbolicVars` with `func->params`), or `FuseTIR` should not append a
symbolic variable that an earlier parameter already defines. As written, the two passes disagree
about what defines `s97`, and the resulting TIR function is ill-formed.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
