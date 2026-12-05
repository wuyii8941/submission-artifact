# [Relax/topi] `sign` builds a `-1` literal in the input dtype, which bool and unsigned integer inputs reject

### 🐛 Describe the bug

PyTorch defines `torch.sign` for every dtype it accepts: on a bool tensor it is the identity
(`True → True`, `False → False`), and on an unsigned integer tensor it returns `0` or `1` in
the same dtype (`torch.sign(torch.tensor([0, 3, 7], dtype=torch.uint8))` → `[0, 1, 1]`).
Relax legalizes `relax.sign` to `topi.sign`
(`python/tvm/relax/transform/legalize_ops/unary.py:51`), and `topi::sign`
(`include/tvm/topi/elemwise.h:210-224`) builds the result out of constants created in the
*input* dtype:

```cpp
PrimType x_type(x->GetDataType());
PrimExpr zero = MakeConst(x_type, 0);
PrimExpr one = MakeConst(x_type, 1);
PrimExpr minus_one = MakeConst(x_type, -1);
auto s1 = tvm::prim::Select((x(i) < zero), minus_one, zero);
auto s2 = tvm::prim::Select((x(i) > zero), one, s1);
```

For a bool input, `MakeConst(x_type, -1)` creates the bool literal `-1`, which the tvm-tirx
`IntImm` constructor rejects because bool literals are limited to 0/1
(`3rdparty/tvm-tirx/src/ir/expr.cc:974-977`). For an unsigned input, the same literal is
rejected by the unsigned-range check on the integer constructor:

```
bool: ValueError: Check failed: (value == 0 || value == 1) is false: -1 exceeds range of bool
uint8: RuntimeError: Check failed: (value >= 0) is false: cannot make uint from negative value -1
```

The select is also semantically wrong for bool: the `False` element (`x == 0`) would take
`minus_one`.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.sign(x)


for name, x in (("bool", torch.tensor([True, False, True], device="cuda")),
                ("uint8", torch.tensor([0, 3, 7], dtype=torch.uint8, device="cuda"))):
    ep = torch.export.export(M(), (x,), strict=False)
    try:
        tvm.compile(from_exported_program(ep), target="cuda")
        print(f"{name}: COMPILE_OK")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e).splitlines()[0]}")
```

Output:

```
bool: ValueError: Check failed: (value == 0 || value == 1) is false: -1 exceeds range of bool
uint8: RuntimeError: Check failed: (value >= 0) is false: cannot make uint from negative value -1
```

- Fails: bool inputs, and unsigned integer inputs (`uint8`, `uint16`), scalar or tensor.
- Passes: signed integer and floating-point inputs.
- Both errors come from the same `MakeConst(x_type, -1)`; only the constructor that rejects
  it differs (bool range check vs. unsigned range check).

Expected: `sign` for a bool input returns the input unchanged, and for an unsigned input
returns `0`/`1` in the same dtype. `topi::sign` must not construct `-1` in the input dtype:
build the constants in a signed/wider type and cast, or special-case inputs with no negative
values.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
