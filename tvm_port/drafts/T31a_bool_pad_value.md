# [Relax][Torch frontend] constant-padding a bool tensor with a value outside {0, 1} errors instead of coercing to True

### 🐛 Describe the bug

PyTorch stores bool tensors as 0/1 and coerces any nonzero padding value to `True`:
`F.pad(x_bool, (1, 1), "constant", 2.0)` returns the input padded with `True`, and the same
happens for `-1.0`. The Torch frontend passes the padding value through unchanged
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:1770-1804`, `_pad` /
`_constant_pad_nd` → `relax.op.nn.pad(x, pad_width, "constant", value)`), and the
legalization builds a constant of the input dtype
(`python/tvm/topi/nn/pad.py:95-98`: `tvm_tirx.tirx.const(pad_value, data.dtype)`). For a
bool input that creates the bool literal `2`, which the tvm-tirx `IntImm` constructor
rejects because bool literals are limited to 0/1
(`3rdparty/tvm-tirx/src/ir/expr.cc:974-977`):

```
ValueError: Check failed: (value == 0 || value == 1) is false: 2 exceeds range of bool
```

```python
import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.pad(x, (1, 1), "constant", 2.0)


x = torch.tensor([True, False, True], device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: Check failed: (value == 0 || value == 1) is false: 2 exceeds range of bool
```

- Fails: a bool input with a padding value outside `{0, 1}` (`2.0`, `-1.0`).
- Passes: `0.0` and `1.0` padding values, and any non-bool input dtype.
- Also fails with `-1.0` (`-1 exceeds range of bool`), where PyTorch likewise produces
  `True`.

Expected: the value is coerced for bool inputs (`value != 0 → 1`) before the constant is
built — either in `_pad`/`_constant_pad_nd` or in `topi.nn.pad` when it creates the
constant. The other reproduction of this bucket, `torch.sign` on a bool tensor, has a
separate cause and is reported separately.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
