# [Relax][PyTorch frontend] `F.max_pool3d(..., stride=None)` fails: `RuntimeError: strides must contain 3 values`

### 🐛 Describe the bug

`torch.nn.functional.max_pool3d` with the default `stride=None` is exported as an empty strides list — `torch.export` records `aten.max_pool3d.default(x, [3, 2, 3], [], [1, 1, 1], [1, 2, 1], True)`, where `[]` is aten's "same as kernel_size" sentinel:

```
graph():
    %x : [num_users=1] = placeholder[target=x]
    %max_pool3d : [num_users=1] = call_function[target=torch.ops.aten.max_pool3d.default](
        args = (%x, [3, 2, 3], [], [1, 1, 1], [1, 2, 1], True), kwargs = {})
```

The frontend only substitutes `kernel_size` when the value is literally `None` (`base_fx_graph_translator.py:1693`):

```python
stride = kernel_size if stride is None else stride
```

so `strides=[]` reaches the Relax op, whose Python wrapper rejects any length other than 1 or 3 (`python/tvm/relax/op/nn/nn.py:1210`):

```
RuntimeError: strides must contain 3 values
```

The same `stride = kernel_size if stride is None else stride` line exists in `_max_pool2d_impl` (`base_fx_graph_translator.py:1650`) and `_max_pool1d`, so all three pooling ranks are affected. The condition should be `if stride is None or len(stride) == 0`, or the empty list should be normalized in `retrieve_args`.

```python
import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.max_pool3d(x, kernel_size=(3, 2, 3), stride=None,
                            padding=1, dilation=(1, 2, 1), ceil_mode=True)


x = torch.randn(1, 2, 6, 6, 6, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: strides must contain 3 values
```

- Fails: `F.max_pool{1,2,3}d(..., stride=None)` — the default — with any non-default kernel/padding/dilation.
- Passes: the same call with an explicit stride tuple (`stride=(3, 2, 3)`).

Expected: `stride=None` behaves like `stride=kernel_size`, matching eager.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
