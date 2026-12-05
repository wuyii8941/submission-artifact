# [Relax][Torch frontend] `torch.clamp` with tensor `min`/`max` broadcasts the bound to the input's shape instead of the common shape

### 🐛 Describe the bug

PyTorch's `clamp` broadcasts the input and the bound to their *common* shape:
`torch.clamp(x, min=lo)` with `x` of shape `(5, 24, 1)` and `lo` of shape `(1, 1, 6)`
returns `(5, 24, 6)`. The Torch frontend instead broadcasts a tensor bound to the shape of
`x` and only then applies the elementwise op
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:365-404`):

```python
a_min = self.block_builder.emit(relax.op.broadcast_to(a_min, self.shape_of(x)))   # :385
x = self.block_builder.emit(relax.op.maximum(x, a_min))
...
a_max = self.block_builder.emit(relax.op.broadcast_to(a_max, self.shape_of(x)))   # :400
x = self.block_builder.emit(relax.op.minimum(x, a_max))
```

`self.shape_of(x)` is the input's shape, not the broadcast result, so any bound whose shape
differs from `x` in a dimension where `x` is not the larger one cannot be broadcast to it.
Here `lo` has extent 6 where `x` has extent 1, and `relax.op.broadcast_to` rejects the call:

```
ValueError: broadcast_to expects the input tensor shape is broadcastable to the target shape.
The target shape at dim 2 is T.int64(1) while the input tensor shape at dim 2 is T.int64(6),
which are not equal.
```

With symbolic shapes the op-level check can pass (the literal 1 is hidden behind symbols),
and the same mistake then surfaces later in topi's `EqualCheck`
(`include/tvm/topi/broadcast.h:62`) as
`Check failed: (topi::detail::EqualCheck(output_shape[i], bh.common_shape[i])) is false`,
which is how this was first observed. Even when it compiles, the emitted graph has the
wrong result shape: it takes `x`'s shape rather than the common shape.

Expected: do not force the bound to `x`'s shape. `relax.op.maximum(x, a_min)` /
`relax.op.minimum(x, a_max)` already broadcast, exactly like `torch.maximum(x, lo)` does
(that program compiles), or the frontend should broadcast to the common shape.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, lo):
        return torch.clamp(x, min=lo)


x = torch.randn(5, 24, 1, device="cuda")
lo = torch.randn(1, 1, 6, device="cuda")
ep = torch.export.export(M(), (x, lo), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: broadcast_to expects the input tensor shape is broadcastable to the target shape. The target shape at dim 2 is T.int64(1) while the input tensor shape at dim 2 is T.int64(6), which are not equal.
```

- Fails: tensor `min`/`max` that broadcast `x` up in some dimension (`x (5, 24, 1)` with a
  `(1, 1, 6)` bound), with static shapes and with `Dim.AUTO`. Both `min` and `max` take the
  same path (`:385`, `:400`).
- Passes: scalar bounds (`torch.clamp(x, -0.5, 0.5)`), a tensor bound shaped exactly like
  `x`, and the equivalent `torch.maximum(x, lo)`, which broadcasts correctly.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
