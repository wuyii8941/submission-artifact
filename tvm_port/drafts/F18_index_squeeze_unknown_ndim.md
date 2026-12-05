# [Relax][Torch frontend] Advanced indexing with symbolic index shapes loses the result ndim and crashes `permute_dims`

### 🐛 Describe the bug

`torch.export` lowers `x[None, None, i, j]` to `aten.index.Tensor` with `None` entries for
the leading dimensions (`None` means "take the whole dimension"). When the input and the
index tensors both have symbolic shapes, the frontend takes its sequential-take path and
squeezes each 2-D index tensor before taking
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:2362-2364`):

```python
if idx.ty.ndim > 1:
    idx = self.block_builder.emit(relax.op.squeeze(idx))
result = self.block_builder.emit(relax.op.take(result, idx, axis=axis))
```

That `squeeze` has no `axis`. For an index of shape `(s, 1)`,
`InferTypeSqueeze`'s squeeze-all branch returns an unknown-ndim `TensorType` as soon as
any dimension is symbolic
(`src/relax/op/tensor/manipulate.cc:1443-1455`: the rank is data-dependent in general,
because a symbolic dimension may be 1 at runtime). The unknown ndim then propagates
through `take` (`src/relax/op/tensor/index.cc:127-129`) and reaches `permute_dims`, whose
inference calls `NormalizeAxes(call, data_ty->ndim, ...)`
(`src/relax/op/tensor/manipulate.cc:983`); `NormalizeAxes` hard-asserts that the ndim is
known (`src/relax/op/op_common.cc:179`). The export aborts with:

```
RuntimeError: Check failed: ndim != kUnknownNDim (-1 vs. -1) : The ndim is required to be known for this function.
```

`permute_dims` already accepts an unknown ndim when no axes are given
(`manipulate.cc:967-969`), but not when axes are given, so one axis-less `squeeze` in the
frontend becomes a hard crash.

```python
import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, i, j):
        return x[None, None, i, j].permute(0, 1, 2, 4, 3, 5)


x = torch.randn(3, 5, 8, 8, device="cuda")
i = torch.arange(3, device="cuda").reshape(3, 1)
j = torch.arange(5, device="cuda").reshape(1, 5)
d = Dim.AUTO
ep = torch.export.export(
    M(), (x, i, j),
    dynamic_shapes=({0: d, 1: d, 2: d, 3: d}, {0: d}, {1: d}),
    strict=False,
)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: ndim != kUnknownNDim (-1 vs. -1) : The ndim is required to be known for this function.
```

The model itself is valid; in eager it returns shape `(1, 1, 3, 8, 5, 8)`.

- Fails: symbolic shapes on both the input and at least one index tensor
  (`(s, 1)` and `(1, s)` indices here).
- Passes: static export of the same module, and a dynamic input with static index tensors
  (`COMPILE_OK`), because the squeeze-all then only sees literal extents.
- First observed through `F.unfold(x, kernel_size=..., dilation=..., stride=...)` with
  dynamic shapes: `run_decompositions()` rewrites it to exactly this
  `aten.index.Tensor(..., [None, None, i, j])` + `permute` pattern.

Expected: the program imports. Two independent fixes make sense. In `_index_tensor`, squeeze
the concrete unit axes of the index (`relax.op.squeeze(idx, axis=...)`) so the rank stays
known and the sequential-take path still gets a 1-D index; a symbolic extent that happens to
be 1 at runtime is not part of the static rank. Independently, `InferTypePermuteDims` should
not assert when `attrs->axes` is set but the input ndim is unknown: with explicit axes the
output rank is `len(axes)` by construction, so it can return
`TensorType(dtype, n_axis, vdevice)` (or fall back to the unknown-ndim result of the no-axes
branch) instead of calling `NormalizeAxes`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
