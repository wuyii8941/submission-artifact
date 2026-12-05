# [Relax][PyTorch frontend] `Tensor.repeat()` with a symbolic repeat count aborts with `Cannot convert from type ... to Array<int>`

### 🐛 Describe the bug

`torch.export` keeps a repeat factor symbolic whenever it is derived from a tensor size. The PyTorch frontend forwards those repeats straight into `relax.tile`, whose `TileAttrs.repeats` is a plain `Array<int>`, so the import dies inside the FFI attribute constructor with a type error that says nothing about the actual problem:

```
File "python/tvm/relax/frontend/torch/base_fx_graph_translator.py", line 2474, in _repeat
    return self.block_builder.emit(relax.op.tile(x, dims))
File "python/tvm/relax/op/manipulate.py", line 586, in tile
    attrs=_make_attrs("relax.attrs.TileAttrs", repeats=repeats),
TypeError: Cannot convert from type `Array[index 0: prim.FloorDiv]` to `Array<int>`
```

The idiom below — cycle a dynamically sized array up to a fixed length — is the canonical way to feed a fixed-size consumer from an operator whose output length is only known at runtime, so this is not an exotic graph:

```python
flat = out.reshape(-1)
flat = flat.repeat((n + flat.numel() - 1) // flat.numel())   # n is a static int
```

`_repeat` (`base_fx_graph_translator.py:2469`) has no way to express a data-dependent repeat count: `relax.tile` only takes static `repeats`. Two things should change:

1. The importer should detect a non-constant `dims` entry and either lower it to a symbolic sequence (`concat` / `strided_slice` on a broadcast plus a `take`/`where`) or raise a clear `NotImplementedError` naming the operator and the symbolic factor.
2. The error should not surface as an FFI `Array<int>` conversion failure.

```python
import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        flat = x.reshape(-1)
        n = flat.numel()
        # cycle an array of unknown length up to 7 elements
        return flat.repeat((7 + n - 1) // n)[:7]


x = torch.randn(5, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: Cannot convert from type `Array[index 0: prim.FloorDiv]` to `Array<int>`
```

- Fails: dynamic input length with a repeat count computed from it (`(n + numel - 1) // numel`, `size(0) // 2`, …); the failure is in `from_exported_program`, before any target-specific lowering.
- Passes: a static input length (the repeat becomes a constant, e.g. `x.reshape(-1).repeat(3)`), and a constant repeat factor on a dynamic input (`x.repeat(2)`).

Expected: the module either compiles, or the frontend reports a clear "dynamic repeat count is not supported" diagnostic.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
