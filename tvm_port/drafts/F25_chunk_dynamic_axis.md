# [Relax][Torch] `chunk` on a dynamic axis is imported from the sample extent, and the resulting `min(k, s)` section extent fails `broadcast_to`

### 🐛 Describe the bug

`from_exported_program` runs `exported_program.run_decompositions()` by default (`exported_program_translator.py:2363,2451`). Torch's decomposition of `aten.chunk` computes the section sizes from the **sample** extent and emits
`aten.split_with_sizes(b, [1, 1], dim=1)` even when that axis is marked `Dim.AUTO`. TVM's `_split` converts those sizes to the cut positions `[1]` (`base_fx_graph_translator.py:2611-2620`), and `InferTypeSplit` (`src/relax/op/tensor/manipulate.cc:1264-1305`) then clamps the cuts against the symbolic extent `s`:

```
left      = min(max(0, 0), s)      # 0
right     = min(max(1, 0), s)      # min(1, s)
split_dim = max(right - left, 0)   # min(1, s)
```

so the first section is typed `R.Tensor((1, T.min(T.int64(1), _2), 1), "float64")`. A later `expand` of that section to `(16, 16, 17)` emits `relax.broadcast_to`, whose type inference accepts a source extent only when it is the literal `1` (`manipulate.cc:278`) or provably equal to the target (`manipulate.cc:280-286`). `min(1, s)` is neither — and since it is provably different from 16 — so import aborts.

The same failure occurs through `torch.split(b, 1, dim=1)[0].expand(16, 16, 17)`.

Two observations point at the same static-extent assumption:

- With `run_ep_decomposition=False`, TVM's own `_chunk` lowering is used and fails earlier: `max_chunks = x_shape[dim].value` (`base_fx_graph_translator.py:2122`) is read from a symbolic extent, raising `AttributeError: 'Var' object has no attribute 'value'`; `_split`'s integer branch reads `.value` in the same way (`:2617`).
- That `_chunk` lowering is the symbolic form: `split(x, chunks)` gives the section extent `ceildiv(s, 2)`, which matches the chunk size that `torch.chunk` uses for any extent, whereas the decomposition hardcodes the sample's `[1, 1]`.

Expected: `chunk`/`split` on a `Dim.AUTO` axis import and compile, with the section extent expressed symbolically (`ceildiv(s, 2)`); a section whose size is not actually constant should not be typed with a `min(k, s)` expression that downstream shape checks cannot reason about.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, b):
        return torch.chunk(b, 2, dim=1)[0].expand(16, 16, 17)


b = torch.ones(1, 2, 1, dtype=torch.float64, device="cuda")
ep = torch.export.export(M(), (b,), dynamic_shapes=({1: torch.export.Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
ValueError: broadcast_to expects the input tensor shape is broadcastable to the target shape. The target shape at dim 1 is T.int64(16) while the input tensor shape at dim 1 is T.min(T.int64(1), _2), which are not equal.
```

- Fails: `chunk` on a `Dim.AUTO` axis whose result is broadcast to a static shape.
- Passes: the same program without the dynamic marking (compiles); `chunk` on a dynamic axis with no downstream broadcast (compiles); `run_ep_decomposition=False` fails differently, with the `AttributeError` above, confirming the importer never handles a symbolic section extent.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
