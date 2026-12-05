# [Relax][Torch frontend] `torch.cat` with mixed dtypes is rejected, although PyTorch promotes the operands

### 🐛 Describe the bug

PyTorch's `cat` applies its usual type promotion to the inputs: `torch.cat([a, b], 0)` with
`a` float32 and `b` float16 returns a float32 tensor and never raises. `torch.export` keeps
the mixed dtypes in the graph (a single `aten.cat.default` over a float32 and a float16
tensor), and the Torch frontend then translates it with a plain `relax.op.concat`
(`python/tvm/relax/frontend/torch/base_fx_graph_translator.py:2112-2115`):

```python
def _cat(self, node: fx.Node) -> relax.Var:
    args = self.retrieve_args(node)
    axis = args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    return self.block_builder.emit(relax.op.concat(args[0], axis=axis))
```

`relax.concat` is stricter than PyTorch: its type inference requires every input to have
the same dtype and rejects the call otherwise
(`src/relax/op/tensor/manipulate.cc:393-400`):

```cpp
} else if (ty->dtype != output_dtype) {
  TVM_FFI_VISIT_THROW(TypeError, call)
      << "Concat expects all input tensors to have the same dtype. However, the "
         "input contains tensors with dtype "
      << output_dtype << " and " << ty->dtype;
}
```

so the import aborts before any lowering. The frontend already has the machinery to model
this promotion: `_promote_common_dtype` (`base_fx_graph_translator.py:251-280`) uses
`torch.promote_types` and is applied to binary operators through
`promote_binary_op_args` (`:695-719`). `_cat` should promote its operands the same way
(e.g. cast each field whose dtype differs from `torch.result_type(*fields)` to the common
dtype) before emitting `relax.concat`.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, a, b):
        return torch.cat([a, b], dim=0)


a = torch.randn(2, 3, dtype=torch.float32, device="cuda")
b = torch.randn(2, 3, dtype=torch.float16, device="cuda")
ep = torch.export.export(M(), (a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
TypeError: Concat expects all input tensors to have the same dtype. However, the input contains tensors with dtype T.float32 and T.float16
```

- Fails: any `torch.cat` over operands with different dtypes (float32 + float16 here),
  with static or `Dim.AUTO` shapes; the failure is in the importer, before any pass runs.
- Passes: `torch.cat` over operands with the same dtype (float32 + float32, float16 +
  float16), and a mixed-dtype binary operator such as `a + b`, which the frontend already
  promotes to float32 (`COMPILE_OK`).
- Context: found while localizing a program whose default import path is additionally
  masked by a PyTorch-side `exported_program.run_decompositions()` crash, so it also
  reproduces with `from_exported_program(ep, run_ep_decomposition=False)`.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
