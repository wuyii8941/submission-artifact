# [Relax] Compiling a module with a CUDA-resident constant fails: `Check failed: tensor.device().device_type == kDLCPU ... can only hash CPU tensor`

### 🐛 Describe the bug

A module that keeps a non-parameter buffer on the GPU (`self.register_buffer(...)` after `.cuda()`, a positional encoding, a mask, …) is exported with that buffer folded in as a constant. `from_exported_program` binds it as a Relax `Constant` backed by a **CUDA NDArray**, and `tvm.compile` then dies while structurally hashing the module in `relax.vm_build._vmcodegen`:

```
File "python/tvm/relax/vm_build.py", line 73, in _vmcodegen
File "<unknown>", line 0, in tvm::ffi::StructuralHash::Hash(tvm::ffi::Any const&, bool, bool)
File "src/ffi/extra/structural_hash.cc", line 363, in uint64_t tvm::ffi::StructuralHashHandler::HashTensor(tvm::ffi::Tensor)
RuntimeError: Check failed: tensor.device().device_type == kDLCPU (2 vs. 1) : can only hash CPU tensor
```

`StructuralHashHandler::HashTensor` requires host memory, but hashing a `Constant` never needed to read the bytes (shape/dtype/device identity suffice, and the node is already deduplicated by pointer). Moving every imported constant to the CPU would also work and matches the fact that constants are uploaded at load time anyway.

This blocks any GPU module with a captured CUDA buffer. Note it also masks unrelated frontend bugs: a plain `nn.BatchNorm2d(...).cuda().eval()` module hits this before batch_norm's own translation is reached.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.randn(4, device="cuda")   # non-parameter buffer lives on the GPU

    def forward(self, x):
        return x + self.c


x = torch.randn(4, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: Check failed: tensor.device().device_type == kDLCPU (2 vs. 1) : can only hash CPU tensor
```

- Fails: any exported module whose constant/buffer lives on CUDA, regardless of the operators used.
- Passes: the identical module with the buffer on the CPU (`self.c = torch.randn(4)`, input moved to CPU), and modules with no captured constants.

Expected: compilation succeeds; the constant is either hashed without reading device memory or copied to the host by the importer.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
