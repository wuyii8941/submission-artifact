# [Relax][CUDA] fp16 `sinh`/`cosh`/`tanh` lower to `hsinh`/`hcosh`/`htanh`, which CUDA 13's NVRTC does not provide

### 🐛 Describe the bug

A float16 hyperbolic op is lowered by `CUDAMath::operator()` (`intrin_rule_cuda.cc:56-66`), which maps every fp16 math name to `"h" + name`:

```python
case 16: {
  if (name == "fabs") {
    return "__habs";
  } else if (name == "round") {
    return "hrint";
  } else {
    return "h" + name;          # prim.sinh -> "hsinh"
  }
}
```

`hsinh`, `hcosh` and `htanh` are not part of the CUDA fp16 API, so the generated module is expected to get them from TVM's own half-math prelude (`literal/cuda_half_t.h`, `_cuda_half_util`), which wraps the fp32 function:

```cpp
#define CUDA_UNSUPPORTED_HALF_MATH_UNARY(HALF_MATH_NAME, FP32_MATH_NAME) \
static inline __device__ __host__ half HALF_MATH_NAME(half x) {          \
  float tmp_x = __half2float(x);                                         \
  float result = FP32_MATH_NAME(tmp_x);                                  \
  return __float2half(result);                                           \
}
...
#if ((__CUDACC_VER_MAJOR__ < 12) || ((__CUDACC_VER_MAJOR__ == 12) && (__CUDACC_VER_MINOR__ < 8)))
CUDA_UNSUPPORTED_HALF_MATH_UNARY(hsinh, sinhf)
CUDA_UNSUPPORTED_HALF_MATH_UNARY(htanh, tanhf)
#endif
```

The definition is switched off for CUDA >= 12.8, on the assumption that the newer headers provide it. That assumption does not hold for the compiler TVM actually uses for `target="cuda"` when `cuda-python` is installed: NVRTC. Compiling with CUDA 13.2's NVRTC (including its own 13.2 `cuda_fp16.h`), the generated kernel is rejected:

```
RuntimeError: NVRTC compilation failed:
tvm_kernels.cu(151): error: identifier "hsinh" is undefined
      compute_ptr[((int)threadIdx.x)] = hsinh(x_ptr[((int)threadIdx.x)]);
                                        ^
```

`hcosh` and `htanh` fail the same way, so any fp16 `torch.tanh` (a very common activation), `torch.sinh` or `torch.cosh` module cannot be compiled at all. The other prelude wrappers (`htan`, `hatan`, `herf`) are still defined unconditionally and work; `hpow` works; bfloat16 hyperbolic ops work because `nv_bfloat16`'s header supplies them.

The prelude should keep defining these wrappers whenever the compilation target does not provide them — in particular for NVRTC (`__CUDACC_RTC__`), where the version check is not a valid proxy for availability. Defining the three wrappers unconditionally under NVRTC compiles cleanly with both 13.2 and 12.2 headers, so the guard can simply account for `__CUDACC_RTC__`.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.sinh(x)


x = torch.randn(2, 2, device="cuda", dtype=torch.float16)
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```
RuntimeError: NVRTC compilation failed:
tvm_kernels.cu(151): error: identifier "hsinh" is undefined
      compute_ptr[((int)threadIdx.x)] = hsinh(x_ptr[((int)threadIdx.x)]);
```

- Fails: fp16 `torch.sinh`, `torch.cosh`, `torch.tanh` — any shape, static or dynamic, with or without an extra layout op before it.
- Passes: fp16 `sin`, `cos`, `tan`, `atan`, `erf`, `exp`, `log`, `sqrt`, `pow`, and bfloat16 `sinh`/`cosh`/`tanh`.

Expected: an fp16 `tanh`/`sinh`/`cosh` module compiles and runs on CUDA.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (NVRTC via cuda-python), driver 580.95.05, GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
