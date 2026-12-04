# torch.inference_mode() entered inside a compiled function that returns a view:
# "RuntimeError: Cannot set version_counter for inference tensor" (also with backend="aot_eager").
# Fails: CPU and CUDA. Passes: eager; returning a non-view result.
import torch

def fn(x):
    with torch.inference_mode():
        return x.transpose(1, 2).contiguous().transpose(1, 2)

x = torch.randn(5, 10, 5)
print("eager:", fn(x).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x).shape)
