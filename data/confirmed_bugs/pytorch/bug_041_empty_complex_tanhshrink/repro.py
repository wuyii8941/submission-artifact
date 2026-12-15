"""Affected build: 2.16.0.dev20261125+cu132; CPU or CUDA, empty complex64 requires_grad=True.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import torch

def fn(x):
    return torch.nn.functional.tanhshrink(x)

x = torch.empty((2, 0), dtype=torch.complex64, requires_grad=True)
print("eager:", fn(x).shape)          # works
print("compiled:", torch.compile(fn)(x).shape)
# BackendCompilerFailed: backend='inductor' raised:
# RuntimeError: self.stride(0) must be divisible by 2 to view Float as ComplexFloat
# (different element sizes), but got 1
