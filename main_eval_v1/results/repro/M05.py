# torch.linalg.pinv(hermitian=True) on an empty complex64 tensor that requires grad: the compiled graph views
# Float as ComplexFloat with an odd stride -> "self.stride(0) must be divisible by 2 to view Float as ComplexFloat".
# Fails: CPU and CUDA with requires_grad=True. Passes: requires_grad=False; non-empty input.
import torch

def fn(t):
    return torch.linalg.pinv(t, hermitian=True)

x = torch.empty(1, 1, 0, 0, dtype=torch.complex64, requires_grad=True)
print("eager:", fn(x).shape)
out = torch.compile(fn, fullgraph=True)(x)
out.real.sum().backward()
print("compiled:", out.shape)
