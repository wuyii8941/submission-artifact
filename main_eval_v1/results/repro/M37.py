# A complex64 CUDA tensor reaches the signature of a generated Triton kernel and Inductor has no Triton type for it:
# "InductorError: KeyError: 'complex64'" (here from torch.as_strided_scatter on complex64).
# Fails: CUDA, complex64. Passes: CPU; float32 tensors.
import torch

def fn(x, s):
    return torch.as_strided_scatter(x, s, (1,), (1,), storage_offset=0)

x = torch.tensor([-6.7 + 5.7j], device="cuda")
s = torch.tensor([2.1 - 8.5j], device="cuda")
print("eager:", fn(x, s))
print("compiled:", torch.compile(fn, fullgraph=True)(x, s))
