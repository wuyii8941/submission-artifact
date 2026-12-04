# A slice of a pointwise-lowered torch.cat output, concatenated again and reduced: the generated Triton kernel
# contains a raw "ModularIndexing(...)" expression in a tl.load address and fails with
# NameError('ModularIndexing is not defined').
# Fails: CUDA. Passes: CPU.
import torch

def fn(p, q):
    v = p.repeat(3)
    return torch.cat([q, v[4:5]]).amax()

p = torch.randn(2, device="cuda")
q = torch.randn(1, device="cuda")
print("eager:", fn(p, q).item())
print("compiled:", torch.compile(fn, fullgraph=True)(p, q).item())
