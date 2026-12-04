# int16 torch.maximum -> torch.fmax -> torch.cumsum with mixed layouts (one transposed input), dynamic=True:
# Inductor fails with "AssertionError: Unexpected tiling".
# Fails: CUDA, dynamic=True. Passes: dynamic=False.
import torch

def fn(a, b, c):
    return torch.cumsum(torch.fmax(a, torch.maximum(b, c)), dim=0)

torch.manual_seed(0)
a = torch.randint(5, 30, (427, 7, 8), device="cuda", dtype=torch.int16)
b = torch.full((427, 7, 8), 3, device="cuda", dtype=torch.int16)
c = torch.randint(5, 30, (427, 8, 7), device="cuda", dtype=torch.int16).transpose(1, 2)
print("eager:", fn(a, b, c).max().item())
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(a, b, c).max().item())
