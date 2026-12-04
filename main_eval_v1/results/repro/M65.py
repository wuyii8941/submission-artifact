# torch.combinations(with_replacement=True) on a complex64 CUDA tensor: the compiled graph's stride assertion fails
# ("expected size 3==3, stride 1==2 at dim=0; ...").
# Fails: CUDA, complex64, with_replacement=True. Passes: CPU; float32; with_replacement=False.
import torch

def fn(t):
    return torch.combinations(t, r=2, with_replacement=True)

t = torch.randn(2, dtype=torch.complex64, device="cuda")
print("eager:", fn(t).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(t).shape)
