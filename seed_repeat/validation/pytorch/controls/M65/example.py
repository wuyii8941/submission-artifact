import torch

def fn(t):
    return torch.combinations(t, r=2, with_replacement=True)

t = torch.randn(2, dtype=torch.float32, device="cuda")
print("eager:", fn(t).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(t).shape)
