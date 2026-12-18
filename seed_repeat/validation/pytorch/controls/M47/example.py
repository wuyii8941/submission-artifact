import torch

def fn(x):
    return torch.var(x, dim=1, correction=1)

x = torch.randn(3, 2, requires_grad=True)
print("eager:", fn(x))
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x))
