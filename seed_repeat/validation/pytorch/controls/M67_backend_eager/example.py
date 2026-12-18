import torch

def fn(x, mask):
    return torch.masked_select(x, mask)

torch.manual_seed(0)
x = torch.randn(10)
mask = torch.ones(3, 10, dtype=torch.bool)
print("eager:", fn(x, mask).shape)
print("compiled:", torch.compile(fn, backend='eager', fullgraph=True)(x, mask).shape)
