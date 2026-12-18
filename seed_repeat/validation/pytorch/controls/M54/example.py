import torch

def fn(x, idx):
    return torch.take(x, idx)

x = torch.tensor(-0.03)
idx = torch.tensor(0)
print("eager:", fn(x, idx))
print("compiled:", torch.compile(fn, fullgraph=True)(x, idx))
