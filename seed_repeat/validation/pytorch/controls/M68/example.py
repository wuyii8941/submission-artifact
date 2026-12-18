import torch

def fn(x):
    return torch.pow(2, x)

x = torch.randint(1, 4, (4, 3, 2)).transpose(1, 2).contiguous()
print("eager:", fn(x).shape, fn(x).stride())
print("compiled:", torch.compile(fn, fullgraph=True)(x).shape)
