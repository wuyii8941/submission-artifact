import torch

def fn(x):
    return torch.roll(x.unfold(1, 4, 3), shifts=2, dims=1)

torch.manual_seed(0)
x = torch.randn(4, 10, device="cuda")
print("eager:", fn(x).sum().item())
print("compiled:", torch.compile(fn, dynamic=False, fullgraph=True)(x).sum().item())
