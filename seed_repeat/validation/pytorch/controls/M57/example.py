import torch

def fn(a, b, c):
    return torch.add(torch.tensor(-5), torch.mul(torch.div(a, b), c))

a = torch.tensor([7.0]); b = torch.tensor([3.0]); c = torch.tensor([2.0])
print("eager:", fn(a, b, c))
print("compiled:", torch.compile(fn, fullgraph=True)(a, b, c))
