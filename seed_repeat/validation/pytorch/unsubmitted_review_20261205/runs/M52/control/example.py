import torch

def norm(x, w, b):
    return torch.native_group_norm(x, w, b, 2, 6, 15, 2, 1e-5)

x = torch.ones(2, 6, 5, 3, requires_grad=True)
w = torch.ones(6, requires_grad=True)
b = torch.zeros_like(w, requires_grad=True)
norm(x, w, b)[0].sum().backward()
print("eager ok")
torch.compile(norm, dynamic=False, fullgraph=True)(x, w, b)[0].sum().backward()
print("compiled ok")
