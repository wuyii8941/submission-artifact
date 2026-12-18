import torch

def fn(x, w, b):
    return torch.native_group_norm(x, w, b, 2, 6, 15, 2, 1e-5)

x = torch.randn(2, 6, 5, 3, requires_grad=True)
w = torch.randn(6, requires_grad=True)
b = torch.randn(6, requires_grad=True)
print("eager:", [t.shape for t in fn(x, w, b)])
out = torch.compile(fn, dynamic=False, fullgraph=True)(x, w, b)
out[0].sum().backward()
print("compiled backward ok:", x.grad.shape)
