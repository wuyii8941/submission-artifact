import torch

def fn(x, y):
    return torch.lerp(x, y, 0.4)

x = torch.randn(5, 5, dtype=torch.complex64, requires_grad=True)
y = torch.randn(5, dtype=torch.complex64, requires_grad=True)
fn(x, y).real.sum().backward()
print("eager: ok")
torch.compile(fn, fullgraph=True)(x, y).real.sum().backward()
print("compiled: ok")
