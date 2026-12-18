import torch
def f(x): return torch.var(x, dim=1, correction=2)
x = torch.tensor([[1., 3.], [2., 4.], [3., 5.]], requires_grad=True)
v = f(x)
print("eager", v.tolist(), "gradient", torch.autograd.grad(v.sum(), x)[0].tolist(), flush=True)
print("compiled", torch.compile(f, dynamic=False, fullgraph=True)(x).tolist())
