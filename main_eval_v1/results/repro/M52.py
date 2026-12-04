# torch.native_group_norm (returning all three outputs: out, mean, rstd) compiled with dynamic=True fails in the backward:
# "TypeError: Cannot convert expression to float".
# Fails: CPU and CUDA, dynamic=True, requires_grad=True. Passes: dynamic=False; forward only; using only the first output.
import torch

def fn(x, w, b):
    return torch.native_group_norm(x, w, b, 2, 6, 15, 2, 1e-5)

x = torch.randn(2, 6, 5, 3, requires_grad=True)
w = torch.randn(6, requires_grad=True)
b = torch.randn(6, requires_grad=True)
print("eager:", [t.shape for t in fn(x, w, b)])
out = torch.compile(fn, dynamic=True, fullgraph=True)(x, w, b)
out[0].sum().backward()
print("compiled backward ok:", x.grad.shape)
