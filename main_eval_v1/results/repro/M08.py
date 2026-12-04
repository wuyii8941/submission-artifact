# torch.pow(python_int_from_shape, tensor) under torch.compile(dynamic=True) with grad: the base is a SymInt and
# the pow backward compares it with a Scalar -> "false INTERNAL ASSERT FAILED ... Scalar.h ... NYI SymInt equality".
# Fails: CPU and CUDA, dynamic=True, backward. Passes: forward only; dynamic=False.
import torch

def fn(x):
    return torch.pow(x.shape[0], x.sigmoid())

x = torch.randn(2, 3, requires_grad=True)
fn(x).sum().backward()
print("eager: ok")
torch.compile(fn, dynamic=True, fullgraph=True)(x).sum().backward()
print("compiled: ok")
