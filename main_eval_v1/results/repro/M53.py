# torch.lerp with a complex Python scalar weight on complex tensors fails to compile with Inductor:
# "TypeError: '>=' not supported between instances of 'complex' and 'float'" (the lowering compares the weight with 0.5).
# Fails: CPU and CUDA, with and without requires_grad, weight 0.4j or 0.4+0j. Passes: backend="aot_eager"; real weight;
# a complex 0-d tensor weight.
import torch

def fn(x, y):
    return torch.lerp(x, y, 0.4j)

x = torch.randn(5, 5, dtype=torch.complex64, requires_grad=True)
y = torch.randn(5, dtype=torch.complex64, requires_grad=True)
fn(x, y).real.sum().backward()
print("eager: ok")
torch.compile(fn, fullgraph=True)(x, y).real.sum().backward()
print("compiled: ok")
