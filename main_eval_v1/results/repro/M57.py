# torch.add(<Python scalar>, a / b * c) crashes Inductor's post-grad pattern matching with
# "AttributeError: 'int' object has no attribute 'meta'" ('float' for a float scalar).
# Fails: CPU and CUDA, static and dynamic, int or float scalar passed as the first argument of torch.add.
# Passes: a tensor as the first argument; the operator form -5 + a / b * c.
import torch

def fn(a, b, c):
    return torch.add(-5, torch.mul(torch.div(a, b), c))

a = torch.tensor([7.0]); b = torch.tensor([3.0]); c = torch.tensor([2.0])
print("eager:", fn(a, b, c))
print("compiled:", torch.compile(fn, fullgraph=True)(a, b, c))
