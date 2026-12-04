# torch.unique_consecutive with a negative dim (dim=-1): the fake/meta kernel returns a result of the wrong rank, so the
# compiled call fails with "AssertionError: wrong number of dimensions". Fails: CPU and CUDA. Passes: dim=0.
import torch

def fn(x):
    return torch.unique_consecutive(x, dim=-1)

x = torch.tensor([1.0, 2.0, 3.0])
print("eager:", fn(x))
print("compiled:", torch.compile(fn, fullgraph=True)(x))
