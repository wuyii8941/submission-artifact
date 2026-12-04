# softmax(softmax(x)) on a 0-d tensor: Inductor's joint-graph mul/softmax pattern check
# (_other_is_broadcasted_in_dim) indexes the empty shape with dim=-1 -> IndexError: list index out of range.
# Fails: CPU and CUDA, static and dynamic, with or without grad. Passes: a single softmax; inputs with ndim >= 1.
import torch

def fn(x):
    return torch.softmax(torch.softmax(x, -1), -1)

x = torch.tensor(0.3)
print("eager:", fn(x))
print("compiled:", torch.compile(fn, fullgraph=True)(x))
