# Extending a list with the rows of a tensor via `a += x` fails under torch.compile with every backend:
# Dynamo runs builtin iadd on fake tensors and raises "'immutable_list' object does not support mutation".
# Fails: CPU and CUDA, backend="eager"/"aot_eager"/"inductor". Passes: eager; a.extend(x); a += list(x).
import torch

def fn(x):
    a = []
    a += x
    return a

x = torch.randn(2, 3)
print("eager:", len(fn(x)), "rows")
print("compiled:", len(torch.compile(fn, backend="eager")(x)), "rows")
