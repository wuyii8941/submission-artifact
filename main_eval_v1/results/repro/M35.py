# index_add on int8 tensors: Inductor generates tl.atomic_add on int8 and Triton refuses to compile
# ("atomic_add does not support int8"). Also index_put(accumulate=True), scatter_add, scatter_reduce(sum).
# Fails: CUDA, int8/uint8/int16. Passes: CPU; int32.
import torch

def fn(x, idx, src):
    return torch.index_add(x, 0, idx, src, alpha=-1)

x = torch.zeros(5, 5, dtype=torch.int8, device="cuda")
idx = torch.tensor([0, 2, 4], device="cuda")
src = torch.ones(3, 5, dtype=torch.int8, device="cuda")
print("eager:", fn(x, idx, src).sum().item())
print("compiled:", torch.compile(fn, fullgraph=True)(x, idx, src).sum().item())
