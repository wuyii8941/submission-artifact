# torch.masked_select with a mask that broadcasts the input to a larger shape: the result can have more elements
# than the input, but the compile-time (fake/meta) bound assumes size <= input.numel(), so the compiled graph fails a
# runtime assertion ("u0 <= 10"), also with backend="eager". Eager returns 3-row selection (> 10 elements).
# Fails: CPU and CUDA, any backend. Passes: mask of the same shape as the input.
import torch

def fn(x, mask):
    return torch.masked_select(x, mask)

torch.manual_seed(0)
x = torch.randn(10)
mask = torch.ones(3, 10, dtype=torch.bool)
print("eager:", fn(x, mask).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x, mask).shape)
