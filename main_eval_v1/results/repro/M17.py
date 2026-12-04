# torch.compile (inductor, CPU) fails on torch.fmax with uint64 inputs; eager works.
# Fails: dtype uint64 on CPU. Passes: int64 dtype; CUDA device.
import torch
a = torch.full((4,), 3, dtype=torch.uint64)
print("eager", torch.fmax(a, a))
print("compiled", torch.compile(torch.fmax)(a, a))
