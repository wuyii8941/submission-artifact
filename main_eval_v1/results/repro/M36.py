# torch.remainder on CUDA under torch.compile returns wrong values when |a / b| is large:
# Inductor computes remainder as a - floor(a / b) * b in floating point, which loses all precision
# (results far outside [0, b), -inf or NaN). Eager CUDA, eager CPU and compiled CPU agree with each other.
# Fails: CUDA remainder. Passes: CPU; small |a/b|; torch.fmod on these inputs (shown for contrast).
import torch

a = torch.tensor([1e10, -7.5e22, 65504.0], device="cuda")
b = torch.tensor([1e-20, 0.2763671875, 6e-8], device="cuda")
print("eager remainder:   ", torch.remainder(a, b).tolist())
print("compiled remainder:", torch.compile(torch.remainder, fullgraph=True)(a, b).tolist())
print("eager fmod:        ", torch.fmod(a, b).tolist())
print("compiled fmod:     ", torch.compile(torch.fmod, fullgraph=True)(a, b).tolist())
