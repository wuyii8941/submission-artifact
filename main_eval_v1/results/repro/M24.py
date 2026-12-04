# Floating-point floor division: Inductor lowers a // b to floor(a / b) with a correctly rounded division, while
# eager uses an fmod-based algorithm. When the exact float32 quotient lies just below an integer but rounds up to it,
# the compiled result is one too high: float32 3.0 // 0.3 is 9.0 in eager, 10.0 compiled.
# Fails: CPU and CUDA; float tensors, and integer tensor // Python float (computed in float32).
# Passes: quotients that are exact (2.5, 3.0, 7.0).
import torch

def fn(a, b):
    return torch.floor_divide(a, b)

a = torch.tensor([1.0, 0.5, 6.0, 3.0])
b = torch.tensor([0.1, 0.1, 0.2, 0.3])
print("eager:   ", fn(a, b).tolist())
print("compiled:", torch.compile(fn, fullgraph=True)(a, b).tolist())
print("int16 // 0.3  eager:", fn(torch.tensor([3, 6], dtype=torch.int16), 0.3).tolist(),
      "compiled:", torch.compile(fn, fullgraph=True)(torch.tensor([3, 6], dtype=torch.int16), 0.3).tolist())
