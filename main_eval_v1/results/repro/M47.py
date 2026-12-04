# torch.var with correction equal to the reduced size (N - correction == 0), dynamic=True, input requires grad:
# compilation fails with ZeroDivisionError (float division by zero) while tracing var's backward.
# Eager returns inf and its backward runs.
# Fails: CPU and CUDA; dynamic=True; requires_grad=True; any N with correction == N (N=2 shown).
# Passes: dynamic=False; requires_grad=False; correction < N.
import torch

def fn(x):
    return torch.var(x, dim=1, correction=2)

x = torch.randn(3, 2, requires_grad=True)
print("eager:", fn(x))
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x))
