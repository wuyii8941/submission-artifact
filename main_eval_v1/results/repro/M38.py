# A Python float -inf combined (dynamic=True) with an expression of other Python scalars and a tensor: Inductor's
# symbolic value-range analysis produces NaN (-inf - inf) and compilation fails with
# "AssertionError: sympy expression is NaN".
# Fails: CUDA, dynamic=True, a = -inf. Passes: dynamic=False; finite a.
import torch

def fn(a, b, c, d):
    v = b - c / max(d, 1)
    t = torch.sub(v, torch.full((4,), 3, dtype=torch.int32, device="cuda"))
    return torch.sub(a, t)

print("eager:", fn(float("-inf"), 15, 9, 25).tolist())
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(float("-inf"), 15, 9, 25).tolist())
