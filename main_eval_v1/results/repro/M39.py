# torch.var_mean / std_mean over an empty tensor: eager returns (nan, nan), Inductor returns mean 0.0.
# Fails: CPU and CUDA. Passes: non-empty input; torch.mean alone (nan in both).
import torch

def fn(x):
    return torch.var_mean(x, True)

x = torch.empty(0, 5, dtype=torch.float64)
print("eager:", fn(x))
print("compiled:", torch.compile(fn, fullgraph=True)(x))
