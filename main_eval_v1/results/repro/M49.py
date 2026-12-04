# torch.addr with a 0-d float32 `self` and float16 vectors: eager returns float32, the compiled decomposition returns
# float16 (it applies normal type promotion, where the 0-d tensor does not participate).
# Fails: CPU and CUDA, static and dynamic. Passes: float16 self.
import torch

def fn(m, a, b):
    return torch.addr(m, a, b, beta=0.6, alpha=0.2)

m = torch.tensor(7.0)
a = torch.randn(5, dtype=torch.float16)
b = torch.randn(10, dtype=torch.float16)
print("eager dtype:", fn(m, a, b).dtype)
print("compiled dtype:", torch.compile(fn, fullgraph=True)(m, a, b).dtype)
