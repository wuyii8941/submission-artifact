# torch.add(python_float, matmul(a, b)) on CUDA with dynamic=True: the Python float becomes a CPU scalar
# tensor and the mm/addmm path fails with a device mismatch (cuda:0 and cpu).
# Fails: CUDA, dynamic=True. Passes: dynamic=False; backend="aot_eager".
import torch

def fn(s, a, b):
    return torch.add(s, torch.matmul(a, b))

torch.manual_seed(0)
a = torch.randn(3, 4, dtype=torch.float64, device="cuda")
b = torch.randn(4, 5, dtype=torch.float64, device="cuda")
print("eager:", fn(1.7, a, b).sum().item())
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(1.7, a, b).sum().item())
