# Eager CUDA F.hardswish / F.hardsigmoid on float64 tensors compute with a float32 constant (1/6), so results
# carry ~3e-7 absolute error (float32-level) while CPU eager and torch.compile give the exact float64 value.
# Here x = 10.64 > 3, where hardswish(x) must equal x exactly.
# Fails: CUDA eager, float64. Passes: CPU eager; torch.compile on CUDA.
import torch
import torch.nn.functional as F

x = torch.tensor([10.640336549828131, 4.1], dtype=torch.float64, device="cuda")
eager = F.hardswish(x)
compiled = torch.compile(F.hardswish, fullgraph=True)(x)
print("input:          ", x.tolist())
print("eager (cuda):   ", eager.tolist())
print("compiled (cuda):", compiled.tolist())
print("eager cpu:      ", F.hardswish(x.cpu()).tolist())
print("max |eager - x| =", (eager - x).abs().max().item())
