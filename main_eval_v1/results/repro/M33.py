# On CUDA, Inductor's float32 true division of integer tensors is not correctly rounded: 21 / -7 is computed
# slightly below -3, so floor() gives -4 (eager: -3).
# Fails: CUDA (also with emulate_precision_casts=True). Passes: CPU.
import torch

def fn(a, b):
    return (a / b).floor().to(torch.int64)

a = torch.tensor([21, 42, 49, 77], device="cuda")
b = torch.tensor([-7, -7, -7, -7], device="cuda")
print("eager:   ", fn(a, b).tolist())
print("compiled:", torch.compile(fn, fullgraph=True)(a, b).tolist())
