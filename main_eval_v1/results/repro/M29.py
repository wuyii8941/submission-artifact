# A row max feeding a long zero-padded row (torch.cat with zeros), added to another row and reduced with amin, whose
# result is concatenated with zeros again: Inductor's scheduler (can_fuse_vertical) asserts
# "expected rnumel1 == 1 and rnumel2 != 1, got 1 and 1".
# Fails: CUDA, row lengths 65536 and 1048576. Passes: row length 4096.
import torch

N = 65536

def fn(a, b):
    m = torch.max(a, -1)[0].float().reshape(1, -1)
    y = torch.cat([m, torch.zeros(1, N - 1, device=a.device)], 1)
    r = (b + y).amin(-1).reshape(1, -1)
    return torch.cat([r, torch.zeros(1, 7, device=a.device)], 1)

a = torch.rand(1, N, dtype=torch.float16, device="cuda")
b = torch.rand(1, N, device="cuda")
print("eager:", fn(a, b)[0, :2])
print("compiled:", torch.compile(fn, fullgraph=True)(a, b)[0, :2])
