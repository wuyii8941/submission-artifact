"""Affected builds: PyTorch 2.16.0.dev20261125+cu132 and 2.16.0.dev20261130+cu132. CUDA float64 tensors; Tesla T4 in the original report.

Run against an affected build to observe the recorded behavior.
"""
import torch
from torch.nn import functional as F

def resize(x):
    return F.interpolate(x, size=67, mode="linear", align_corners=False)

x = torch.zeros((1, 1, 101), dtype=torch.float64, device="cuda")
x[0, 0, 93] = -48
x[0, 0, 94] = 19
for label, f in [("eager", resize), ("static", torch.compile(resize, dynamic=False)),
                 ("dynamic", torch.compile(resize, dynamic=True))]:
    y = f(x)[0, 0, 62]
    print(label, y.item(), flush=True)
    torch.testing.assert_close(y, torch.zeros_like(y))
