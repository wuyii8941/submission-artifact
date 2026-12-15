"""Affected builds: PyTorch 2.16.0.dev20261125+cu132 and 2.16.0.dev20261130+cu132. CPU tensors.

Run against an affected build to observe the recorded behavior.
"""
import torch

def fn(x, mask):
    return torch.masked_select(x, mask)

torch.manual_seed(0)
x = torch.randn(10)
mask = torch.ones(3, 10, dtype=torch.bool)
print("eager:", fn(x, mask).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x, mask).shape)
