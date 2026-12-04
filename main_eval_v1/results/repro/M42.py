# F.interpolate(mode="bicubic", antialias=True, scale_factor=...) with dynamic=True fails with
# "isIntList() INTERNAL ASSERT FAILED ... Expected IntList but got GenericList" (symbolic output size).
# Fails: dynamic=True with an input that requires grad (CPU and CUDA). Passes: dynamic=False; requires_grad=False.
import torch
import torch.nn.functional as F

def fn(x):
    return F.interpolate(x, scale_factor=0.6, mode="bicubic", antialias=True, align_corners=False)

x = torch.randn(2, 4, 13, 11, requires_grad=True)
print("eager:", fn(x).shape)
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x).shape)
