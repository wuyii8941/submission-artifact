import os
os.environ['TORCHINDUCTOR_NESTED_REDUCTION']='0'
import torch

def fn(x, other):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))
    v = y.view(8, 4, 16)
    q = (v / v.abs().amax(-1, keepdim=True)).view(8, 64)
    return torch._foreach_abs([other, q])

x = torch.randn(8, 64, device="cuda")
other = torch.randn(4, 4, device="cuda")
print("eager:", [t.shape for t in fn(x, other)])
print("compiled:", [t.shape for t in torch.compile(fn, fullgraph=True)(x, other)])
