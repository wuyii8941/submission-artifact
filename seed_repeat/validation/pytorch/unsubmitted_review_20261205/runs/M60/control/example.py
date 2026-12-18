import torch._inductor.config as cfg
cfg.triton.nested_reduction = False
import torch

def f(x, other):
    y = x * x.square().mean(-1, keepdim=True).rsqrt()
    v = y.reshape(8, 4, 16)
    return torch._foreach_abs([other, v / v.abs().amax(-1, keepdim=True)])

x = torch.ones(8, 64, device="cuda")
other = torch.ones(2, device="cuda")
print("eager", [t.shape for t in f(x, other)])
print("compiled", [t.shape for t in torch.compile(f, fullgraph=True)(x, other)])
