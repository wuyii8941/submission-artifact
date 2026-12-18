import sys, torch
import torch._inductor.config as cfg
if len(sys.argv) > 1 and sys.argv[1] == 'nofold':
    cfg.joint_graph_constant_folding = False
def f(x):
    flat = torch.ones_like(x, dtype=torch.bool).reshape(-1)
    return flat.repeat(23 // flat.numel() + 1)
x = torch.randn(3, 3, device='cuda')
print('eager', f(x).shape)
try:
    print('compiled', torch.compile(f, dynamic=True)(x).shape)
except Exception as e:
    print('compiled FAILED:', [l for l in str(e).splitlines() if 'Error' in l][:1])
