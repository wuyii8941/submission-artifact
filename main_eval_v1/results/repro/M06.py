# Eager CUDA backward of F.interpolate(mode='nearest', scale_factor=0.6, recompute_scale_factor=False) routes
# gradients to different input positions than its own forward selected, so it disagrees with CPU eager and with
# torch.compile (which matches CPU). Eager-side CUDA kernel defect.
# Fails: CUDA eager backward (float32/float16, 1-d lengths 100 and 2541). Passes: CPU; compiled on CUDA.
import torch
import torch.nn.functional as F

def fn(x):
    return F.interpolate(x, scale_factor=0.6, mode="nearest", recompute_scale_factor=False)

torch.manual_seed(0)
x = torch.randn(1, 1, 100, requires_grad=True)
go = torch.randn_like(fn(x))
g_cpu, = torch.autograd.grad(fn(x), x, go)
xc = x.detach().cuda().requires_grad_(True)
g_cuda, = torch.autograd.grad(fn(xc), xc, go.cuda())
g_comp, = torch.autograd.grad(torch.compile(fn, fullgraph=True)(xc), xc, go.cuda())
print("max |cpu - cuda eager|    =", (g_cpu - g_cuda.cpu()).abs().max().item())
print("max |cpu - cuda compiled| =", (g_cpu - g_comp.cpu()).abs().max().item())
