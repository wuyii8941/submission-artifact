# avg_pool2d backward with ceil_mode=True and count_include_pad=True: Inductor's backward lowering divides the
# overhanging last window by the full kernel size, so the compiled input gradient differs from eager
# (forward is identical).
# Fails: CPU and CUDA, ceil_mode=True + count_include_pad=True. Passes: ceil_mode=False; count_include_pad=False.
import torch
import torch.nn.functional as F

def fn(x):
    return F.avg_pool2d(x, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=True)

torch.manual_seed(0)
x = torch.randn(1, 1, 8, 8, requires_grad=True)
go = torch.randn_like(fn(x))
ge, = torch.autograd.grad(fn(x), x, go)
gc, = torch.autograd.grad(torch.compile(fn, fullgraph=True)(x), x, go)
print("max |grad_eager - grad_compiled| =", (ge - gc).abs().max().item())
assert torch.allclose(ge, gc, atol=1e-5), "compiled gradient differs from eager"
