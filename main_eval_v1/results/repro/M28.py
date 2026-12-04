# Compiled backward of amax returns NaN gradients where eager's are finite.
# amax backward builds the mask (input == amax_output) from an input value that Inductor recomputes
# in the backward kernel; the recomputed value is not bitwise equal to the one used in the forward,
# so the mask is empty and the 0/0 normalisation yields NaN.
# Case 1 (float32, CUDA): group_norm(silu(x)).amax(dim=(2, 3)).
#   Passes: CPU; amax(-1) or amax() over all dims; group_norm(sin(x)); layer_norm instead of group_norm;
#   torch._inductor.config.emulate_precision_casts=True.
# Case 2 (float16, CPU and CUDA): sin(x).amax() over all elements. Passes: float32/bfloat16; amax(dim=1).
import torch
import torch.nn.functional as F

def f1(x):
    return F.group_norm(F.silu(x), 4).amax(dim=(2, 3))

def f2(x):
    return torch.sin(x).amax()

torch.manual_seed(0)
for name, f, x in (("fp32 cuda", f1, torch.randn(2, 12, 9, 11, device="cuda")),
                   ("fp16 cpu", f2, torch.randn(25, 4, dtype=torch.float16))):
    x.requires_grad_(True)
    ge, = torch.autograd.grad(f(x).sum(), x)
    gc, = torch.autograd.grad(torch.compile(f, fullgraph=True)(x).sum(), x)
    print(name, "eager NaN grads:", int(ge.isnan().sum()), "compiled NaN grads:", int(gc.isnan().sum()), "of", gc.numel())
