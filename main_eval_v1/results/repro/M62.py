# Backward of a complex64 conv2d compiled with dynamic=True on CUDA: Inductor fails with
# "CantSplit: 2 not divisible by 2*(((s27 - 5)//3))*(((s53 + 5)//2)) - ..." while splitting iteration ranges.
# Fails: CUDA, complex64, dynamic=True, backward. Passes: float32; CPU; static; forward only.
import torch
import torch.nn.functional as F

def fn(x, w, b):
    return F.conv2d(x, w, b, stride=(3, 2), padding=(2, 1), groups=2, dilation=(4, 4))

x = torch.randn(4, 8, 30, dtype=torch.complex64, device="cuda", requires_grad=True)
w = torch.randn(2, 2, 3, 3, dtype=torch.complex64, device="cuda", requires_grad=True)
b = torch.randn(2, dtype=torch.complex64, device="cuda", requires_grad=True)
fn(x, w, b).real.sum().backward()
print("eager: ok")
torch.compile(fn, dynamic=True, fullgraph=True)(x, w, b).real.sum().backward()
print("compiled: ok")
