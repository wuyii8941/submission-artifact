import torch
import torch.nn.functional as F

def fn(x, w, b):
    return F.conv2d(x, w, b, stride=(3, 2), padding=(2, 1), groups=2, dilation=(4, 4))

x = torch.randn(4, 8, 30, dtype=torch.complex64, device="cuda", requires_grad=True)
w = torch.randn(2, 2, 3, 3, dtype=torch.complex64, device="cuda", requires_grad=True)
b = torch.randn(2, dtype=torch.complex64, device="cuda", requires_grad=True)
fn(x, w, b).real.sum().backward()
print("eager: ok")
torch.compile(fn, dynamic=False, fullgraph=True)(x, w, b).real.sum().backward()
print("compiled: ok")
