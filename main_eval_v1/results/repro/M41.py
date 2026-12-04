# torch.fft.ifft with n larger than the input size (padding via constant_pad_nd) on a non-contiguous complex input,
# dynamic=True with grad: the compiled graph's stride assertion fails
# ("expected size 5==5, stride 1==4 at dim=1 ... Error in op: aten.constant_pad_nd").
# Fails: CPU and CUDA, dynamic=True, requires_grad=True. Passes: static; no grad; contiguous input.
import torch

def fn(t):
    t = t.transpose(1, 2).contiguous().transpose(1, 2)   # non-contiguous layout, same values
    return torch.fft.ifft(t, n=10, dim=1, norm="ortho")

x = torch.randn(2, 5, 4, dtype=torch.complex64, requires_grad=True)
fn(x).abs().sum().backward()
print("eager: ok")
torch.compile(fn, dynamic=True, fullgraph=True)(x).abs().sum().backward()
print("compiled: ok")
