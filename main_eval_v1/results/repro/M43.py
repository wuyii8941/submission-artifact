# Backward of ConvTranspose2d(128, 1, 2) under torch.compile on CUDA fails Inductor's stride check on
# convolution_backward: "expected size 128==128, stride 27==1 at dim=1; ..." (predicted contiguous grad_input,
# CUDA returns channels_last).
# Fails: in_channels 128 and 210 with out_channels=1. Passes: in_channels 16 or 64; forward only;
# torch._inductor.config.layout_optimization = False.
import torch

torch.manual_seed(0)
m = torch.nn.ConvTranspose2d(128, 1, 2).cuda()
x = torch.randn(1, 128, 3, 9, device="cuda", requires_grad=True)

def fn(t):
    return m(t) * 2

fn(x).sum().backward()
print("eager backward ok:", tuple(x.grad.shape))
torch.compile(fn)(x).sum().backward()
print("compiled backward ok")
