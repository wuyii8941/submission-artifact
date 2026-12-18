import torch
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.rand(1, 4, 3, 3, device="cuda")
w = torch.randn(4, 1, 1, 1, device="cuda")
expected = (x[0, :, 1, 1] * w[:, 0, 0, 0]).sum().item()   # kernel 1, padding 1: the single output is the centre pixel
y1 = F.conv_transpose2d(x, w, padding=1).item()
y2 = F.conv_transpose2d(x.contiguous(), w, padding=1).item()
print("expected:                       ", expected)
print("contiguous input (1st call):    ", y1)
print("channels_last input (2nd call): ", y2)
