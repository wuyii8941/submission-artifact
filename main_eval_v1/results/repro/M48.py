# CUDA (cuDNN) conv_transpose2d returns a wrong value when the same problem is run first with one memory format and then
# with the other. The output has shape (N, 1, 1, 1) (C_out = 1, 1x1 output), which is both contiguous and channels_last.
# torch.compile surfaces it: Inductor's layout optimization runs this convolution with a channels_last input, so a compiled
# model returns the wrong value after the eager model has run the same convolution.
# Fails: CUDA/cuDNN, whichever memory format is used second (also with batch 2). Passes: torch.backends.cudnn.enabled = False;
# the same memory format twice; C_out = 2; a 2x2 output.
import torch
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.rand(1, 4, 3, 3, device="cuda")
w = torch.randn(4, 1, 1, 1, device="cuda")
expected = (x[0, :, 1, 1] * w[:, 0, 0, 0]).sum().item()   # kernel 1, padding 1: the single output is the centre pixel
y1 = F.conv_transpose2d(x, w, padding=1).item()
y2 = F.conv_transpose2d(x.contiguous(memory_format=torch.channels_last), w, padding=1).item()
print("expected:                       ", expected)
print("contiguous input (1st call):    ", y1)
print("channels_last input (2nd call): ", y2)
