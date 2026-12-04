# On CUDA, torch.compile returns True/1 for a padded (out-of-bounds) element of a bool tensor when that element is
# read by a single-element kernel: the generated Triton code fills the masked-out bool load with True instead of False
# (`tl.where(mask, tl.load(in_ptr0 + (-4)), True)`), and the load itself is issued at a negative offset without a mask.
# Fails: CUDA, bool input, constant_pad_nd / F.unfold (im2col) with padding, reading a padded position.
# Passes: CPU; uint8 input; returning the whole padded tensor.
import torch
import torch.nn.functional as F

def fn(x):
    return F.pad(x, (1, 1, 1, 1))[0, 0, 0, 0].float()   # a padded position, must be 0

x = torch.zeros(1, 1, 3, 3, dtype=torch.bool, device="cuda")
print("eager:   ", fn(x).item())
print("compiled:", torch.compile(fn)(x).item())
