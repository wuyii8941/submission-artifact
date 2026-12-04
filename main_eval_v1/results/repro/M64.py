# On CUDA with dynamic=True, Inductor evaluates the true division of symbolic sizes in float32 inside the Triton
# kernel (`tmp1 = (ks0 / 3).to(tl.float64)`: ks0 is an int64 kernel argument and int / int is float32 in Triton),
# so float64 code that uses a size ratio is only float32-accurate. F.interpolate (linear, bilinear, bicubic,
# trilinear; forward and backward) computes its scale this way.
# Fails: CUDA, float64, dynamic=True. Passes: dynamic=False; CPU.
import torch
import torch.nn.functional as F

def scale(t):
    return t * (t.shape[-1] / 3)

def resize(t):
    return F.interpolate(t, size=67, mode="linear", align_corners=False)

torch.manual_seed(0)
x = torch.randn(1, 1, 101, dtype=torch.float64, device="cuda") * 10
for fn in (scale, resize):
    ref = fn(x)
    for dynamic in (False, True):
        torch._dynamo.reset()
        d = (ref - torch.compile(fn, dynamic=dynamic)(x)).abs().max().item()
        print(f"{fn.__name__}: dynamic={dynamic}  max|eager - compiled| = {d:.1e}")
