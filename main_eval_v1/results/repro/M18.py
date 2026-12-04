# F.soft_margin_loss with a float16 input and a float32 target (reduction='none'): eager and aot_eager return
# float16, Inductor returns float32.
# Fails: CPU and CUDA. Passes: input and target of the same dtype.
import torch
import torch.nn.functional as F

def fn(x, y):
    return F.soft_margin_loss(x, y, reduction="none")

x = torch.randn(5).half()
y = torch.sign(torch.randn(5))
print("eager dtype:", fn(x, y).dtype)
print("compiled dtype:", torch.compile(fn, fullgraph=True)(x, y).dtype)
