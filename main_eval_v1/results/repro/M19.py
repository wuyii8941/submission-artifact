# F.huber_loss with a float16 input and a float32 target (reduction='none'): eager and aot_eager return
# float16, Inductor returns float32.
# Fails: CPU and CUDA. Passes: input and target of the same dtype.
import torch
import torch.nn.functional as F

def fn(x, t):
    return F.huber_loss(x, t, reduction="none", delta=0.5)

x = torch.randn(29).half()
t = torch.randn(1)
print("eager dtype:", fn(x, t).dtype)
print("compiled dtype:", torch.compile(fn, fullgraph=True)(x, t).dtype)
