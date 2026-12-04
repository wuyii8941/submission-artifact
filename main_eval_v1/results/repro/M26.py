# avg_pool2d with a 1-element padding tuple: eager accepts it, the compiled backward lowering asserts len(padding) == 2.
# Fails: CPU and CUDA backward. Passes: padding=(1, 1).
import torch
import torch.nn.functional as F

def fn(x):
    return F.avg_pool2d(x, kernel_size=3, stride=1, padding=(1,))  # 1-element padding tuple

x = torch.randn(1, 1, 5, 5, requires_grad=True)
fn(x).sum().backward()
print("eager: ok")
torch.compile(fn)(x).sum().backward()
print("compiled: ok")
