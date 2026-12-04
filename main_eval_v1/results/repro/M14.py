# A data-dependent (unbacked) size that is 1 at runtime is broadcast against a size-N tensor
# (capture_scalar_outputs / dynamic output shape ops): eager broadcasts, compile fails
# ("expected size 1==N" in Inductor, runtime assertion "u0 >= N" with backend="eager").
import torch
torch._dynamo.config.capture_scalar_outputs = True

def fn(x, y, mask):
    return x + torch.masked_select(y, mask)

x = torch.randn(8)
y = torch.zeros(1)
mask = torch.ones(1, dtype=torch.bool)
print("eager:", fn(x, y, mask))
print("compiled:", torch.compile(fn, fullgraph=True)(x, y, mask))
