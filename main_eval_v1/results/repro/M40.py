# A float from Tensor.item() (capture_scalar_outputs=True) used in the forward, output multiplied by a
# grad-requiring tensor, dynamic=True: the compiled backward references the unbacked symbol (zuf0),
# which is not bound in the backward graph -> NameError when backward runs.
# Fails: CPU and CUDA. Passes when the item() value only feeds integer tensors whose result is saved.
import torch
torch._dynamo.config.capture_scalar_outputs = True

def fn(x, s, w):
    return torch.copysign(x, 1.5 * s.item()) * w

x = torch.randn(8, requires_grad=True)
s = torch.tensor(1.0)
w = torch.tensor(1.0, requires_grad=True)
print("eager grad:", torch.autograd.grad(fn(x, s, w).sum(), w))
out = torch.compile(fn, dynamic=True, fullgraph=True)(x, s, w)
print("compiled grad:", torch.autograd.grad(out.sum(), w))
