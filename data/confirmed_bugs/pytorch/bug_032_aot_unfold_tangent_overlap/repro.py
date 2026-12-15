"""Affected builds: PyTorch 2.16.0.dev20261125+cu132 and 2.16.0.dev20261130+cu132. CPU tensors.

Run against an affected build to observe the recorded behavior.
"""
import torch

def f(x):
    return (2 * x).unfold(0, 2, 1)

x = torch.zeros(3, requires_grad=True)
weights = torch.tensor([[1., 2.], [3., 4.]])
for label, fn in [("eager", f), ("aot_eager", torch.compile(f, backend="aot_eager"))]:
    print(label, torch.autograd.grad(fn(x), x, weights)[0].tolist())
