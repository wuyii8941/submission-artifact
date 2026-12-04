# torch.sgn applied to the output of a linear layer whose inputs require grad: AOTAutograd tracing fails with
# "AssertionError: Please convert all Tensors to FakeTensors first or instantiate FakeTensorMode with
# 'allow_non_fake_inputs'" (also with backend="aot_eager").
# Fails: CPU and CUDA, requires_grad=True. Passes: torch.sign instead of torch.sgn; no grad.
import torch

def fn(x, w, b):
    return torch.sgn(torch.nn.functional.linear(x, w, b))

x = torch.randn(118, requires_grad=True)
w = torch.randn(19, 118, requires_grad=True)
b = torch.full((19,), 0.832)
print("eager:", fn(x, w, b).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x, w, b).shape)
