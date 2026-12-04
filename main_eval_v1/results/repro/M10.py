# torch.view_copy on an expanded (zero-stride) tensor: eager copies then views; the compiled graph tries to view
# the expanded tensor directly and fails ("ValueError: Cannot view a tensor with shape [50, 5] and strides (0, 1)").
# Fails: CPU and CUDA. Passes: transposed (non-expanded) input.
import torch

def fn(x):
    x = x.narrow(0, 0, 1).expand(x.shape)
    return torch.view_copy(x, (5, -1))

x = torch.randn(50, 5)
print("eager:", fn(x).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x).shape)
