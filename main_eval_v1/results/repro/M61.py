# Backward of F.max_unpool2d/3d followed by a slice of the flattened output, compiled with dynamic=True:
# Inductor's scheduler fails with "AssertionError: topological sort did not consume all nodes".
# Fails: CPU (and CUDA), dynamic=True, slice of the output. Passes: dynamic=False; using the whole output;
# a (1, 1, 6, 5) input.
import torch
import torch.nn.functional as F

def fn(x, idx):
    return F.max_unpool2d(x, idx, 2, output_size=(6, 6)).reshape(-1)[:1]

torch.manual_seed(0)
pooled, idx = F.max_pool2d(torch.randn(2, 3, 6, 6), 2, return_indices=True)
x = pooled.detach().clone().requires_grad_(True)
fn(x, idx).sum().backward()
print("eager: ok")
x = pooled.detach().clone().requires_grad_(True)
torch.compile(fn, dynamic=True, fullgraph=True)(x, idx).sum().backward()
print("compiled: ok")
