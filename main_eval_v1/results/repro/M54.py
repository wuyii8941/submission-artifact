# torch.take on a 0-d tensor that is produced inside the graph (here tan(x)) with a 0-d index: Inductor's lowering of
# the resulting select.int on a 0-d view raises "LoweringException: NotImplementedError: View".
# Fails: CPU and CUDA, float16/float32. Passes: take on a 0-d graph input (no producer op); 1-element index of shape (1,).
import torch

def fn(x, idx):
    return torch.take(torch.tan(x), idx)

x = torch.tensor(-0.03)
idx = torch.tensor(0)
print("eager:", fn(x, idx))
print("compiled:", torch.compile(fn, fullgraph=True)(x, idx))
