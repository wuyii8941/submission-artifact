# F.multilabel_margin_loss on a 0-d input and 0-d target with reduction='none': eager returns a 0-d tensor,
# the compiled decomposition returns shape (1,).
# Fails: CPU and CUDA. Passes: 1-d/2-d inputs.
import torch
import torch.nn.functional as F

def fn(x, t):
    return F.multilabel_margin_loss(x, t, reduction="none")

x = torch.tensor(25.0, dtype=torch.float64)
t = torch.tensor(-1)
print("eager shape:", tuple(fn(x, t).shape))
print("compiled shape:", tuple(torch.compile(fn, fullgraph=True)(x, t).shape))
