import torch
from torch.nn.functional import pad
for device in ('cpu', 'cuda'):
    x = torch.ones((1, 1, 3, 3), device=device, dtype=torch.bool)
    out = pad(x, (1, 1, 1, 1))
    print(device, out[0, 0, 0, 0].item(), out[0, 0, 2, 2].item())
