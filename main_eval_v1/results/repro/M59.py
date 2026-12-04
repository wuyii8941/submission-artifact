# torch.compile (inductor, CUDA) fails with "Cycle detected in memory planning".
# A row-centred tensor is consumed by a reduction directly and, through cat-with-zeros + reshape + slice,
# by a second reduction; the product is concatenated with another input.
# Passes (compiles): on CPU; without the final cat; without the mean subtraction; without the slice;
# without the cat/reshape of s. Same failure with TORCHINDUCTOR_MIX_ORDER_REDUCTION=0 or 1.
import torch
def f(x, pad):
    s = x - x.mean(-1, keepdim=True)
    s2 = torch.cat([s.reshape(1, -1), torch.zeros(1, 64, device=x.device)], 1).reshape(4, 32)
    a1 = s2[:2].view(2, 2, 16).sum(-1)
    a2 = s.view(2, 2, 16).abs().amax(-1)
    return torch.cat([(a2 * a1).reshape(1, -1), pad], 1)
dev = 'cuda'
x = torch.rand(2, 32, device=dev); pad = torch.zeros(1, 7, device=dev)
print("eager", f(x, pad).shape)
print("compiled", torch.compile(f)(x, pad).shape)
