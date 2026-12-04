# A row-normalised tensor (x * rsqrt(mean(x^2))) reshaped into groups, divided by its per-group abs-max, and passed
# together with another tensor to torch._foreach_abs: Inductor's scheduler (staged-reduction fusion planning,
# StagedReductionPlan.plan_from_topology) unpacks the foreach node's group as (numel, rnumel) and fails with
# "ValueError: not enough values to unpack (expected 2, got 1)".
# Fails: CUDA (sizes 8x64, 32x256, 128x2048). Passes: CPU; without the rsqrt(mean(x^2)) normalisation.
import torch

def fn(x, other):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))
    v = y.view(8, 4, 16)
    q = (v / v.abs().amax(-1, keepdim=True)).view(8, 64)
    return torch._foreach_abs([other, q])

x = torch.randn(8, 64, device="cuda")
other = torch.randn(4, 4, device="cuda")
print("eager:", [t.shape for t in fn(x, other)])
print("compiled:", [t.shape for t in torch.compile(fn, fullgraph=True)(x, other)])
