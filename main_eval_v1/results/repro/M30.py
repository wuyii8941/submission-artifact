# scaled_dot_product_attention on CUDA with head_dim == 1 and inputs requiring grad: when key or value is
# an intermediate produced by Inductor (here v * 2), the compiled graph fails with
# "RuntimeError: value: last dimension must be contiguous" (the size-1 last dim gets a stride != 1).
# Fails: CUDA, requires_grad=True, static or dynamic. Passes: CPU; no grad; q/k/v passed straight from inputs.
import torch
import torch.nn.functional as F

def fn(q, k, v):
    return F.scaled_dot_product_attention(q, k, v * 2)

q, k, v = [torch.randn(1, 2, 1, device="cuda", requires_grad=True) for _ in range(3)]
print("eager:", fn(q, k, v).flatten().tolist())
print("compiled:", torch.compile(fn, fullgraph=True)(q, k, v).flatten().tolist())
