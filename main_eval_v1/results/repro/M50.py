# torch.roll on an unfold() view, dynamic=True, CUDA: Inductor fails with "AssertionError: -3"
# raised by PythonMod.eval on a negative literal while checking whether index expressions
# overflow int32 (simd_kernel_features.any_index_expr_overflows_int32).
# Fails: CUDA, dynamic=True. Passes: CPU; dynamic=False; roll without the unfold.
import torch

def fn(x):
    return torch.roll(x.unfold(1, 4, 3), shifts=2, dims=1)

torch.manual_seed(0)
x = torch.randn(4, 10, device="cuda")
print("eager:", fn(x).sum().item())
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x).sum().item())
