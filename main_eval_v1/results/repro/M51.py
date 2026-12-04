# On CUDA, Inductor folds an integer torch.fmod of compile-time constants with Python modulo semantics:
# fmod(3, -10) must be 3 (sign of the dividend), the generated Triton kernel stores the constant -7.
# Trigger: a constant tensor (torch.full) passed through cummax/cummin over a size-1 dim, then fmod by a
# negative Python int. int16/int32/int64 all fail.
# Fails: CUDA. Passes: CPU; the same ops on an input tensor; cummax over a dim of size > 1; positive divisor.
import torch

def fn():
    x = torch.full((1, 17), 3, dtype=torch.int64, device="cuda")
    return torch.fmod(torch.cummax(x, dim=0).values, -10)

print("eager:   ", fn()[0, :4].tolist())
print("compiled:", torch.compile(fn, fullgraph=True)()[0, :4].tolist())
