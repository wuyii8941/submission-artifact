# torch.arange(int64) * C with |C| > 2**31 on CUDA: Inductor folds the arange into the index expression
# (C * x0 + 1) but keeps int32 indexing, so Triton refuses to compile:
# "ValueError: Scalar 3000000000 is out of range for type int32". No int64 overflow is involved.
# Fails: CUDA, C = 3e9 or 1e12. Passes: C = 3; CPU.
import torch

def fn():
    a = torch.arange(8192, dtype=torch.int64, device="cuda")
    return a * 3000000000 + 1

print("eager:", fn()[:3].tolist())
print("compiled:", torch.compile(fn, fullgraph=True)()[:3].tolist())
