# torch.compile returns a wrong result for torch.full(..., dtype=float32/float16).cumsum(dim, dtype=<integer>) when the
# fill value rounds up to an integer in the tensor's float dtype: Inductor's post-grad pattern pointless_cumsum_replacement
# converts the raw Python fill value with int() (0.9999999993 -> 0) instead of the value full() stored (1.0).
# Fails: CPU and CUDA, float32 and float16 (e.g. 0.9999 in float16). Passes on CPU: torch._inductor.config.pattern_matcher = False;
# a fill value that is exact in the dtype; cumsum without an integer dtype.
import torch

def fn():
    return torch.full((4,), 0.9999999993, dtype=torch.float32).cumsum(0, dtype=torch.int32)

print("eager:   ", fn().tolist())                  # [1, 2, 3, 4]  (float32(0.9999999993) == 1.0)
print("compiled:", torch.compile(fn)().tolist())   # [0, 0, 0, 0]
