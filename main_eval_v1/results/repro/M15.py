# torch.div(x, python_float) with a float64 CUDA tensor of shape (1,) and dynamic=True: the float scalar
# reaches the generated Triton kernel as a CPU tensor pointer -> "CUDA driver error: invalid argument"
# (cuPointerGetAttribute).
# Fails: CUDA, float64, shape (1,), dynamic=True. Passes: float32; shape (4,); dynamic=False.
import torch

def fn(x, s):
    return torch.div(x, s)

x = torch.randn(1, dtype=torch.float64, device="cuda")
print("eager:", fn(x, 0.37))
out = torch.compile(fn, dynamic=True, fullgraph=True)(x, 0.37)
torch.cuda.synchronize()
print("compiled:", out)
