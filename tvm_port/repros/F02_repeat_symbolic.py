import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        flat = x.reshape(-1)
        n = flat.numel()
        # cycle an array of unknown length up to 7 elements
        return flat.repeat((7 + n - 1) // n)[:7]


x = torch.randn(5, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
