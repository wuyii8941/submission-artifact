import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return x.reshape(5, 1)


x = torch.randn(5, device="cuda")
# Dim.AUTO on the one dimension; the literal reshape size pins the symbol to 5
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
