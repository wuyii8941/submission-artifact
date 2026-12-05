import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, i, j):
        return x[None, None, i, j].permute(0, 1, 2, 4, 3, 5)


x = torch.randn(3, 5, 8, 8, device="cuda")
i = torch.arange(3, device="cuda").reshape(3, 1)
j = torch.arange(5, device="cuda").reshape(1, 5)
d = Dim.AUTO
ep = torch.export.export(
    M(), (x, i, j),
    dynamic_shapes=({0: d, 1: d, 2: d, 3: d}, {0: d}, {1: d}),
    strict=False,
)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
