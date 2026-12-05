import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, b):
        return torch.chunk(b, 2, dim=1)[0].expand(16, 16, 17)


b = torch.ones(1, 2, 1, dtype=torch.float64, device="cuda")
ep = torch.export.export(M(), (b,), dynamic_shapes=({1: torch.export.Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
