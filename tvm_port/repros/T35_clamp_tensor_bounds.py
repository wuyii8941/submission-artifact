import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, lo):
        return torch.clamp(x, min=lo)


x = torch.randn(5, 24, 1, device="cuda")
lo = torch.randn(1, 1, 6, device="cuda")
ep = torch.export.export(M(), (x, lo), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
