import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, a, b):
        return torch.cat([a, b], dim=0)


a = torch.randn(2, 3, dtype=torch.float32, device="cuda")
b = torch.randn(2, 3, dtype=torch.float16, device="cuda")
ep = torch.export.export(M(), (a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
