import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, a, b):
        return torch.baddbmm(x, a, b, beta=1, alpha=1)


x = torch.randn(0, 5, 10, dtype=torch.float32, device="cuda")
a = torch.randn(0, 5, 5, dtype=torch.float32, device="cuda")
b = torch.randn(0, 5, 10, dtype=torch.float32, device="cuda")
ep = torch.export.export(M(), (x, a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
    print([ln for ln in lines if ln.startswith("Error message:")][0])
