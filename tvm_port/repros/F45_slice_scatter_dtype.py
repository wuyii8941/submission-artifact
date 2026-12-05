import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, s):
        return torch.slice_scatter(x, s, 0, 1, 3)


x = torch.zeros(6, dtype=torch.float32, device="cuda")
s = torch.ones(2, dtype=torch.float16, device="cuda")
ep = torch.export.export(M(), (x, s), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
