import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        t = torch.full((11,), 3, dtype=torch.int64)
        s = torch.full((), 1, dtype=torch.int32).item()
        return t + s


x = torch.ones(11, dtype=torch.int64, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
