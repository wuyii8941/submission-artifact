import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, w, b):
        return F.group_norm(x, 1, weight=w, bias=b)


x = torch.randn(16, 11, dtype=torch.float16, device="cuda")
w = torch.randn(11, dtype=torch.float16, device="cuda")
b = torch.randn(11, dtype=torch.float16, device="cuda")
d = Dim.AUTO
ep = torch.export.export(M(), (x, w, b), dynamic_shapes=({0: d, 1: d}, {}, {}), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
