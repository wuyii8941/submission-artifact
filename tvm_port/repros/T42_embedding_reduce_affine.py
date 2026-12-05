import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, ids):
        w = torch.ones((6, 4), dtype=torch.float64, device="cuda")
        return F.embedding(ids, w).sum(dim=1)


ids = torch.randint(0, 6, (5, 5, 18), device="cuda")
ep = torch.export.export(M(), (ids,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
    print([ln for ln in lines if ln.startswith("Error message:")][0])
