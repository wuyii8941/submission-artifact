import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, b, a):
        flat = b.reshape(-1)
        return torch.remainder(flat + 1, a.shape[0] + 1)


b = torch.randint(0, 9, (4, 5), device="cuda", dtype=torch.int64)
a = torch.randint(1, 9, (7,), device="cuda", dtype=torch.int64)
ep = torch.export.export(M(), (b, a),
                         dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO}, {0: Dim.AUTO}),
                         strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
