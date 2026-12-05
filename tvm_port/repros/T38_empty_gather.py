import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, idx):
        return torch.gather(x, 0, idx)


x = torch.ones((2, 2), dtype=torch.int8, device="cuda")
idx = torch.zeros((0, 2), dtype=torch.int64, device="cuda")
ep = torch.export.export(M(), (x, idx), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
