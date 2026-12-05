import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.randn(4, device="cuda")   # non-parameter buffer lives on the GPU

    def forward(self, x):
        return x + self.c


x = torch.randn(4, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
