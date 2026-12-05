import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, w):
        return F.conv2d(x, w, None, stride=1, padding=1, groups=x.shape[1])


x = torch.randn(2, 8, 24, 24, device="cuda")
w = torch.randn(8, 1, 3, 3, device="cuda")
dyn = ({d: torch.export.Dim.AUTO for d in range(4)}, {})
ep = torch.export.export(M(), (x, w), dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
