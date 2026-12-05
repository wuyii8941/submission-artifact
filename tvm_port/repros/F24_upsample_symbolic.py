import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)


x = torch.randn(2, 4, 12, 17, device="cuda")
dyn = ({d: torch.export.Dim.AUTO for d in range(4)},)
ep = torch.export.export(M(), (x,), dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
