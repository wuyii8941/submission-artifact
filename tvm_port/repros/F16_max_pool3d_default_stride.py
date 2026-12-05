import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.max_pool3d(x, kernel_size=(3, 2, 3), stride=None,
                            padding=1, dilation=(1, 2, 1), ceil_mode=True)


x = torch.randn(1, 2, 6, 6, 6, device="cuda")
ep = torch.export.export(M(), (x,), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
