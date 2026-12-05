import sys
sys.path[:0] = ["/data1/tzh/tvm_latest/python",
                "/data1/tzh/tvm_latest/3rdparty/tvm-tirx/python",
                "/data1/tzh/conda-envs/forkcert/lib/python3.11/site-packages"]
import torch
import torch.nn.functional as F
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return F.max_pool2d(x, 2, 3, 0, 1, ceil_mode=True)


x = torch.randn(2, 3, 9, 11, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
