import sys
sys.path[:0] = ["/data1/tzh/tvm_latest/python",
                "/data1/tzh/tvm_latest/3rdparty/tvm-tirx/python",
                "/data1/tzh/conda-envs/forkcert/lib/python3.11/site-packages"]
import torch
import tvm
from torch.export import Dim
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        n = x.shape[0]
        k = (n + 1) // 2
        a = x.narrow(0, 0, k)
        b = x.narrow(0, n - k, k)
        return (a * 2.0, torch.tanh(b) + 1.0)


x = torch.randn(9, 12, device="cuda")
ep = torch.export.export(M(), (x,), dynamic_shapes=({0: Dim.AUTO},), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
