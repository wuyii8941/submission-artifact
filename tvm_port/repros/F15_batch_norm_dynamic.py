import torch
from torch.export import Dim
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, mean, var, weight, bias):
        return torch.nn.functional.batch_norm(x, mean, var, weight, bias, training=False)


x = torch.randn(10, 17, device="cuda")
args = (x, torch.randn(17, device="cuda"), torch.rand(17, device="cuda") + 1,
        torch.randn(17, device="cuda"), torch.randn(17, device="cuda"))
dyn = ({0: Dim.AUTO, 1: Dim.AUTO}, None, None, None, None)
ep = torch.export.export(M(), args, dynamic_shapes=dyn, strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {e}")
