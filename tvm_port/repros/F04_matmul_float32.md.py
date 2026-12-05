import torch
import torch.nn.functional as F
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


a = torch.randn(2, 3, dtype=torch.float64, device="cuda")
b = torch.randn(3, 21, dtype=torch.float64, device="cuda")
ep = torch.export.export(M(), (a, b), strict=False)
print("imported return type:", from_exported_program(ep)["main"].ret_ty)


class N(torch.nn.Module):
    def forward(self, a, b):
        m = torch.matmul(a, b)
        return F.layer_norm(m, (21,), torch.full((21,), 1.0, dtype=torch.float64, device="cuda"))


ep2 = torch.export.export(N(), (a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep2), target="cuda")
except Exception as e:
    print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
