import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x):
        return torch.sign(x)


for name, x in (("bool", torch.tensor([True, False, True], device="cuda")),
                ("uint8", torch.tensor([0, 3, 7], dtype=torch.uint8, device="cuda"))):
    ep = torch.export.export(M(), (x,), strict=False)
    try:
        tvm.compile(from_exported_program(ep), target="cuda")
        print(f"{name}: COMPILE_OK")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e).splitlines()[0]}")
