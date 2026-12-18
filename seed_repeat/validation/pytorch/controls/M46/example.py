import torch
import torch.nn.functional as F

def fn(x, rm, rv, w, b):
    with torch.no_grad():
        return F.instance_norm(x, running_mean=rm, running_var=rv, weight=w, bias=b, momentum=0.0)

args = [torch.randn(3, 2, 4, device="cuda")] + [torch.rand(2, device="cuda") for _ in range(4)]
print("eager:", fn(*args).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(*args).shape)
