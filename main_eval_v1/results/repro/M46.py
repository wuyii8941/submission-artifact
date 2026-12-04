# F.instance_norm with running statistics, called inside torch.inference_mode() within a compiled function on CUDA:
# compilation fails with "AssertionError: n=copy__1, n.args[0]=repeat_..., placeholders={...}" (the in-place update
# of the running stats through a repeat() view is not handled).
# Fails: CUDA. Passes: CPU; same call without inference_mode inside the compiled function.
import torch
import torch.nn.functional as F

def fn(x, rm, rv, w, b):
    with torch.inference_mode():
        return F.instance_norm(x, running_mean=rm, running_var=rv, weight=w, bias=b, momentum=0.0)

args = [torch.randn(3, 2, 4, device="cuda")] + [torch.rand(2, device="cuda") for _ in range(4)]
print("eager:", fn(*args).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(*args).shape)
