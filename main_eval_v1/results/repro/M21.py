# invoke_quant_packed (private API, torch._higher_order_ops) under torch.compile(dynamic=True): backward fails with
# "'tuple' object has no attribute 'realize'". Fails: dynamic=True with grad.
import torch
from torch._higher_order_ops import invoke_quant_packed

def fn(x):
    return invoke_quant_packed(lambda t: (t.sin(),), x)[0]

x = torch.randn(2, requires_grad=True)
fn(x).sum().backward()
print("eager: ok")
torch.compile(fn, dynamic=True)(x).sum().backward()
print("compiled: ok")
