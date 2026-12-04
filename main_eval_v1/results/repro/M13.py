# torch.cov with fweights (and aweights) under torch.compile(dynamic=True): Dynamo's fake-tensor propagation of
# the cov decomposition fails ("RuntimeError when making fake tensor call"), also with backend="eager";
# eager mode returns the result.
# Fails: dynamic=True, fweights given. Passes: dynamic=False; no weights.
import torch

def fn(x, fw, aw):
    return torch.cov(x, correction=2, fweights=fw, aweights=aw)

x = torch.randn(2, 3)
fw = torch.tensor([2, 6, 2], dtype=torch.int32)
aw = torch.rand(3)
print("eager:", fn(x, fw, aw))
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x, fw, aw))
