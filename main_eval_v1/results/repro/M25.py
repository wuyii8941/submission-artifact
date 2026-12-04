# Inductor lowers torch.pow(int_tensor, n) with a SymInt exponent (dynamic=True) through the
# Tensor/Tensor overload: LoweringException "aten::pow() Expected a value of type 'Tensor' ... found type 'SymInt'".
# Fails: dynamic=True, integer base tensor, Python-int exponent. Passes: dynamic=False.
import torch

def fn(x, n):
    return torch.pow(x, abs(n))

x = torch.full((3,), 7, dtype=torch.int32)
print("eager:", fn(x, 3))
print("compiled:", torch.compile(fn, dynamic=True, fullgraph=True)(x, 3))
