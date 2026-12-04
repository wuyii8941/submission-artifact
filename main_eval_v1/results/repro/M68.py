# torch.pow(python_int, integer_tensor) with a non-contiguous (transposed) exponent tensor: the compiled graph's
# stride assertion fails ("AssertionError: expected size 2==2, stride 3==1 at dim=1 ... Error in op: aten.pow.Scalar"),
# i.e. the fake/meta output strides of pow.Scalar differ from the real kernel's.
# Fails: CPU and CUDA, int32/int64 exponent, integer base. Passes: float exponent; float base (2.5); contiguous input.
import torch

def fn(x):
    return torch.pow(2, x)

x = torch.randint(1, 4, (4, 3, 2)).transpose(1, 2)
print("eager:", fn(x).shape, fn(x).stride())
print("compiled:", torch.compile(fn, fullgraph=True)(x).shape)
