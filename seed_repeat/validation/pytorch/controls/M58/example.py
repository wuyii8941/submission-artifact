import torch
from torch._inductor import config
def f():
    return torch.full((1,),1 - 2**-26,dtype=torch.float32).cumsum(0,dtype=torch.int32)
for on in (True,False):
    torch._dynamo.reset()
    with config.patch(pattern_matcher=on):
        print(on,f().tolist(),torch.compile(f)().tolist())
