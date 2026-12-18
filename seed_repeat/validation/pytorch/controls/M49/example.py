import torch
for m in (torch.ones((),dtype=torch.float16),torch.ones((1,1),dtype=torch.float32)):
    v=torch.ones(1,dtype=torch.float16)
    print(m.shape, m.dtype, torch.addr(m,v,v).dtype, torch.compile(torch.addr)(m,v,v).dtype)
