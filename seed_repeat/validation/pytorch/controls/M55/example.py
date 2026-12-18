import torch

def fn(q, k, v):
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    w = torch.softmax(((q / 0.03125) @ k.transpose(-2, -1)).float(), dim=-1).to(torch.float16)
    return (w @ v.to(w.dtype)).permute(0, 2, 1, 3)

q = torch.randn(2, 4, 16, 64)
k = torch.randn(2, 4, 16, 64)
v = torch.ones(2, 4, 16, 16, dtype=torch.float16)
print("eager:", tuple(fn(q, k, v).shape))
print("compiled:", tuple(torch.compile(fn)(q, k, v).shape))
