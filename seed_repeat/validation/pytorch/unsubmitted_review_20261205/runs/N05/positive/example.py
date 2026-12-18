import torch
def f(x):
    s = torch.full((4, 3, 5), 3, dtype=torch.int16, device='cuda')[:, 0]
    return torch.where(torch.ones_like(x, dtype=torch.bool), True, torch.signbit(s))
x = torch.randn(4, 5, device='cuda')
print('eager', f(x).all().item())
try:
    print('compiled', torch.compile(f)(x).all().item())
except Exception as e:
    print('compiled FAILED:', [l for l in str(e).splitlines() if 'Error' in l][:1])
