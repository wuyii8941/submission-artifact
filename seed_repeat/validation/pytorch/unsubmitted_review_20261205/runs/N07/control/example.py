import torch
def f(s, e):
    return torch.logspace(s, e, 4, 3.0, dtype=torch.float64, device='cuda').round().long()
s = torch.tensor(1, device='cuda'); e = torch.tensor(4, device='cuda')
print('tensor endpoints: eager', f(s, e).tolist(), 'compiled', torch.compile(f)(s, e).tolist())
g = lambda: torch.logspace(1, 4, 4, 3.0, dtype=torch.float64, device='cuda').round().long()
torch._dynamo.reset()
print('python endpoints: eager', g().tolist(), 'compiled', torch.compile(g)().tolist(), 'exact', [3**k for k in range(1, 5)])
