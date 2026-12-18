import torch

def fn(A, B):
    return torch.linalg.solve_triangular(A, B, upper=False)

torch.manual_seed(0)
A = (torch.randn(2, 3, 3, dtype=torch.float32).tril() + 3 * torch.eye(3)).requires_grad_(True)
B = torch.randn(2, 3, 3, dtype=torch.float32, requires_grad=True)
fn(A, B).real.sum().backward()
print("eager: ok")
torch.compile(fn, fullgraph=True)(A, B).real.sum().backward()
print("compiled: ok")
