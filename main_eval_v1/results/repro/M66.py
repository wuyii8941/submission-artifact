# Backward of torch.linalg.solve_triangular on complex64 inputs under torch.compile: the compiled backward's stride
# assertion fails ("expected size 3==3, stride 3==1 at dim=1; ...").
# Fails: CPU and CUDA, complex64, requires_grad=True (static and dynamic). Passes: float32; no grad.
import torch

def fn(A, B):
    return torch.linalg.solve_triangular(A, B, upper=False)

torch.manual_seed(0)
A = (torch.randn(2, 3, 3, dtype=torch.complex64).tril() + 3 * torch.eye(3)).requires_grad_(True)
B = torch.randn(2, 3, 3, dtype=torch.complex64, requires_grad=True)
fn(A, B).real.sum().backward()
print("eager: ok")
torch.compile(fn, fullgraph=True)(A, B).real.sum().backward()
print("compiled: ok")
