# Complex torch.linalg.matrix_sqrth and torch.linalg.polar return wrong values when run through AOTAutograd
# (backend "aot_eager" or "inductor"); backend="eager" and plain eager are correct. Real dtypes are correct.
# Fails: CPU and CUDA, complex64. Passes: float32; backend="eager".
import torch

torch.manual_seed(0)
B = torch.randn(5, 5, dtype=torch.complex64)
A = B @ B.mH + torch.eye(5)               # Hermitian positive definite
r = torch.compile(torch.linalg.matrix_sqrth, fullgraph=True)(A)
print("matrix_sqrth: |eager^2 - A| =", (torch.linalg.matrix_sqrth(A) @ torch.linalg.matrix_sqrth(A) - A).abs().max().item(),
      " |compiled^2 - A| =", (r @ r - A).abs().max().item())
M = torch.randn(33, 2, dtype=torch.complex64)
U, H = torch.compile(torch.linalg.polar, fullgraph=True)(M)
print("polar: |U @ H - M| eager =", (torch.linalg.polar(M)[0] @ torch.linalg.polar(M)[1] - M).abs().max().item(),
      " compiled =", (U @ H - M).abs().max().item())
