# torch.narrow with a 0-d CUDA tensor as start (capture_scalar_outputs=True): Dynamo fails with
# "PendingUnbackedSymbolNotFound: Pending unbacked symbols {u0} not in returned outputs", also with backend="eager".
# Fails: CUDA (static and dynamic). Passes: CPU tensors.
import torch
torch._dynamo.config.capture_scalar_outputs = True

def fn(x, start):
    return torch.narrow(x, -1, start, 10)

x = torch.randn(10, device="cuda")
start = torch.tensor(0, device="cuda")
print("eager:", fn(x, start).shape)
print("compiled:", torch.compile(fn, fullgraph=True)(x, start).shape)
