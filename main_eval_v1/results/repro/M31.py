# torch.compile (inductor, CUDA) raises RecursionError (maximum recursion depth exceeded) for a broadcast add,
# flattened, concatenated with zeros, sliced to the first element, concatenated with zeros again and sliced.
# Fails: CUDA, static or dynamic. Passes: CPU; a of shape (1, 1); without the add (a.reshape or a * 2);
# without either cat.
import torch
def f(a, b):
    t = torch.cat([(a + b).reshape(1, -1), torch.zeros(1, 10, device=a.device)], 1)
    return torch.cat([t[:, :1], torch.zeros(1, 9, device=a.device)], 1)[:, :1] + 1
dev = 'cuda'
a = torch.rand(20, 1, device=dev); b = torch.rand(1, 33, device=dev)
print("eager", f(a, b))
print("compiled", torch.compile(f)(a, b))
