import torch
def f(a, ref):
    d = ref.new_full((), -16, dtype=torch.int8)
    return torch.fmod(torch.div(a, d, rounding_mode='floor'), 6)
ref = torch.zeros(3, device='cuda', dtype=torch.int8)
for a in (9, 20):
    print('a', a, 'eager', f(a, ref).item(), 'compiled(dynamic)', torch.compile(f, dynamic=False)(a, ref).item(), '| floor(a/-16) =', a // -16, ', fmod(that, 6) =', __import__('math').fmod(a // -16, 6))
