# torch.searchsorted with a sorter on a column-major (transposed) sorted_sequence: Inductor's kernel reads past the
# end of the sorter (illegal memory access / wrong result). Fails: CUDA compiled. Passes: eager; contiguous sequence.
import torch

def fn(seq, v, sorter):
    return torch.searchsorted(seq, v, sorter=sorter)

n = 10
seq = torch.randn(n, n, device="cuda").t().contiguous().t()  # column-major: strides (1, 10)
v = torch.randn(n, n, device="cuda")
# A valid sorter (argsort of each row). It is stored at the start of a larger
# buffer so that reads past its end hit large values deterministically,
# instead of whatever the caching allocator happens to put next to it.
buf = torch.full((n * n + 1024,), 2**40, dtype=torch.int64, device="cuda")
buf[: n * n] = torch.argsort(seq, dim=-1).flatten()
sorter = buf[: n * n].view(n, n)

ref = fn(seq, v, sorter)
torch.cuda.synchronize()
print("eager: ok")
out = torch.compile(fn, fullgraph=True)(seq, v, sorter)
torch.cuda.synchronize()
print("compiled: ok, equal =", torch.equal(out, ref))
