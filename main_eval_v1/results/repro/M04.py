# torch.as_strided_copy / as_strided on a tensor whose layout is non-contiguous (transposed), with a storage_offset:
# eager interprets size/stride/offset relative to the real storage of the input; the compiled graph uses a
# different (contiguous) storage, so the selected elements differ.
# Fails: CPU and CUDA. Passes: contiguous input.
import torch

def fn(t):
    t = t.transpose(0, 1).contiguous().transpose(0, 1)   # same values, column-major storage
    return torch.as_strided_copy(t, (2, 2), (1, 2), storage_offset=1)

x = torch.arange(12.0).reshape(3, 4)
print("eager:   ", fn(x).tolist())
print("compiled:", torch.compile(fn, fullgraph=True)(x).tolist())
