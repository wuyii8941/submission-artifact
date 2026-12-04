# Inductor's attention fusion rewrites bmm -> (+ mask) -> softmax -> bmm into scaled_dot_product_attention although
# the mask broadcasts the scores to an extra dimension; compilation fails with
# "expand: the requested shape has too few dimensions!" (CUDA; on CPU a different assertion is raised).
# Passes: torch._inductor.config.pattern_matcher = False; a 2-d mask of shape (1, 4); without the softmax/second bmm.
import torch

def fn(query, key, value, attn_mask):
    q = query.view(4, -1, 2)
    k = key.reshape(4, -1, 2)
    v = value.reshape(4, -1, 2)
    w = torch.bmm(q, k.transpose(1, 2))
    w = w.view(2, 2, 4, -1) + attn_mask[:, None, None, :]   # attn_mask is 3-d -> scores become 5-d
    w = torch.softmax(w.view(4, 4, -1), dim=-1)
    return torch.bmm(w, v).view(2, 2, 4, 2)

torch.manual_seed(0)
args = [torch.randn(2, 2, 4, 2, device="cuda") for _ in range(3)] + [torch.randn(1, 1, 4, device="cuda")]
print("eager:", tuple(fn(*args).shape))
print("compiled:", tuple(torch.compile(fn)(*args).shape))
