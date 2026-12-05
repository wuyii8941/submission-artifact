"""Value conditions: generic interesting-value classes for floating inputs.

  native   values as generated (randn)
  integer  integer-valued floats (round(4 * x)); exact quotients, ties, floor/trunc edges
  near_integer  integer-valued floats moved 1-16 ulps up or down: rounding boundaries
  special  ~5% of elements replaced by 0, -0.0, +-1, +-large, +-tiny, and rarely +-inf / nan
Applied to the storage base of every floating tensor argument, so strides,
offsets and overlap are preserved.  Deterministic in (kind, seed).
"""
import torch


def apply(args, kind, seed):
    if kind == 'native':
        return args
    g = torch.Generator(device='cuda').manual_seed(seed & 0x7fffffff)
    out = []
    done = set()
    for a in args:
        if isinstance(a, torch.Tensor) and a.is_floating_point():
            base = a._base if a._base is not None else a
            if id(base) not in done:
                done.add(id(base))
                with torch.no_grad():
                    if kind == 'integer':
                        base.copy_(torch.round(base.float() * 4).to(base.dtype))
                    elif kind == 'near_integer':
                        r = torch.round(base.float() * 4).to(base.dtype)
                        up = torch.rand(r.shape, generator=g, device=r.device) < 0.5
                        # ~1 ulp step valid for every float dtype (nextafter lacks half kernels)
                        eps = torch.finfo(base.dtype).eps
                        k = torch.randint(1, 17, r.shape, generator=g, device=r.device).float()
                        step = (r.abs().float().clamp_min(1.0) * eps * k).to(base.dtype)  # 1-16 ulps
                        moved = torch.where(up, r + step, r - step)
                        keep = torch.rand(r.shape, generator=g, device=r.device) < 0.25  # some stay exact
                        base.copy_(torch.where(keep, r, moved))
                    elif kind == 'special':
                        finfo = torch.finfo(base.dtype)
                        pool = torch.tensor([0.0, -0.0, 1.0, -1.0, finfo.max / 4, -finfo.max / 4,
                                             finfo.tiny, -finfo.tiny, 2.0 ** 20, float('inf'),
                                             float('-inf'), float('nan')], device=base.device)
                        w = torch.tensor([4, 2, 4, 4, 1, 1, 1, 1, 1, 0.25, 0.25, 0.25], device=base.device)
                        flat = base.reshape(-1) if base.is_contiguous() else None
                        if flat is not None and flat.numel():
                            mask = torch.rand(flat.shape, generator=g, device=base.device) < 0.05
                            idx = torch.multinomial(w, int(mask.sum()) or 1, replacement=True, generator=g)
                            flat[mask] = pool[idx[:int(mask.sum())]].to(base.dtype)
        out.append(a)
    return tuple(out)
