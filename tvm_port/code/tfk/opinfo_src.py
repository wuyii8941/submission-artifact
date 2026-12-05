"""Second operator source: PyTorch's own OpInfo database (+ foreach + hop_db).

Programs are "sandwiches" (all parts generic, nothing names a known bug):
  producer  TorchFuzz subgraph (with the tfk condition layer) that computes the
            OpInfo sample's primary input tensor from fresh arguments, so the
            compiler can fuse producer ops into the operator's kernel;
  operator  the OpInfo op called with one of its own sample/reference inputs;
  consumer  none | pointwise epilogue | reduction over one dim | relu.

Conditions specific to this source: one dimension of the primary input may be
rescaled (value from the condition sampler, incl. the learned switch-point pool);
other tensor arguments sharing that dimension size at the same index are
rescaled with it.  Samples holding integer (index) tensors are never rescaled.
Legality is decided by eager execution in the worker, never assumed.

The emitted source reconstructs the sample deterministically through
``load_sample`` so every program is replayable from its text alone.
"""
import hashlib
import json
import os
import math
import random
import re

import torch

RANDOM_OPS = re.compile(r'(^|[._])(rand|randn|randint|bernoulli|normal|multinomial|poisson|uniform|'
                        r'exponential|geometric|cauchy|log_normal|dropout|fractional|rrelu)', re.I)
# Ops whose outputs are not unique (sign/phase/ordering freedom) cannot be
# compared elementwise between two correct implementations.
NONUNIQUE = re.compile(r'(^|\.)(svd\w*|eig\w*|qr|lu|lu_\w*|ldl\w*|householder\w*|lstsq|geqrf|ormqr|'
                       r'svd_lowrank|pca_lowrank|matrix_exp)$')
_DB = None


def _pydeps():
    import os
    import sys
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pydeps')
    if d not in sys.path:
        sys.path.append(d)


def database():
    """[(key, opinfo)] for every non-random op with CUDA support."""
    global _DB
    if _DB is not None:
        return _DB
    _pydeps()
    from torch.testing._internal.common_methods_invocations import op_db
    entries = [('op', o) for o in op_db]
    try:
        from torch.testing._internal import common_methods_invocations as cmi
        for name in ('foreach_unary_op_db', 'foreach_binary_op_db', 'foreach_pointwise_op_db',
                     'foreach_reduce_op_db', 'foreach_other_op_db'):
            entries += [('foreach', o) for o in getattr(cmi, name, [])]
    except Exception:
        pass
    try:
        from torch.testing._internal.hop_db import hop_db
        entries += [('hop', o) for o in hop_db]
    except Exception:
        pass
    out = []
    for src, o in entries:
        key = f'{src}:{o.name}:{o.variant_test_name}'
        if RANDOM_OPS.search(o.name) or NONUNIQUE.search(o.name):
            continue
        try:
            if not o.supported_dtypes('cuda'):
                continue
        except Exception:
            continue
        out.append((key, o))
    out.sort(key=lambda x: x[0])
    keys_file = os.environ.get('TFK_OPINFO_KEYS')  # TVM port: whitelist of entries whose ATen ops the backend supports
    if keys_file:
        keep = set(json.load(open(keys_file)))
        out = [x for x in out if x[0] in keep]
    _DB = out
    return _DB


def lookup(key):
    for k, o in database():
        if k == key:
            return o
    raise KeyError(key)


def _samples(o, dtype, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    gen = getattr(o, 'reference_inputs', None) or o.sample_inputs
    try:
        return list(gen('cuda', dtype, requires_grad=False))
    except Exception:
        torch.manual_seed(seed)
        return list(o.sample_inputs('cuda', dtype, requires_grad=False))


def _leaves(x, acc):
    if isinstance(x, torch.Tensor):
        acc.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _leaves(y, acc)
    elif isinstance(x, dict):
        for y in x.values():
            _leaves(y, acc)
    return acc


def _rescale(t, dim, old, new):
    if not isinstance(t, torch.Tensor) or t.dim() <= dim or t.shape[dim] != old:
        return t
    shape = list(t.shape)
    shape[dim] = new
    if t.is_floating_point() or t.is_complex():
        return torch.randn(shape, device=t.device, dtype=t.dtype)
    return t  # never invent integer/bool values


def _map(x, fn):
    if isinstance(x, torch.Tensor):
        return fn(x)
    if isinstance(x, tuple):
        return tuple(_map(y, fn) for y in x)
    if isinstance(x, list):
        return [_map(y, fn) for y in x]
    if isinstance(x, dict):
        return {k: _map(v, fn) for k, v in x.items()}
    return x


class Loaded:
    pass


def load_sample(key, dtype, seed, index, scale=None):
    """Rebuild (op, input, args, kwargs, tensors) deterministically."""
    o = lookup(key)
    dtype = getattr(torch, dtype.replace('torch.', '')) if isinstance(dtype, str) else dtype
    samples = _samples(o, dtype, seed)
    s = samples[index % len(samples)]
    inp, args, kwargs = s.input, tuple(s.args), dict(s.kwargs)
    if scale:
        dim, old, new = scale
        torch.manual_seed(seed + 17)
        f = lambda t: _rescale(t, dim, old, new)  # noqa: E731
        inp, args, kwargs = _map(inp, f), _map(args, f), _map(kwargs, f)
    L = Loaded()
    L.op, L.input, L.args, L.kwargs = o.op, inp, args, kwargs
    L.consts = []
    return L


# ------------------------------------------------------------- rendering

def _literal(v):
    try:
        text = repr(v)
        back = eval(text, {'torch': torch, 'inf': math.inf, 'nan': math.nan, 'slice': slice,
                           'Ellipsis': Ellipsis})
        if type(back) is type(v) and (back == v if not isinstance(v, float) or v == v else back != back):
            return text
    except Exception:
        pass
    return None


def render(v, names, consts, tensor_iter):
    if isinstance(v, torch.Tensor):
        return next(tensor_iter)
    if isinstance(v, tuple):
        inner = ', '.join(render(x, names, consts, tensor_iter) for x in v)
        return f'({inner},)' if len(v) == 1 else f'({inner})'
    if isinstance(v, list):
        return '[' + ', '.join(render(x, names, consts, tensor_iter) for x in v) + ']'
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):
        return '{' + ', '.join(f'{k!r}: ' + render(x, names, consts, tensor_iter) for k, x in v.items()) + '}'
    lit = _literal(v)
    if lit is not None:
        return lit
    consts.append(v)
    return f'_S.consts[{len(consts) - 1}]'


CONSUMERS = ('none', 'none', 'none', 'pointwise', 'reduce', 'relu',
             'torchfuzz', 'torchfuzz', 'torchfuzz', 'torchfuzz')


def relayout(t, kind, dim):
    """Layout condition on the operator's primary input, inside the program:
    'transpose' -> same values, non-contiguous strides; 'expand' -> stride-0
    broadcast view along `dim` (values replicated from index 0)."""
    if not isinstance(t, torch.Tensor) or t.dim() == 0:
        return t
    dim = dim % t.dim()
    if kind == 'transpose' and t.dim() >= 2:
        other = (dim + 1) % t.dim()
        return t.transpose(dim, other).contiguous().transpose(dim, other)
    if kind == 'expand' and t.shape[dim] > 1:
        return t.narrow(dim, 0, 1).expand(t.shape)
    return t


def adapt(out, size, dtype):
    """Generic bridge from an operator's output to a downstream argument spec:
    first tensor leaf, flattened, cycled/truncated to the element count, reshaped
    and cast.  (flatten/slice/view are themselves fusable compiler inputs.)"""
    while isinstance(out, (tuple, list)):
        out = out[0]
    n = 1
    for d in size:
        n *= d
    flat = out.reshape(-1)
    if flat.numel() == 0:
        return torch.zeros(size, dtype=dtype, device=out.device)
    if flat.numel() < n:
        flat = flat.repeat((n + flat.numel() - 1) // flat.numel())
    t = flat[:n].reshape(size)
    if t.is_complex() and not dtype.is_complex:
        t = t.real
    return t.to(dtype)


def generate(seed, params, hw_dtypes, producer_fn, consumer_fn=None):
    """Return (source, meta). producer_fn(spec_size, dtype, sub_seed) -> (body_lines, arg_lines, params, out_var) or None."""
    rng = random.Random(seed ^ 0x0F1F0)
    db = database()
    if params.get('opinfo_filter'):
        pat = re.compile(params['opinfo_filter'])
        db = [x for x in db if pat.search(x[0])]
        if not db:
            raise RuntimeError('opinfo_filter matches nothing: ' + params['opinfo_filter'])
    meta = {'source_kind': 'opinfo', 'tries': []}
    for attempt in range(8):
        key, o = db[rng.randrange(len(db))]
        dtypes = [d for d in o.supported_dtypes('cuda') if d in hw_dtypes or d == torch.complex64]
        if not dtypes:
            meta['tries'].append({'key': key, 'reject': 'no_dtype'})
            continue
        # Generic dtype prior (declared, not bug-specific): floating kernels dominate
        # Inductor codegen, so floats get most of the mass; ints/bool and complex keep a share.
        prior = {torch.float32: 0.35, torch.float16: 0.15, torch.float64: 0.15, torch.bfloat16: 0.05,
                 torch.complex64: 0.10}
        cand = sorted(dtypes, key=str)
        w = [prior.get(d, 0.25 / max(1, sum(1 for x in cand if x not in prior))) for d in cand]
        dtype = rng.choices(cand, w)[0]
        sseed = rng.randrange(1 << 30)
        try:
            samples = _samples(o, dtype, sseed)
        except Exception as exc:
            if 'Accelerator' in type(exc).__name__ or 'CUDA error' in str(exc):
                raise  # poisoned CUDA context: the worker must exit
            meta['tries'].append({'key': key, 'reject': f'samples:{type(exc).__name__}'})
            continue
        if not samples:
            meta['tries'].append({'key': key, 'reject': 'no_samples'})
            continue
        index = rng.randrange(len(samples))
        s = samples[index]
        tensors = _leaves((s.input, s.args, s.kwargs), [])
        if not tensors or max(t.numel() for t in tensors) > params.get('max_numel', 1 << 22):
            meta['tries'].append({'key': key, 'reject': 'no_tensor_or_big'})
            continue
        scale = None
        prim = s.input if isinstance(s.input, torch.Tensor) else None
        has_int = any(not (t.is_floating_point() or t.is_complex()) for t in tensors)
        if prim is not None and prim.dim() > 0 and not has_int and rng.random() < params.get('p_opinfo_scale', 0.5):
            from . import conditions
            st = conditions.ConditionState(sseed, params)
            dim = rng.randrange(prim.dim())
            old = prim.shape[dim]
            new = st.draw_dim(lambda: old, 'opinfo_scale')
            if new != old and old > 0 and prim.numel() // max(old, 1) * new <= params.get('max_numel', 1 << 22):
                scale = (dim, old, new)
        L = load_sample(key, str(dtype), sseed, index, scale)
        names, consts = [], []
        flat = _leaves((L.input, L.args, L.kwargs), [])
        tnames = [f't_{i}' for i in range(len(flat))]
        # producer for the primary input
        prod = None
        if isinstance(L.input, torch.Tensor) and L.input.numel() > 0 and \
                L.input.dtype in hw_dtypes and rng.random() < params.get('p_producer', 0.6):
            prod = producer_fn(tuple(L.input.shape), L.input.dtype, sseed)
        it = iter(tnames)
        call_inp = render(L.input, names, consts, it)
        call_args = ', '.join(render(a, names, consts, it) for a in L.args)
        call_kw = ', '.join(f'{k}=' + render(v, names, consts, it) for k, v in L.kwargs.items())
        params_list = list(tnames)
        body = []
        arg_lines = []
        if prod is not None:
            pbody, pargs, pparams, pout = prod[:4]
            body += pbody
            body.append(f'    t_0 = {pout}')
            params_list = pparams + tnames[1:]
            arg_lines += pargs
        layout = rng.choice(('none', 'none', 'transpose', 'expand'))
        if layout != 'none' and isinstance(L.input, torch.Tensor) and L.input.dim() > 0:
            body.append(f'    t_0 = relayout(t_0, {layout!r}, {rng.randrange(L.input.dim())})')
            meta['layout'] = layout
        call = ', '.join(x for x in (call_inp, call_args, call_kw) if x)
        body.append(f'    out = _S.op({call})')
        consumer = rng.choice(CONSUMERS)
        meta['consumer'] = consumer
        if consumer == 'pointwise':
            body.append('    out = out * 2 + 1 if isinstance(out, torch.Tensor) and out.is_floating_point() else out')
        elif consumer == 'relu':
            body.append('    out = torch.relu(out) if isinstance(out, torch.Tensor) and out.is_floating_point() else out')
        elif consumer == 'torchfuzz' and consumer_fn is not None and \
                (cons := consumer_fn(sseed ^ 0x5151)) is not None:
            cbody, cargs, cparams, cout, cops, cdraws, cspecs, fed = cons
            size, dt = cspecs[fed]
            body.append(f'    {fed} = adapt(out, {size}, {dt})')
            body += cbody
            body.append(f'    out = {cout}')
            params_list += [p for p in cparams if p != fed]
            arg_lines += cargs
            meta['consumer_ops'] = cops
        elif consumer == 'torchfuzz':
            meta['consumer'] = 'torchfuzz_unavailable'
        elif consumer == 'reduce':
            body.append('    out = out.sum(dim=-1) if isinstance(out, torch.Tensor) and out.dim() > 0 '
                        'and out.is_floating_point() else out')
        body.append('    return out')
        arg_names = (list(prod[2]) if prod is not None else []) + \
            [f'_S_t[{i}]' for i in range(len(flat)) if prod is None or i > 0] + \
            [p for p in params_list if p.startswith('c_')]
        lines = ['import torch', "torch.set_default_device('cuda')",
                 'torch._dynamo.config.capture_scalar_outputs = True',
                 'from tfk.opinfo_src import load_sample, _leaves, adapt, relayout',
                 f'_S = load_sample({key!r}, {str(dtype)!r}, {sseed}, {index}, {scale!r})',
                 '_S.consts = __CONSTS__',
                 '_S_t = _leaves((_S.input, _S.args, _S.kwargs), [])',
                 '',
                 f'def fuzzed_program({", ".join(params_list)}):'] + body + ['']
        lines += arg_lines
        lines.append('args = (' + ''.join(n + ', ' for n in arg_names) + ')')
        source = '\n'.join(lines) + '\n'
        source = source.replace('__CONSTS__', 'load_consts(_S)' if consts else '[]')
        if consts:
            source = source.replace('from tfk.opinfo_src import load_sample, _leaves, adapt, relayout',
                                    'from tfk.opinfo_src import load_sample, _leaves, adapt, load_consts')
        meta.update(key=key, dtype=str(dtype), sample_seed=sseed, sample_index=index, scale=scale,
                    producer=prod is not None, n_consts=len(consts),
                    ops=[key.split(':')[1]] + (prod[4] if prod is not None else []) + meta.get('consumer_ops', []),
                    condition_draws=(prod[5] if prod is not None else []),
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
        return source, meta
    raise RuntimeError('no admissible OpInfo sample after 8 draws: ' +
                       '; '.join(f"{t['key']}:{t['reject']}" for t in meta['tries']))


def load_consts(L):
    """Non-literal constants are re-derived by re-rendering the rebuilt sample."""
    consts = []
    it = iter(f't_{i}' for i in range(10 ** 6))
    render(L.input, [], consts, it)
    for a in L.args:
        render(a, [], consts, it)
    for v in L.kwargs.values():
        render(v, [], consts, it)
    return consts
