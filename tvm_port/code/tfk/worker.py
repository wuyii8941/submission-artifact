"""Long-lived execution worker (one per GPU slot).

Protocol: one JSON task per stdin line, one JSON result per stdout line.
The supervisor enforces wall-clock timeouts by killing and respawning the
worker; the worker exits by itself after a CUDA fault (poisoned context) or
after ``--recycle`` tasks.  Fresh-process confirmation of any alarm is done
separately by ``replay.py``; nothing in this process is a final verdict.

Per task:
  1. generate the program (TorchFuzz + condition layer) from (seed, params)
  2. build inputs; eager forward (domain gate: an eager failure rejects the
     program before any compilation)
  3. compile (fullgraph) under the task's execution context, observe kernels
  4. compare forward, then gradients (and second-order gradients in the
     double_backward context) against eager, judged relative to an fp64 eager
     reference when one exists
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
os.environ.setdefault('TORCHINDUCTOR_FX_GRAPH_CACHE', '0')
os.environ.setdefault('TORCHINDUCTOR_AUTOGRAD_CACHE', '0')

import torch  # noqa: E402

from . import generate, observe  # noqa: E402

TIE_SENSITIVE = ('argsort', 'argmax', 'argmin', 'sort', 'topk', 'mode', 'median', 'unique',
                 'max', 'min', 'cummax', 'cummin', 'nonzero', 'masked_select')
# Relative tolerance (vs fp64 reference scale) per dtype when the fp64 multiplier test applies.
TOL = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 1e-5, torch.float64: 1e-9,
       torch.complex64: 1e-5, torch.complex128: 1e-9}
NO_REF_TOL = {torch.float16: (1e-2, 1e-2), torch.bfloat16: (5e-2, 5e-2),
              torch.float32: (1e-4, 1e-3), torch.float64: (1e-8, 1e-7)}
UNSUPPORTED_MARKERS = ('BF16 is not supported', 'torch._dynamo.exc.Unsupported', 'Unsupported:',
                       'UserError', 'GuardOnDataDependentSymNode', 'data-dependent',
                       'Could not guard on data-dependent', 'DynamicOutputShapeException',
                       'out of memory', 'OutOfMemoryError',
                       'does not currently support double backward',
                       # higher-order-op body changes a carried value's dtype/shape (user contract)
                       "to have same metadata but found:\npair[0] differ in 'dtype",
                       "differ in 'dtype: ", "differ in 'shape: ")


# ----------------------------------------------------------------- inputs

def _leaf(arg, requires_grad, dtype=None):
    """Fresh copy of an argument preserving size/stride/offset (incl. overlap)."""
    if not isinstance(arg, torch.Tensor):
        return arg, None
    base = arg._base if arg._base is not None else arg
    nb = base.detach().clone()
    if dtype is not None and nb.is_floating_point():
        nb = nb.to(dtype)
    elif dtype is not None and nb.is_complex():
        nb = nb.to(torch.complex128)
    grad = requires_grad and (nb.is_floating_point() or nb.is_complex())
    if grad:
        nb.requires_grad_(True)
    if arg._base is None:
        view = nb
    else:
        view = torch.as_strided(nb, arg.size(), arg.stride(), arg.storage_offset())
    return view, (nb if grad else None)


def make_inputs(args, requires_grad, dtype=None):
    views, leaves = [], []
    for a in args:
        v, l = _leaf(a, requires_grad, dtype)
        views.append(v)
        if l is not None:
            leaves.append(l)
    return views, leaves


def tensors_of(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in tensors_of(o)]
    return []


# ----------------------------------------------------------------- compare

def _finite_scale(t):
    f = t[torch.isfinite(t)]
    return float(f.abs().max()) if f.numel() else 0.0


_PRECISION_ORDER = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
_LOWEST = {'v': None}


def lowest_float_in(source):
    """Lowest floating precision named in the program text (bounds achievable accuracy)."""
    for name, dt in (('bfloat16', torch.bfloat16), ('float16', torch.float16), ('half', torch.float16),
                     ('float32', torch.float32)):
        if f'torch.{name}' in source:
            return dt
    return None


def no_ref_tol(dtype):
    low = _LOWEST['v']
    cands = [dtype] + ([low] if low is not None else [])
    tols = [NO_REF_TOL.get(d, (1e-4, 1e-3)) for d in cands]
    return max(t[0] for t in tols), max(t[1] for t in tols)


def compare(eager, comp, ref64, tie_sensitive):
    """Return None if consistent, else a dict describing the mismatch."""
    if eager is None and comp is None:
        return None
    if (eager is None) != (comp is None):
        return {'kind': 'presence', 'eager_none': eager is None}
    if eager.shape != comp.shape:
        return {'kind': 'shape', 'eager': list(eager.shape), 'compiled': list(comp.shape)}
    if eager.dtype != comp.dtype:
        return {'kind': 'dtype', 'eager': str(eager.dtype), 'compiled': str(comp.dtype)}
    if eager.numel() == 0:
        return None
    e, c = eager.detach(), comp.detach()
    if not (e.is_floating_point() or e.is_complex()):
        if torch.equal(e, c):
            return None
        bad = int((e != c).sum())
        return {'kind': 'exact', 'mismatched': bad, 'numel': e.numel(), 'tie_sensitive': tie_sensitive}
    if e.is_complex():
        e, c = torch.view_as_real(e), torch.view_as_real(c)
        ref64 = torch.view_as_real(ref64) if ref64 is not None and ref64.is_complex() else None
    e32, c32 = e.double(), c.double()
    fe, fc = torch.isfinite(e32), torch.isfinite(c32)
    indep = (ref64 is not None and ref64.shape == e.shape and
             ref64.dtype in (torch.float64, torch.complex128) and
             eager.dtype not in (torch.float64, torch.complex128))
    same_nf = torch.equal(fe, fc) and torch.equal(torch.isnan(e32), torch.isnan(c32)) and \
        torch.equal(e32[~fe & ~torch.isnan(e32)], c32[~fc & ~torch.isnan(c32)])
    if not same_nf:
        if indep:
            r = ref64.detach()
            r = (torch.view_as_real(r) if r.is_complex() else r).double()
            # Element is "right" if it matches the fp64 truth's finiteness class,
            # and its value when finite (loose dtype tolerance).
            atol, rtol = no_ref_tol(eager.dtype)

            def right(x):
                both_nan = torch.isnan(x) & torch.isnan(r)
                same_inf = torch.isinf(x) & torch.isinf(r) & (torch.sign(x) == torch.sign(r))
                close = torch.isfinite(x) & torch.isfinite(r) & \
                    ((x - r).abs() <= atol * 10 + rtol * 10 * r.abs())
                # fp64 overflowed but low precision did not, or vice versa: unknown -> right
                unknown = ~torch.isfinite(r) & torch.isfinite(x)
                return both_nan | same_inf | close | unknown
            bad = right(e32) & ~right(c32)
            if bool(bad.any()):
                return {'kind': 'nonfinite_vs_fp64', 'compiled_wrong_eager_right': int(bad.sum()),
                        'eager_nonfinite': int((~fe).sum()), 'compiled_nonfinite': int((~fc).sum()),
                        'numel': e.numel()}
            return None
        return {'kind': 'nonfinite_pattern', 'eager_nonfinite': int((~fe).sum()),
                'compiled_nonfinite': int((~fc).sum()), 'numel': e.numel()}
    fe = fe & fc
    if not bool(fe.any()):
        return None
    de, dc = e32[fe], c32[fe]
    diff = float((de - dc).abs().max())
    scale = max(1.0, float(de.abs().max()))
    info = {'max_abs_diff': diff, 'scale': scale, 'dtype': str(eager.dtype)}
    if indep:
        r = ref64.detach()
        r = (torch.view_as_real(r) if r.is_complex() else r).double()
        r = r[fe]
        if torch.isfinite(r).all():
            err_e = float((de - r).abs().max())
            err_c = float((dc - r).abs().max())
            rms_e = float(((de - r) ** 2).mean().sqrt())
            rms_c = float(((dc - r) ** 2).mean().sqrt())
            tol = TOL.get(eager.dtype, 1e-5) * max(1.0, float(r.abs().max()))
            info.update(err_eager_vs_fp64=err_e, err_compiled_vs_fp64=err_c,
                        rms_eager=rms_e, rms_compiled=rms_c)
            # Fail only if compiled is clearly further from the fp64 truth than eager.
            if err_e == 0.0:
                pass  # reference not independent of eager: fall through to tolerance test
            elif err_c > 4 * err_e + tol and rms_c > 2 * rms_e + tol / 10:
                info['kind'] = 'numeric_vs_fp64'
                return info
            else:
                return None
    atol, rtol = no_ref_tol(eager.dtype)
    if diff > atol + rtol * scale:
        info['kind'] = 'numeric_no_ref'
        return info
    return None


def compare_trees(eager, comp, ref64, tie):
    es, cs = tensors_of(eager), tensors_of(comp)
    rs = tensors_of(ref64) if ref64 is not None else [None] * len(es)
    if len(es) != len(cs):
        return [{'kind': 'arity', 'eager': len(es), 'compiled': len(cs)}]
    if len(rs) != len(es):
        rs = [None] * len(es)
    out = []
    for i, (e, c, r) in enumerate(zip(es, cs, rs)):
        m = compare(e, c, r, tie)
        if m:
            m['index'] = i
            out.append(m)
    return out


# ----------------------------------------------------------------- grads

def grads(fn_out, leaves, cot_seed, create_graph=False):
    outs = [t for t in tensors_of(fn_out) if t.requires_grad and (t.is_floating_point() or t.is_complex())]
    if not outs or not leaves:
        return None, None
    g = torch.Generator(device=outs[0].device).manual_seed(cot_seed)
    cots = [torch.randn(t.shape, generator=g, device=t.device, dtype=torch.float32).to(t.dtype)
            if not t.is_complex() else torch.randn(t.shape, generator=g, device=t.device, dtype=t.dtype)
            for t in outs]
    gs = torch.autograd.grad(outs, leaves, cots, allow_unused=True, create_graph=create_graph)
    return gs, cots


def cast_cots(cots, dtype):
    return [c.to(dtype) if c.is_floating_point() else c for c in cots]


# ----------------------------------------------------------------- run

def classify_exc(exc):
    try:
        from torch._dynamo.exc import Unsupported, UserError
        if isinstance(exc, (Unsupported, UserError)):
            return 'unsupported', type(exc).__name__
    except ImportError:
        pass
    text = f'{type(exc).__name__}: {exc}'
    tb = traceback.format_exc()
    for marker in UNSUPPORTED_MARKERS:
        if marker in text or marker in tb[-4000:]:
            return 'unsupported', marker
    return 'crash', None


def run_task(task):
    res = {'id': task['id'], 'mode': task['mode']}
    t0 = time.time()
    try:
        torch.set_default_device(None)  # programs set it globally; start every task clean
    except Exception:
        pass
    if task.get('source') is not None:
        # Externally supplied program (e.g. model-written), same contract as
        # TorchFuzz output: defines fuzzed_program(...) and a module-level args tuple.
        import hashlib
        import re
        source = task['source']
        meta = {'external': True, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                'ops': sorted(set(re.findall(r'\b(?:torch\.(?:nn\.functional\.|special\.|linalg\.|fft\.)?|F\.|\.)(\w+)\(', source)))}
    else:
        try:
            source, meta = generate.generate(task['seed'], task.get('params', {}))
        except Exception as exc:
            res.update(status='gen_failed', error=f'{type(exc).__name__}: {exc}'[:500])
            return res
    res.update(source=source, meta=meta, t_gen=time.time() - t0)
    mode = task['mode']
    tie = any(any(t in op for t in TIE_SENSITIVE) for op in meta['ops'])
    ns = {}
    stage = 'build'
    cot_seed = task['seed'] & 0xffff
    cg = mode == 'double_backward'
    ctx = torch.inference_mode if mode == 'inference' else torch.enable_grad
    vkind = (task.get('params') or {}).get('value_kind', 'native')
    if vkind != 'native':
        source = source + (f"\nfrom tfk.values import apply as _tfk_values\n"
                           f"args = _tfk_values(args, {vkind!r}, {task['seed']})\n")
        res['source'] = source
    res['value_kind'] = vkind
    _LOWEST['v'] = lowest_float_in(source)
    try:
        torch._dynamo.reset()
        exec(compile(source, f'<tfk {task["id"]}>', 'exec'), ns)
        fn, args = ns['fuzzed_program'], ns['args']
        if mode in ('inference_inside', 'no_grad_inside'):
            inner_ctx = torch.inference_mode if mode == 'inference_inside' else torch.no_grad
            inner_fn = fn

            def fn(*a):
                with inner_ctx():
                    return inner_fn(*a)
        want_grad = mode in ('static', 'dynamic', 'double_backward')
        ea, el = make_inputs(args, want_grad)
        stage = 'eager_forward'
        with ctx():
            eo = fn(*ea)
        torch.cuda.synchronize()
    except Exception as exc:
        res.update(status='eager_invalid', stage=stage, error=f'{type(exc).__name__}: {exc}'[:800])
        return res
    # Domain gate for gradients: eager backward must succeed before the
    # compiled backward is meaningful; otherwise test forward only.
    ge = None
    if want_grad:
        try:
            ge, _ = grads(eo, el, cot_seed, create_graph=cg)
            torch.cuda.synchronize()
        except Exception as exc:
            res['eager_backward_error'] = f'{type(exc).__name__}: {exc}'[:300]
            ge = None
        if ge is None:
            want_grad = False
            ea, el = make_inputs(args, False)
            with ctx():
                eo = fn(*ea)
    res['grad_tested'] = want_grad
    ca, cl = make_inputs(args, want_grad)
    # fp64 reference: same input values upcast, and the program text with every
    # floating dtype literal rewritten to float64 (TorchFuzz pins dtypes in
    # the body, so upcasting inputs alone does not raise working precision).
    ref, rl = None, None
    try:
        src64 = source
        for lit in ('torch.float16', 'torch.bfloat16', 'torch.float32', 'torch.half', 'torch.float)'):
            src64 = src64.replace(lit, 'torch.float64' + (')' if lit.endswith(')') else ''))
        src64 = src64.replace('torch.complex64', 'torch.complex128')
        ns64 = {}
        exec(compile(src64, f'<tfk64 {task["id"]}>', 'exec'), ns64)
        fn64 = ns64['fuzzed_program']
        if mode in ('inference_inside', 'no_grad_inside'):
            inner64 = fn64
            ictx = torch.inference_mode if mode == 'inference_inside' else torch.no_grad

            def fn64(*a):
                with ictx():
                    return inner64(*a)
        ra, rl = make_inputs(args, want_grad, torch.float64)
        with ctx():
            ref = fn64(*ra)
        if len(tensors_of(ref)) != len(tensors_of(eo)):
            ref = None
    except Exception:
        ref = None
    t1 = time.time()
    observe.start()
    stage = 'compile_forward'
    try:
        cfn = torch.compile(fn, fullgraph=True, dynamic=(mode == 'dynamic'))
        with ctx():
            co = cfn(*ca)
        torch.cuda.synchronize()
        res['t_compile_fwd'] = time.time() - t1
        res['forward'] = compare_trees(eo, co, ref, tie)
        if want_grad:
            stage = 'compiled_backward'
            gc, _ = grads(co, cl, cot_seed, create_graph=cg)
            torch.cuda.synchronize()
            gref = None
            if ref is not None and rl:
                try:
                    gref, _ = grads(ref, rl, cot_seed, create_graph=False)
                except Exception:
                    gref = None
            if gc is None:
                res['backward'] = [{'kind': 'compiled_output_lost_grad'}]
            else:
                res['backward'] = compare_trees(list(ge), list(gc), list(gref) if gref else None, tie)
            res['grad_pairs'] = sum(1 for a in ge if a is not None)
            if cg and gc is not None:
                stage = 'double_backward'

                def second(gs, leaves):
                    s = sum((g.float().pow(2).sum() for g in gs if g is not None and g.requires_grad),
                            torch.zeros((), device='cuda'))
                    if not s.requires_grad:
                        return None
                    return torch.autograd.grad(s, leaves, allow_unused=True)
                he, hc = second(ge, el), second(gc, cl)
                if (he is None) != (hc is None):
                    res['double'] = [{'kind': 'second_order_presence', 'eager_none': he is None}]
                elif he is not None:
                    res['double'] = compare_trees(list(he), list(hc), None, tie)
        mism = res.get('forward', []) + res.get('backward', []) + res.get('double', [])
        res['status'] = 'candidate_numeric' if mism else 'pass'
    except Exception as exc:
        kind, marker = classify_exc(exc)
        res.update(status='candidate_crash' if kind == 'crash' else 'unsupported', stage=stage,
                   marker=marker, error=f'{type(exc).__name__}: {exc}'[:3000],
                   traceback=traceback.format_exc()[-3000:])
    finally:
        obs = observe.stop()
        res['observed'] = obs
        res['t_total'] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recycle', type=int, default=300)
    ap.add_argument('--cov', action='store_true', help='real-time line+branch coverage (main_eval_v1)')
    a = ap.parse_args()
    lc = None
    if a.cov or os.environ.get('TFK_COV') == '1':
        from . import livecov
        lc = livecov.LiveCov()
    generate.setup()
    observe.install()
    info = {'ready': True, 'torch': torch.__version__, 'commit': torch.version.git_version,
            'device': torch.cuda.get_device_name(), 'vendor_digest': generate.vendor_digest(),
            'ops': len(generate.TfkTemplate.OPS), 'dtypes': [str(d) for d in generate.TfkTemplate.DTYPES],
            'pid': os.getpid(), 'cov': lc is not None}
    out = sys.stdout
    sys.stdout = sys.stderr  # keep program prints off the protocol channel
    out.write(json.dumps(info) + '\n'); out.flush()
    done = 0
    for line in sys.stdin:
        task = json.loads(line)
        if lc is not None:
            lc.start()
            try:
                res = run_task(task)
            finally:
                cov = lc.stop_delta()
            res['cov'] = cov
        else:
            res = run_task(task)
        err = res.get('error', '') or ''
        # A compile crash can leave dispatcher/autograd TLS dirty; never reuse the
        # process after one (the alarm itself is re-checked in a fresh process).
        fatal = ('CUDA error' in err or 'illegal memory access' in err or 'INTERNAL ASSERT' in err
                 or 'AcceleratorError' in err or 'cuFFT error' in err or 'CUBLAS_STATUS' in err
                 or res.get('status') == 'candidate_crash')
        if res.get('status') == 'gen_failed' and 'INTERNAL ASSERT' in err:
            res['status'] = 'worker_state_corrupt'
        res['worker_fatal'] = fatal
        res['worker_pid'] = os.getpid()
        out.write(json.dumps(res, default=str) + '\n'); out.flush()
        done += 1
        if fatal or done >= a.recycle:
            break


if __name__ == '__main__':
    main()
