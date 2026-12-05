"""Long-lived execution worker for the TVM backend (same protocol and oracle as tfk.worker).

Per task:
  1. generate the program (same generator, same condition layer) from (seed, params), or take task['source']
  2. eager forward on CUDA (domain gate) and the fp64 eager reference (same construction as tfk.worker)
  3. torch.export (static, or dynamic with Dim.AUTO on every tensor dimension); Python scalars are baked in
  4. TVM: PyTorch ExportedProgram importer -> tvm.compile(target=cuda, default GPU pipeline incl. FuseOps/FuseTIR/dlight)
     -> export_library -> load -> Relax VM run
  5. compare TVM outputs with eager using tfk.worker.compare_trees (fp64 arbitration, dtype tolerances, ...)
Observed kernels: one record per fused PrimFunc scheduled by dlight: kind = dlight rule, ops = fused name,
rhint = TIR op pattern, numels = spatial ('x') / reduction ('r0_') extents of the main block, size_hints = all extents.
Gradients are not tested (the TVM path has no autograd).
"""
import argparse, json, os, re, sys, tempfile, time, traceback, hashlib, shutil

T = os.environ.get('TFK_TVM_HOME', '/data1/tzh/tvm_latest')
for p in (f'{T}/python', f'{T}/3rdparty/tvm-tirx/python', os.environ.get('TFK_TVM_PYDEPS', '/data1/tzh/new_experiments/tvm_port/pydeps')):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('TVM_TIRX_LIBRARY_PATH', f'{T}/build/lib')

import torch  # noqa: E402
from . import generate, worker as W  # noqa: E402

UNSUPPORTED_RE = re.compile(r'Unsupported function type|[Uu]nsupported|not supported|No converter|is not implemented|NotImplementedError')
_TVM = {}
_KEEP_DIGITS = {'log2', 'log10', 'log1p', 'expm1', 'atan2', 'exp2'}


def norm_name(name):
    """Fused PrimFunc name without TVM's uniqueness counters ('fused_matmul2_add1' -> 'matmul_add')."""
    toks = re.sub(r'^fused_', '', name).split('_')
    out = []
    for t in toks:
        if t not in _KEEP_DIGITS:
            m = re.match(r'^(.*[a-z])\d+$', t)
            if m and m.group(1) not in ('conv', 'pool', 'avg_pool', 'max_pool'):
                t = m.group(1)
        out.append(t)
    return '_'.join(out)


def tvm_setup():
    if _TVM:
        return _TVM
    import tvm, tvm_tirx, tvm_ffi  # noqa: F401
    import tvm_tirx.ir.transform.core as core
    from tvm import relax
    from tvm.relax.frontend.torch import from_exported_program
    from tvm.s_tir.dlight.base import transform as dlt
    try:
        from tvm.s_tir.dlight.analysis import normalize_function as normalize_prim_func
    except Exception:
        normalize_prim_func = None
    state = {'names': {}, 'kernels': []}
    orig = dlt._apply_rules

    def extents(func, target):
        if normalize_prim_func is None:
            return {}, None
        try:
            from tvm import s_tir
            sch = s_tir.Schedule(func)
            infos = normalize_prim_func(sch)
            if not infos:
                return {}, None
            main = max(infos, key=lambda b: len(b.iters or []))
            sp, rd, allx = 1, 1, []
            for it in main.iters:
                ext = it.dom
                try:
                    v = int(ext)
                except Exception:
                    v = str(ext)
                allx.append(f'{it.kind}{v}')
                if isinstance(v, int):
                    if it.kind == 'S':
                        sp *= v
                    elif it.kind == 'R':
                        rd *= v
            return {'x': sp, 'r0_': rd} if rd > 1 else {'x': sp}, ','.join(allx)
        except Exception:
            return {}, None

    def rec(func, target, rules, tunable):
        out = orig(func, target, rules, tunable)
        rule = None
        for r in rules:
            try:
                if r.apply(func, target, tunable) is not None:
                    rule = type(r).__name__
                    break
            except Exception:
                rule = type(r).__name__ + '!err'
                break
        name = state['names'].get(tvm_ffi.structural_hash(func), 'unknown')
        numels, sizes = extents(func, target)
        pattern = None
        try:
            pattern = int(func.attrs['op_pattern']) if func.attrs and 'op_pattern' in func.attrs else None
        except Exception:
            pass
        state['kernels'].append({'kind': rule or 'unscheduled', 'name': name,
                                 'ops': norm_name(name),
                                 'rhint': pattern, 'size_hints': sizes, 'dtypes': [], 'numels': numels})
        return out
    dlt._apply_rules = rec

    @core.pass_instrument
    class Names:
        def run_before_pass(self, mod, info):
            if 'ApplyDefaultSchedule' in info.name:
                for gv, f in mod.functions_items():
                    if isinstance(f, tvm_tirx.tirx.Function):
                        state['names'][tvm_ffi.structural_hash(f)] = gv.name_hint
    _TVM.update(tvm=tvm, tirx=tvm_tirx, core=core, relax=relax, imp=from_exported_program, state=state, Names=Names)
    return _TVM


def _flat(o):
    return W.tensors_of(o)


def run_task(task):
    res = {'id': task['id'], 'mode': task['mode']}
    t0 = time.time()
    try:
        torch.set_default_device(None)
    except Exception:
        pass
    if task.get('source') is not None:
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
    tie = any(any(t in op for t in W.TIE_SENSITIVE) for op in meta.get('ops', []))
    vkind = (task.get('params') or {}).get('value_kind', 'native')
    if vkind != 'native':
        source = source + (f"\nfrom tfk.values import apply as _tfk_values\n"
                           f"args = _tfk_values(args, {vkind!r}, {task['seed']})\n")
        res['source'] = source
    res['value_kind'] = vkind
    W._LOWEST['v'] = W.lowest_float_in(source)
    stage = 'build'
    try:
        torch._dynamo.reset()
        ns = {}
        exec(compile(source, f'<tfk {task["id"]}>', 'exec'), ns)
        fn, args = ns['fuzzed_program'], ns['args']
        ea, _ = W.make_inputs(args, False)
        stage = 'eager_forward'
        with torch.no_grad():
            eo = fn(*ea)
        torch.cuda.synchronize()
    except Exception as exc:
        res.update(status='eager_invalid', stage=stage, error=f'{type(exc).__name__}: {exc}'[:800])
        return res
    if not _flat(eo):
        res.update(status='eager_invalid', stage='no_tensor_output')
        return res
    # BF16 on pre-sm80 GPUs: same hardware-legality rule as the PyTorch runs, where Inductor raises
    # "BF16 is not supported" (-> unsupported).  TorchFuzz leaks bf16 through operator-level arg dtypes,
    # so check the program text and the eager input/output tensors, before handing anything to TVM.
    if torch.cuda.get_device_capability() < (8, 0) and (
            'bfloat16' in source or any(t.dtype == torch.bfloat16 for t in _flat(eo) + _flat(ea))):
        res.update(status='unsupported', stage='hw_dtype', marker='BF16 is not supported')
        return res
    # fp64 reference (same construction as tfk.worker)
    ref = None
    try:
        src64 = source
        for lit in ('torch.float16', 'torch.bfloat16', 'torch.float32', 'torch.half', 'torch.float)'):
            src64 = src64.replace(lit, 'torch.float64' + (')' if lit.endswith(')') else ''))
        src64 = src64.replace('torch.complex64', 'torch.complex128')
        ns64 = {}
        exec(compile(src64, f'<tfk64 {task["id"]}>', 'exec'), ns64)
        ra, _ = W.make_inputs(args, False, torch.float64)
        with torch.no_grad():
            ref = ns64['fuzzed_program'](*ra)
        if len(_flat(ref)) != len(_flat(eo)):
            ref = None
    except Exception:
        ref = None
    # torch.export with Python scalars baked in
    tidx = [i for i, a in enumerate(args) if isinstance(a, torch.Tensor)]
    targs = tuple(W.make_inputs([args[i] for i in tidx], False)[0])

    class M(torch.nn.Module):
        def forward(self, *t):
            a = list(args)
            for i, x in zip(tidx, t):
                a[i] = x
            return tuple(_flat(fn(*a)))
    stage = 'export'
    try:
        dyn = None
        if mode == 'dynamic':
            from torch.export import Dim
            dyn = (tuple({d: Dim.AUTO for d in range(t.dim())} for t in targs),)  # forward(*t): one entry for the varargs
        with torch.no_grad():
            ep = torch.export.export(M(), targs, dynamic_shapes=dyn, strict=False)
    except Exception as exc:
        res.update(status='export_failed', stage=stage, error=f'{type(exc).__name__}: {exc}'[:800])
        return res
    tv = tvm_setup()
    tv['state']['kernels'].clear(); tv['state']['names'].clear()
    stage = 'tvm_import'
    try:
        mod = tv['imp'](ep)
    except Exception as exc:
        msg = f'{type(exc).__name__}: {exc}'
        if UNSUPPORTED_RE.search(msg.splitlines()[0] if msg else ''):
            res.update(status='unsupported', stage=stage, marker='tvm_import_unsupported', error=msg[:800])
        else:
            res.update(status='candidate_crash', stage=stage, error=msg[-3000:], traceback=traceback.format_exc()[-3000:])
            if len(msg) > 3000:
                res['error_head'] = msg[:2000]
        return res
    stage = 'tvm_compile'
    tmpd = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/data1/tzh/tmp'))
    try:
        t1 = time.time()
        with tv['core'].PassContext(instruments=[tv['Names']()]):
            ex = tv['tvm'].compile(mod, target='cuda')
        so = os.path.join(tmpd, 'm.so')
        ex.export_library(so)
        lib = tv['tirx'].runtime.load_module(so)
        res['t_compile'] = time.time() - t1
        stage = 'tvm_run'
        RT = tv['tirx'].runtime
        dev = RT.cuda(0)
        vm = tv['relax'].VirtualMachine(lib, dev)
        ins = [RT.tensor(x.detach().contiguous().cpu().numpy(), dev) for x in targs]
        out = vm['main'](*ins)
        outs = []

        def walk(o):
            if hasattr(o, 'numpy'):
                outs.append(torch.from_numpy(o.numpy()).cuda())
            else:
                for x in o:
                    walk(x)
        walk(out)
        torch.cuda.synchronize()
        res['forward'] = W.compare_trees(_flat(eo), outs, _flat(ref) if ref is not None else None, tie)
        res['status'] = 'candidate_numeric' if res['forward'] else 'pass'
    except Exception as exc:
        kind, marker = W.classify_exc(exc)
        msg = f'{type(exc).__name__}: {exc}'
        res.update(status='candidate_crash' if kind == 'crash' else 'unsupported', stage=stage, marker=marker,
                   error=msg[-3000:], traceback=traceback.format_exc()[-3000:])
        if len(msg) > 3000:  # NVRTC/codegen errors: the diagnostic ("error: ...") is at the start, the source dump after it
            res['error_head'] = msg[:2000]
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
        ks = list(tv['state']['kernels'])
        res['observed'] = {'kernels': ks, 'externs': [], 'fallbacks': [], 'modules': 1,
                           'k2': sorted({f"{k['ops']}|{k['kind']}" for k in ks})}
        res['t_total'] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recycle', type=int, default=300)
    ap.add_argument('--cov', action='store_true')   # accepted for CLI compatibility; C++ coverage is collected via gcov (E3)
    a = ap.parse_args()
    generate.setup()
    info = {'ready': True, 'backend': 'tvm', 'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
            'vendor_digest': generate.vendor_digest(), 'ops': len(generate.TfkTemplate.OPS), 'pid': os.getpid()}
    try:
        info['tvm'] = tvm_setup()['tvm'].__version__
    except Exception as exc:
        info['tvm_error'] = str(exc)[:300]
    out = sys.stdout
    sys.stdout = sys.stderr
    out.write(json.dumps(info) + '\n'); out.flush()
    done = 0
    for line in sys.stdin:
        task = json.loads(line)
        res = run_task(task)
        err = res.get('error', '') or ''
        fatal = ('CUDA' in err and 'error' in err.lower()) or 'illegal memory access' in err or res.get('status') == 'candidate_crash'
        res['worker_fatal'] = fatal
        res['worker_pid'] = os.getpid()
        out.write(json.dumps(res, default=str) + '\n'); out.flush()
        done += 1
        if fatal or done >= a.recycle:
            break


if __name__ == '__main__':
    main()
