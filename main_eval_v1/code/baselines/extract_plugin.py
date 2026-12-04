"""pytest plugin: OATest-Inductor (our port) donor extraction.

Intercepts torch.compile inside Inductor unit tests. On the first real call of a
compiled callable, runs it eagerly under make_fx on the test's own inputs and
saves the aten graph (python source) + input specs as one donor. The donor's
cluster label is <file>::<TestClass>::<test_method> (analogue of OATest's ORT
pass-directory label). The real compiled call then proceeds unchanged.
"""
import hashlib, json, os, traceback
from pathlib import Path

import pytest
import torch

OUT = Path(os.environ['OAT_DONOR_DIR'])
OUT.mkdir(parents=True, exist_ok=True)
_cur = {'nodeid': None}
_seen = set()
_stats = {'calls': 0, 'saved': 0, 'trace_failed': 0, 'dup': 0, 'non_tensor': 0}


def _spec(x):
    if isinstance(x, torch.Tensor):
        return {'k': 't', 'shape': list(x.shape), 'dtype': str(x.dtype).replace('torch.', ''),
                'stride': list(x.stride()), 'device': x.device.type}
    if isinstance(x, (int, float, bool)) or x is None:
        return {'k': 'c', 'v': x}
    raise TypeError(type(x).__name__)


def _record(fn, args, kwargs):
    _stats['calls'] += 1
    if kwargs:
        _stats['non_tensor'] += 1
        return
    try:
        specs = [_spec(a) for a in args]
    except TypeError:
        _stats['non_tensor'] += 1
        return
    if not any(s['k'] == 't' for s in specs):
        _stats['non_tensor'] += 1
        return
    try:
        from torch.fx.experimental.proxy_tensor import make_fx
        tensor_idx = [i for i, s in enumerate(specs) if s['k'] == 't']

        def f(*ts):
            full = list(args)
            for i, t in zip(tensor_idx, ts):
                full[i] = t
            with torch.no_grad():
                return fn(*full)
        gm = make_fx(f, tracing_mode='real')(*[args[i].detach().clone() for i in tensor_idx])
        gm.graph.eliminate_dead_code()
        code = gm.code
        n_ops = sum(1 for n in gm.graph.nodes if n.op == 'call_function')
        if n_ops == 0:
            _stats['non_tensor'] += 1
            return
    except Exception as e:
        _stats['trace_failed'] += 1
        return
    key = hashlib.sha256((code + json.dumps([specs[i] for i in tensor_idx])).encode()).hexdigest()[:16]
    if key in _seen:
        _stats['dup'] += 1
        return
    _seen.add(key)
    rec = {'id': key, 'cluster': _cur['nodeid'], 'code': code, 'inputs': [specs[i] for i in tensor_idx],
           'n_ops': n_ops, 'ops': sorted({str(n.target) for n in gm.graph.nodes if n.op == 'call_function'})}
    with open(OUT / f'donors.{os.getpid()}.jsonl', 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    _stats['saved'] += 1


_orig_compile = torch.compile


def _patched_compile(model=None, *cargs, **ckw):
    if model is None:
        return lambda m: _patched_compile(m, *cargs, **ckw)
    compiled = _orig_compile(model, *cargs, **ckw)
    done = {'v': False}

    def wrapper(*args, **kwargs):
        if not done['v']:
            done['v'] = True
            try:
                _record(model, args, kwargs)
            except Exception:
                _stats['trace_failed'] += 1
        return compiled(*args, **kwargs)
    try:
        wrapper.__wrapped__ = compiled
    except Exception:
        pass
    return wrapper


def pytest_configure(config):
    torch.compile = _patched_compile


def pytest_runtest_setup(item):
    _cur['nodeid'] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    with open(OUT / f'stats.{os.getpid()}.json', 'w') as fh:
        json.dump(_stats, fh)
