"""Generic minimizer for reproduced alarms (TorchFuzz and OpInfo program text).

Program body = single-assignment statements ``    name = expr  # comment``.
  1. prefix truncation: smallest k such that returning the k-th statement's
     value still yields the same alarm fingerprint;
  2. cut-point reduction: replace an upstream statement's value by an input
     (its eager value, computed outside the compiled function) and drop the
     now-dead computation, keeping the cut only if the alarm persists.
Every check runs in the persistent worker (recycled after any crash).
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSIGN = re.compile(r'^    ([A-Za-z_]\w*) = (.*)$')
NAME = re.compile(r'\b([A-Za-z_]\w*)\b')


class Client:
    def __init__(self, python, gpu, cache, op_pool='full', cxx='/data1/tzh/conda-envs/forkcert/bin/g++', worker='tfk.worker', worker_env=None):
        self.cmd = [python, '-m', worker, '--recycle', '100000']
        cache = Path(cache)
        (cache / 'tmp').mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(cache / 'ind'),
                        TRITON_CACHE_DIR=str(cache / 'tri'), TMPDIR=str(cache / 'tmp'), PYTHONWARNINGS='ignore',
                        CXX=cxx, TFK_OP_POOL=op_pool, PYTHONHASHSEED='0')
        self.env.update({k: str(v) for k, v in (worker_env or {}).items()})
        self.p = None
        self.n = 0

    def run(self, source, mode, seed, timeout=240):
        if self.p is None or self.p.poll() is not None:
            self.p = subprocess.Popen(self.cmd, cwd=str(ROOT), env=self.env, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            self.p.stdout.readline()
        self.n += 1
        task = {'id': self.n, 'seed': seed, 'mode': mode, 'source': source, 'params': {}}
        self.p.stdin.write(json.dumps(task) + '\n')
        self.p.stdin.flush()
        import select
        r, _, _ = select.select([self.p.stdout], [], [], timeout)
        line = self.p.stdout.readline() if r else ''
        if not line:
            self.p.kill()
            self.p = None
            return {'status': 'timeout'}
        res = json.loads(line)
        if res.get('worker_fatal'):
            self.p.stdin.close()
            self.p.wait()
            self.p = None
        return res


def norm(msg):
    from .triage import norm_msg
    return norm_msg(msg)


def fingerprint(r):
    st = r.get('status')
    if st == 'candidate_crash':
        return (st, r.get('stage'), (r.get('error') or '').split(':', 1)[0], norm(r.get('error')))
    if st == 'candidate_numeric':
        return (st, tuple(sorted({ph for ph in ('forward', 'backward', 'double') if r.get(ph)})))
    return (st,)


def split(source):
    lines = source.split('\n')
    d = next(i for i, l in enumerate(lines) if l.startswith('def fuzzed_program('))
    ret = d + 1
    while ret < len(lines) and not lines[ret].startswith('    return'):
        ret += 1
    params = [p.strip() for p in lines[d][len('def fuzzed_program('):-2].split(',') if p.strip()]
    body = []
    for l in lines[d + 1:ret]:
        s_ = l.strip()
        if not s_ or s_.startswith('#') or s_.startswith('if result.is_complex') or s_ == 'result = result.real':
            continue
        body.append(l)
    result = lines[ret].split('return', 1)[1].strip()
    return lines[:d], params, body, lines[ret + 1:], result


def assemble(header, params, stmts, result, trailer, cut=None):
    """cut: list of var names fed as inputs (eager values from the original function)."""
    used = set()
    for _, rhs, _ in stmts:
        used.update(NAME.findall(rhs))
    used.add(result)
    # Without cuts the module-level args tuple is unchanged, so keep every param.
    keep_params = [p for p in params if p in used] if cut is not None else list(params)
    new_params = (cut or []) + keep_params
    fn = [f'def fuzzed_program({", ".join(new_params)}):'] + [l for _, _, l in stmts] + [f'    return {result}', '']
    out = header + fn + trailer
    if cut is not None:
        out += ['_orig_args = args',
                'with torch.no_grad():',
                f'    _cut = _tfk_full(*_orig_args)',
                '_pidx = {n: i for i, n in enumerate(' + repr(params) + ')}',
                'args = tuple(c.detach().clone() if isinstance(c, torch.Tensor) else c for c in _cut) + '
                'tuple(_orig_args[_pidx[n]] for n in ' + repr(keep_params) + ')']
    return '\n'.join(out) + '\n'


def full_fn(header, params, body, cut_vars):
    return [f'def _tfk_full({", ".join(params)}):'] + body + [f'    return ({", ".join(cut_vars)},)', '']


def parse_stmts(body):
    stmts = []
    for l in body:
        m = ASSIGN.match(l.split('  #')[0].rstrip()) or ASSIGN.match(l)
        if not m:
            return None
        stmts.append((m.group(1), m.group(2).split(' #')[0], l))
    return stmts


def live(stmts, result):
    need, keep = {result}, []
    for v, rhs, l in reversed(stmts):
        if v in need:
            keep.append((v, rhs, l))
            need.update(NAME.findall(rhs))
    return list(reversed(keep))


def minimize(client, source, mode, seed, target_fp, log):
    header, params, body, trailer, final_result = split(source)
    stmts = parse_stmts(body)
    if not stmts:
        return source, {'reason': 'unparsable body'}
    base = fingerprint(client.run(assemble(header, params, stmts, final_result, trailer), mode, seed))
    log.append({'step': 'baseline', 'fp': base})
    if base != target_fp:
        return source, {'reason': 'baseline does not reproduce in minimizer', 'baseline': base}
    # 1. prefix truncation
    best = None
    for k in range(len(stmts)):
        v = stmts[k][0]
        cand = assemble(header, params, live(stmts[:k + 1], v), v, trailer)
        fp = fingerprint(client.run(cand, mode, seed))
        log.append({'step': 'prefix', 'k': k, 'fp': fp})
        if fp == target_fp:
            best = (stmts[:k + 1], v)
            break
    if best is None:
        return source, {'reason': 'no reproducing prefix', 'statements': len(stmts)}
    cur, result = live(*best), best[1]
    cuts = []
    # 2. cut-point reduction, upstream-most first
    changed = True
    while changed:
        changed = False
        for i, (v, rhs, l) in enumerate(cur[:-1]):
            trial_cuts = cuts + [v]
            rest = [s for s in cur if s[0] not in trial_cuts]
            rest = live(rest, result)
            if len(rest) == len(cur):
                continue
            hdr = header + full_fn(header, params, body, trial_cuts)
            cand = assemble(hdr, params, rest, result, trailer, cut=trial_cuts)
            fp = fingerprint(client.run(cand, mode, seed))
            log.append({'step': 'cut', 'var': v, 'fp': fp, 'left': len(rest)})
            if fp == target_fp:
                cuts, cur, changed = trial_cuts, rest, True
                break
    hdr = header + (full_fn(header, params, body, cuts) if cuts else [])
    final = assemble(hdr, params, cur, result, trailer, cut=cuts or None)
    return final, {'statements_before': len(stmts), 'statements_after': len(cur), 'cuts': cuts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--python', required=True)
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--ids', default=None, help='comma task ids; default: triage representatives')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    camp = Path(a.campaign)
    op_pool = json.loads((camp / 'manifest.json').read_text())['arm'].get('op_pool', 'full')
    recs = {}
    for f in sorted((camp / 'results').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            recs[r['task']['id']] = r
    if a.ids:
        ids = [int(x) for x in a.ids.split(',')]
    else:
        tri = json.loads((camp / 'triage.json').read_text())
        ids = [c['representative'] for c in tri['clusters'] if c['reproduced'] and not c['label'].startswith('benign')]
    if a.limit:
        ids = ids[:a.limit]
    out = camp / 'minimized'
    out.mkdir(exist_ok=True)
    _arm = json.loads((camp / 'manifest.json').read_text())['arm']
    client = Client(a.python, a.gpu, camp / 'minimized' / 'cache', op_pool, worker=_arm.get('worker', 'tfk.worker'), worker_env=_arm.get('worker_env'))
    for tid in ids:
        if (out / f'{tid}.json').exists():
            continue
        r = recs[tid]
        log = []
        try:
            src, info = minimize(client, r['source'], r['task']['mode'], r['task']['seed'], fingerprint(r), log)
        except Exception as exc:
            src, info = r['source'], {'error': f'{type(exc).__name__}: {exc}'}
        (out / f'{tid}.py').write_text(src)
        (out / f'{tid}.json').write_text(json.dumps({'task': r['task'], 'fingerprint': fingerprint(r),
                                                     'info': info, 'log': log}, default=str, indent=1))


if __name__ == '__main__':
    main()
