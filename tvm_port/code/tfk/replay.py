"""Fresh-process confirmation of campaign alarms.

Each selected record's exact task (seed, condition params incl. learned pool,
mode) is re-run ``--repeats`` times, each in a brand-new worker process with a
private cache.  An alarm is *reproduced* when every repeat yields the same
status and the same (phase, mismatch kind) set, or the same exception type and
stage for crashes.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(r):
    st = r.get('status')
    if st == 'candidate_numeric':
        return st, tuple(sorted({(ph, m.get('kind')) for ph in ('forward', 'backward', 'double')
                                 for m in r.get(ph, [])}))
    if st in ('candidate_crash', 'unsupported', 'eager_invalid'):
        err = r.get('error') or ''
        return st, r.get('stage'), err.split(':', 1)[0]
    return (st,)


def run_once(python, task, gpu, cache, cxx, timeout, op_pool='full', code_root=None, worker='tfk.worker', worker_env=None):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / 'tmp').mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(cache / 'ind'),
               TRITON_CACHE_DIR=str(cache / 'tri'), TMPDIR=str(cache / 'tmp'), PYTHONWARNINGS='ignore',
               XDG_CACHE_HOME=str(cache / 'xdg'), CXX=cxx, PYTHONHASHSEED='0', TFK_OP_POOL=op_pool)
    env.update({k: str(v) for k, v in (worker_env or {}).items()})
    try:
        p = subprocess.run([python, '-m', worker, '--recycle', '1'], cwd=str(code_root or ROOT), env=env,
                           input=json.dumps(task) + '\n', capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status': 'timeout'}
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    if len(lines) < 2:
        return {'status': 'worker_died', 'stderr': p.stderr[-2000:]}
    return json.loads(lines[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--python', required=True)
    ap.add_argument('--gpus', required=True, type=lambda s: [int(x) for x in s.split(',')])
    ap.add_argument('--per-gpu', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--timeout', type=float, default=300)
    ap.add_argument('--statuses', default='candidate_numeric,candidate_crash')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--per-signature-cap', type=int, default=0,
                    help='replay at most N alarms per pre-replay triage signature (0 = all)')
    ap.add_argument('--cxx', default='/data1/tzh/conda-envs/forkcert/bin/g++')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    camp = Path(a.campaign)
    man = json.loads((camp / 'manifest.json').read_text())
    op_pool = man['arm'].get('op_pool', 'full')
    code_root = man.get('code_root')  # replay with the campaign's frozen code
    out = Path(a.out or camp / 'replay')
    out.mkdir(parents=True, exist_ok=True)
    want = set(a.statuses.split(','))
    done = set()
    if (out / 'replay.jsonl').exists():
        done = {json.loads(l)['task']['id'] for l in open(out / 'replay.jsonl')}
    recs = []
    for f in sorted((camp / 'results').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            if r.get('status') in want and r['task']['id'] not in done:
                recs.append(r)
    if a.per_signature_cap:
        from .triage import signature
        seen = {}
        capped = []
        for r in recs:
            k = json.dumps(signature(r), default=str)
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= a.per_signature_cap:
                capped.append(r)
        recs = capped
    if a.limit:
        recs = recs[:a.limit]
    slots = [g for g in a.gpus for _ in range(a.per_gpu)]
    free = list(range(len(slots)))
    lock = threading.Lock()

    def job(r):
        with lock:
            s = free.pop()
        try:
            reps = [run_once(a.python, r['task'], slots[s], out / 'cache' / f's{s}_{i}', a.cxx, a.timeout, op_pool, code_root, man['arm'].get('worker', 'tfk.worker'), man['arm'].get('worker_env'))
                    for i in range(a.repeats)]
        finally:
            with lock:
                free.append(s)
        orig = fingerprint(r)
        fps = [fingerprint(x) for x in reps]
        same_source = all(x.get('meta', {}).get('source_sha256') == r.get('meta', {}).get('source_sha256')
                          for x in reps)
        return {'task': r['task'], 'original': orig, 'replays': fps,
                'reproduced': all(fp == orig for fp in fps), 'same_source': same_source,
                'replay_detail': [{k: x.get(k) for k in ('status', 'stage', 'error', 'forward', 'backward',
                                                         'double', 'observed')} for x in reps]}

    with cf.ThreadPoolExecutor(len(slots)) as ex, open(out / 'replay.jsonl', 'a') as f:
        for res in ex.map(job, recs):
            f.write(json.dumps(res, default=str) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
