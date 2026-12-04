"""Supervisor: interleave A/B/C/D sample tasks over a pool of coverage workers."""
import argparse, gzip, json, os, queue, shutil, subprocess, sys, threading, time
from pathlib import Path
BASE = Path('/data1/tzh/new_experiments/tfk_v1/cov_v1')
PY = '/data1/tzh/conda-envs/forkcert/bin/python'
ap = argparse.ArgumentParser()
ap.add_argument('--gpus', required=True); ap.add_argument('--per-gpu', type=int, default=2)
ap.add_argument('--n', type=int, default=2000); ap.add_argument('--out', required=True)
ap.add_argument('--recycle', type=int, default=100); ap.add_argument('--tlimit', type=int, default=180)
a = ap.parse_args()
out = Path(a.out); (out / 'raw').mkdir(parents=True, exist_ok=True)
done = set()
for arm in 'ABCD':
    f = out / 'raw' / f'{arm}.jsonl.gz'
    if f.exists():
        try:
            with gzip.open(f, 'rt') as fh:
                for l in fh:
                    try: done.add((arm, json.loads(l)['rank']))
                    except Exception: pass
        except EOFError: pass
samples = {arm: [json.loads(l) for l in open(BASE / 'sample' / f'{arm}.jsonl')][:a.n] for arm in 'ABCD'}
q = queue.Queue()
for i in range(a.n):
    for arm in 'ABCD':
        if i < len(samples[arm]) and (arm, i) not in done: q.put(samples[arm][i])
total = q.qsize(); print('todo', total, 'already', len(done), flush=True)
lock = threading.Lock(); fhs = {arm: gzip.open(out / 'raw' / f'{arm}.jsonl.gz', 'at') for arm in 'ABCD'}
cnt = {'n': 0}; t_start = time.time()

def write(rec):
    with lock:
        fhs[rec['arm']].write(json.dumps(rec, separators=(',', ':')) + '\n'); fhs[rec['arm']].flush()
        cnt['n'] += 1
        if cnt['n'] % 50 == 0:
            print(f"{cnt['n']}/{total} {time.time()-t_start:.0f}s", flush=True)

def readline(p, timeout):
    res = []
    th = threading.Thread(target=lambda: res.append(p.stdout.readline()), daemon=True); th.start(); th.join(timeout)
    return res[0] if res else None

def slot(sid, gpu):
    cache = BASE / 'cache' / f'{out.name}_slot{sid}'
    log = open(out / f'worker_slot{sid}.log', 'a')
    p = None
    while True:
        if p is None:
            for sub in ('ind', 'tri', 'tmp', 'xdg'): shutil.rmtree(cache / sub, ignore_errors=True)
            (cache / 'tmp').mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(cache / 'ind'),
                       TRITON_CACHE_DIR=str(cache / 'tri'), TMPDIR=str(cache / 'tmp'), XDG_CACHE_HOME=str(cache / 'xdg'),
                       TORCHINDUCTOR_FORCE_DISABLE_CACHES='1', PYTHONWARNINGS='ignore', PYTHONHASHSEED='0',
                       CXX='/data1/tzh/conda-envs/forkcert/bin/g++', TORCHINDUCTOR_COMPILE_THREADS='1')
            p = subprocess.Popen([PY, '-I', str(BASE / 'scripts' / 'cov_worker.py'), str(a.recycle), str(a.tlimit)],
                                 cwd=str(BASE), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
            if readline(p, 600) is None:
                p.kill(); p.wait(); p = None; time.sleep(10); continue
        try: t = q.get_nowait()
        except queue.Empty: break
        try:
            p.stdin.write(json.dumps(t) + '\n'); p.stdin.flush()
            line = readline(p, a.tlimit + 120)
        except BrokenPipeError:
            line = None
        rec = None
        if line:
            try: rec = json.loads(line)
            except Exception: rec = None
        if rec is None:
            st = 'worker_died' if p.poll() is not None else 'hard_timeout'
            rec = {'arm': t['arm'], 'rank': t['rank'], 'id': t['id'], 'status': st, 'lines': {}, 'arcs': {}}
            p.kill(); p.wait(); p = None
        write(rec)
        if p is not None and (rec.get('exit') or p.poll() is not None):
            try: p.stdin.close()
            except Exception: pass
            try: p.wait(timeout=60)
            except Exception: p.kill(); p.wait()
            p = None
    if p is not None:
        p.stdin.close(); p.wait(timeout=60)
    shutil.rmtree(cache, ignore_errors=True)

gpus = [int(g) for g in a.gpus.split(',')]
ths = [threading.Thread(target=slot, args=(i, gpus[i % len(gpus)])) for i in range(len(gpus) * a.per_gpu)]
for th in ths: th.start()
for th in ths: th.join()
for f in fhs.values(): f.close()
print('DONE', cnt['n'], f'{time.time()-t_start:.0f}s', flush=True)
