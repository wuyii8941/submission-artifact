"""Convert one regenerated WhiteFox seed run (wf_feedback.py output) to the tfk task contract.

Order = generation order (programs.jsonl `rank`, = step, fixed OPTS order, j). Conversion is the same
as the corpus arm: wf_convert_new.convert (WhiteFox CodeParser.split_func_tensor unchanged, 60 s
SIGALRM per file as baselines_v1 wf_convert_to.py); rank parity picks the mode (even: no_grad_inside
+ train(False), odd: static + train(True)). Failures are kept as status=convert_failed (counted
invalid, not executed).
Usage: python -I wf_convert_regen.py --run DIR/seed2026 --out tasks.jsonl [--start A --end B] [--jobs N --mem-gb G]

2026-12-01: the single-process conversion of the 100k run was OOM-killed by the kernel (one program made
split_func_tensor allocate ~500 GB). Conversion now runs in a process pool whose workers have an address-space
limit (RLIMIT_AS, --mem-gb, workers recycled), so one process can no longer grow without bound. WhiteFox's
split_func_tensor exec()s each input-creation line and silently drops lines that raise, so a MemoryError caused
by the limit would change the converted program. Every exec() MemoryError is therefore recorded, and those
programs are converted again in a second pass with a much larger limit (--big-mem-gb, 1 program per process),
as the original unlimited single-process converter did. Output order and per-program conversion are unchanged.
"""
import argparse, hashlib, json, multiprocessing as mp, resource, signal, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_argv, sys.argv = sys.argv, [sys.argv[0]]
import wf_convert_new as W  # noqa
sys.argv = _argv


class TO(Exception):
    pass


def _h(*_):
    raise TO('timeout >60s in split_func_tensor')


_RUN = None
_OOM = [False]


def _exec_watch(src, g=None, l=None):
    # bare exec(code) inside split_func_tensor must still run in that function's frame
    if g is None:
        f = sys._getframe(1)
        g, l = f.f_globals, (f.f_locals if l is None else l)
    try:
        return _builtin_exec(src, g, l) if l is not None else _builtin_exec(src, g)
    except BaseException as e:  # torch's CPU allocator raises RuntimeError("... can't allocate memory ...")
        if isinstance(e, MemoryError) or "can't allocate memory" in str(e) or 'out of memory' in str(e).lower():
            _OOM[0] = True
        raise


import builtins  # noqa
_builtin_exec = builtins.exec


def _init(run, mem_gb):
    global _RUN
    _RUN = Path(run)
    W.te.exec = _exec_watch   # module-global shadows the builtin inside template_exec only
    lim = int(mem_gb * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    signal.signal(signal.SIGALRM, _h)


def _one(r):
    rank = r['rank']
    code = (_RUN / r['file']).read_text()
    rec = {'rank': rank, 'file': r['file'], 'opt': r['opt'], 'step': r['step'],
           'orig_sha256': hashlib.sha256(code.encode()).hexdigest(), 'triggered_own': r.get('triggered_own')}
    _OOM[0] = False
    signal.alarm(60)
    try:
        src, mode = W.convert(code, rank)
        compile(src, r['file'], 'exec')
        rec.update(source=src, mode=mode, status='ok')
    except BaseException as e:  # noqa
        if isinstance(e, KeyboardInterrupt):
            raise
        rec.update(status='convert_failed', error=f'{type(e).__name__}: {e}'[:300],
                   mode='static' if rank % 2 else 'no_grad_inside', timeout=isinstance(e, TO))
    finally:
        signal.alarm(0)
    rec['oom'] = _OOM[0] or 'MemoryError' in rec.get('error', '')
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=32)
    ap.add_argument('--mem-gb', type=float, default=16)
    ap.add_argument('--big-jobs', type=int, default=2)
    ap.add_argument('--big-mem-gb', type=float, default=200)
    a = ap.parse_args()
    run = Path(a.run)
    recs = sorted((json.loads(l) for l in open(run / 'programs.jsonl')), key=lambda r: r['rank'])
    todo = [r for r in recs if r['rank'] >= a.start and (a.end is None or r['rank'] < a.end)]
    ap2 = {'big_mem_gb': a.big_mem_gb, 'big_jobs': a.big_jobs}
    ctx = mp.get_context('fork')
    with ctx.Pool(a.jobs, initializer=_init, initargs=(str(run), a.mem_gb), maxtasksperchild=500) as pool:
        out = list(pool.imap(_one, todo, chunksize=8))
    redo = [i for i, rec in enumerate(out) if rec['oom']]
    if redo:
        with ctx.Pool(a.big_jobs, initializer=_init, initargs=(str(run), a.big_mem_gb), maxtasksperchild=1) as pool:
            for i, rec in zip(redo, pool.imap(_one, [todo[i] for i in redo])):
                out[i] = rec
    still = [todo[i]['rank'] for i in redo if out[i]['oom']]
    stats = {'ok': 0, 'convert_failed': 0, 'timeout': 0}
    with open(a.out, 'w') as f:
        for rec in out:
            stats['timeout'] += bool(rec.pop('timeout', False))
            rec.pop('oom')
            stats[rec['status']] += 1
            f.write(json.dumps(rec) + '\n')
    ap2.update(reconverted_big_mem=[todo[i]['rank'] for i in redo],
               still_oom_after_big_mem=still)
    man = {'run': str(run.resolve()), 'n_programs': len(recs), 'start': a.start, 'end': a.end, 'stats': stats,
           'programs_sha256': hashlib.sha256((run / 'programs.jsonl').read_bytes()).hexdigest(),
           'jobs': a.jobs, 'mem_gb': a.mem_gb, **ap2}
    Path(a.out + '.manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man))


if __name__ == '__main__':
    main()
