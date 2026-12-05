#!/usr/bin/env python3
"""Dynamic GPU allocation for the OATest execution phase (added 2026-11-28, user request; timing only).

Why: A/C/B runs free their GPUs at different times, while each OATest seed runs its 100k-program execution
on the fixed 2 GPUs it was launched with. This daemon hands freed GPUs to OATest executions, seed 2026 first.

Rebalance(seed): kill the seed's current execution process(es), collect the task ids already executed
(across runs/OAT_s<seed>/results and every runs/OAT_s<seed>_x*/results), write the not-yet-executed `ok`
records (original order) to runs/OAT_s<seed>_x<N>/remaining.jsonl, and start one run_external shard per GPU
on a contiguous slice of it (out: runs/OAT_s<seed>_x<N>_g<gpu>). Each task keeps id = rank and seed =
seed*1e6 + rank, so sharding never changes what a program is; at merge time results are unioned by task id
(first occurrence wins; a few in-flight tasks may run twice and are de-duplicated).

runs/OAT_s<seed>.pid is pointed at this daemon while it manages the seed, so launch_all.sh keeps treating
OATest as running and never starts phase 2 early (phase 2 also waits for all 16 GPUs to be idle).
State: runs/gpu_alloc_state.json; log: runs/gpu_alloc.log.
"""
import glob, json, os, signal, subprocess, time
from pathlib import Path

ME = Path('/data1/tzh/new_experiments/main_eval_v1'); C = ME / 'code'; R = ME / 'runs'
P = '/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python'
SEEDS = [2026]   # user 2026-11-28: seeds 2027/2028 abandoned; all freed GPUs go to seed 2026
OWN = {2026: [0, 1], 2027: [2, 3], 2028: [4, 5]}  # GPUs each OATest job was launched with
# GPUs whose original runs give them back when they exit (launch_all.log); B/D runs share some GPUs, that's fine.
# GPUs freed by the abandoned seed-2027/2028 runs (immediately) and by seed-2026 runs when they finish.
DONOR = {'OAT_s2027': [2, 3], 'OAT_s2028': [4, 5], 'A_s2026': [6], 'C_s2026': [9], 'B_s2026_r2': [10, 11, 12, 13]}
ENV = dict(os.environ, TMPDIR='/data1/tzh/tmp', XDG_CACHE_HOME='/data1/tzh/cache/xdg',
           CUDA_CACHE_PATH='/data1/tzh/cache/nv_compute', PYTORCH_KERNEL_CACHE_PATH='/data1/tzh/cache/torch_kernels',
           PYTHONUNBUFFERED='1')
STATE = R / 'gpu_alloc_state.json'; LOG = R / 'gpu_alloc.log'


def log(m):
    with open(LOG, 'a') as f:
        f.write(time.strftime('%F %T ') + m + '\n')


def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except Exception:
        return False


def pidof(job):
    try:
        return int((R / f'{job}.pid').read_text().split()[0])
    except Exception:
        return None


def gen_done(seed):
    try:
        return any(l.startswith('DONE') for l in open(R / f'OAT_s{seed}' / 'prep' / 'gen.log'))
    except Exception:
        return False


def done_ids(seed):
    ids = set()
    for d in [R / f'OAT_s{seed}'] + [Path(p) for p in glob.glob(str(R / f'OAT_s{seed}_x*'))]:
        for f in glob.glob(str(d / 'results' / '*.jsonl')):
            for line in open(f):
                try:
                    r = json.loads(line); t = r.get('task') or {}
                    ids.add(t.get('id', r.get('id')))
                except Exception:
                    pass
    return ids


def load():
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {'seeds': {}}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


def free_pool(state):
    pool = []
    for job, gs in DONOR.items():
        p = pidof(job)
        if p is not None and not alive(p):
            pool += gs
    for seed, st in state['seeds'].items():          # OATest seeds that finished hand their GPUs on too
        if st.get('finished'):
            pool += st['gpus']
    used = {g for st in state['seeds'].values() if not st.get('finished') for g in st['gpus']}
    return sorted(set(pool) - used)


def rebalance(state, seed, gpus):
    st = state['seeds'].setdefault(str(seed), {'round': 0, 'pids': [], 'gpus': OWN[seed]})
    # stop current execution(s) of this seed
    victims = list(st['pids'])
    if st['round'] == 0:
        p = pidof(f'OAT_s{seed}')
        if p and p != os.getpid():
            victims.append(p)
    for p in victims:
        if alive(p):
            try:
                os.killpg(os.getpgid(p), signal.SIGTERM)
            except Exception:
                os.kill(p, signal.SIGTERM)
    time.sleep(20)
    done = done_ids(seed)
    recs = [json.loads(l) for l in open(R / f'OAT_s{seed}' / 'prep' / 'tasks.jsonl')]
    rem = [r for r in recs if r.get('status') == 'ok' and r['rank'] not in done]
    st['round'] += 1
    x = R / f'OAT_s{seed}_x{st["round"]}'; x.mkdir(parents=True, exist_ok=True)
    with open(x / 'remaining.jsonl', 'w') as f:
        for r in rem:
            f.write(json.dumps(r) + '\n')
    n, k = len(rem), len(gpus)
    pids = []
    for i, g in enumerate(gpus):
        a, b = n * i // k, n * (i + 1) // k
        if b <= a:
            continue
        out = R / f'OAT_s{seed}_x{st["round"]}_g{g}'
        cmd = [P, '-I', 'scripts/run_external.py', '--tasks', str(x / 'remaining.jsonl'), '--out', str(out),
               '--gpus', str(g), '--per-gpu', '2', '--python', P, '--seed', str(seed), '--seconds', '2000000',
               '--start', str(a), '--count', str(b - a), '--cov']
        pr = subprocess.Popen(cmd, cwd=C, env=ENV, stdout=open(str(out) + '.log', 'a'), stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, start_new_session=True)
        pids.append(pr.pid)
    st.update(pids=pids, gpus=gpus, finished=False)
    (R / f'OAT_s{seed}.pid').write_text(str(os.getpid()))   # keep launch_all holding OATest
    log(f'rebalance OAT_s{seed} round {st["round"]}: done={len(done)} remaining={n} gpus={gpus} pids={pids}')
    save(state)


def main():
    (R / 'gpu_alloc.pid').write_text(str(os.getpid()))
    state = load(); log('start')
    while True:
        for seed in SEEDS:
            st = state['seeds'].get(str(seed))
            if st and not st.get('finished') and st['pids'] and not any(alive(p) for p in st['pids']):
                st['finished'] = True; save(state)
                log(f'OAT_s{seed} execution finished on {st["gpus"]}; GPUs returned to pool')
        pool = free_pool(state)
        for seed in SEEDS:                               # seed 2026 gets freed GPUs first
            if not gen_done(seed):
                continue
            st = state['seeds'].get(str(seed))
            if st and st.get('finished'):
                continue
            cur = st['gpus'] if st else OWN[seed]
            if st is None and not pool:
                continue                                  # nothing to add yet; job_oat.sh runs as launched
            if pool:
                rebalance(state, seed, sorted(set(cur) | set(pool)))
                pool = free_pool(state)
        if all(gen_done(s) and state['seeds'].get(str(s), {}).get('finished') for s in SEEDS):
            log('all OATest executions managed here finished; exit'); break
        time.sleep(300)


if __name__ == '__main__':
    main()
