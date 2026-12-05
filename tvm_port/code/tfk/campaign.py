"""Campaign supervisor: worker pool + feedback scheduler + durable logs.

Arm configuration (JSON) fields:
  name            arm label
  feedback        bool: rare-kernel-signature seed scheduling + switch-point learning
  condition       dict passed to ConditionState (p_native, p_log, max_rank, max_log2, max_numel)
  modes           {mode: weight}; modes are static | dynamic | inference | double_backward
  p_mutate        probability of re-conditioning a corpus seed instead of a fresh TorchFuzz seed

Signature levels recorded for every compiled program (no predefined target list):
  L1 decision        (kind, reduction hint)
  L2 kernel          (kind, reduction hint, fused-op token string)
  L3 kernel x cond   L2 + Inductor's own size_hints (power-of-2 iteration-space buckets)
"""
import shutil
import argparse
import collections
import hashlib
import json
import os
import random
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sig_levels(k):
    l1 = (k['kind'], k['rhint'])
    l2 = l1 + (k['ops'],)
    l3 = l2 + (k['size_hints'],)
    return ('|'.join(map(str, l1)), '|'.join(map(str, l2)), '|'.join(map(str, l3)))


class Scheduler:
    def __init__(self, arm, base_seed):
        self.arm = arm
        self.rng = random.Random(base_seed)
        self.next_fresh = base_seed
        self.task_id = 0
        self.hits = {1: collections.Counter(), 2: collections.Counter(), 3: collections.Counter()}
        self.corpus = []  # entries: {seed, salt, sigs3}
        self.points = collections.defaultdict(dict)  # axis -> numel -> set(decision)
        self.pool = []
        self.pool_set = set()
        self.boundaries = set()  # (key, lo, hi) with lo+1==hi and different decisions
        # single-axis probes: key (seed, salt, draw index) -> {value: kernel-kind tuple}
        self.probes = collections.defaultdict(dict)
        self.probe_queue = collections.deque()  # (entry index, draw index, value)
        self.probe_axes = {}  # (key, value) -> {axis: max numel}
        self.switch_catalog = set()  # (axis, numel below, numel above)
        self.modes = list(arm['modes'].items())
        self.lock = threading.Lock()
        # Operator sources are allocated by their recent yield of new fused-kernel
        # signatures (K2): decayed counts, with a fixed exploration floor.
        self.src_yield = {'torchfuzz': [1.0, 1.0], 'opinfo': [1.0, 1.0]}  # [new K2, tasks]
        self.max_programs = 0  # 0 = unlimited; otherwise number of dispatched tasks

    def finished(self):
        return bool(self.max_programs) and self.task_id >= self.max_programs

    def _value_kind(self):
        kinds = list(self.arm.get('value_kinds', {'native': 1.0}).items())
        r, acc = self.rng.random() * sum(w for _, w in kinds), 0.0
        for k, w in kinds:
            acc += w
            if r <= acc:
                return k
        return kinds[-1][0]

    def _source(self):
        if not self.arm.get('source_bandit'):
            return self.arm.get('p_opinfo', 0.0)
        floor = self.arm.get('source_floor', 0.2)
        r = {k: v[0] / v[1] for k, v in self.src_yield.items()}
        share = r['opinfo'] / (r['opinfo'] + r['torchfuzz'])
        share = min(1 - floor, max(floor, share))
        return 1.0 if self.rng.random() < share else 0.0

    def _mode(self):
        r, acc = self.rng.random() * sum(w for _, w in self.modes), 0.0
        for m, w in self.modes:
            acc += w
            if r <= acc:
                return m
        return self.modes[-1][0]

    def next_task(self):
        with self.lock:
            if self.max_programs and self.task_id >= self.max_programs:
                return None
            self.task_id += 1
            params = dict(self.arm.get('condition', {}))
            origin = 'fresh'
            if self.arm.get('feedback') and self.corpus and self.rng.random() < self.arm.get('p_mutate', 0.5):
                weights = [1.0 / (1 + min(self.hits[3][s] for s in e['sigs3'])) for e in self.corpus]
                if self.probe_queue and self.rng.random() < 0.5:
                    ei, di, val = self.probe_queue.popleft()
                    e = self.corpus[ei]
                    seed, salt, origin = e['seed'], e['salt'], 'probe'
                    mode = e['mode']
                    params['overrides'] = {**e.get('overrides', {}), str(di): val}
                    params['probe'] = [ei, di, val]
                else:
                    ei = self.rng.choices(range(len(self.corpus)), weights)[0]
                    e = self.corpus[ei]
                    if e['draws'] and self.rng.random() < self.arm.get('p_probe', 0.5):
                        di = self.rng.randrange(len(e['draws']))
                        cur = max(1, e['draws'][di])
                        choices = [cur * 2, max(1, cur // 2), cur + 1, max(1, cur - 1),
                                   (1 << self.rng.randint(1, 14)) + self.rng.choice((-1, 0, 1))]
                        if self.pool:
                            choices.append(self.rng.choice(self.pool))
                        val = self.rng.choice(choices)
                        seed, salt, origin = e['seed'], e['salt'], 'probe'
                        mode = e['mode']
                        params['overrides'] = {**e.get('overrides', {}), str(di): val}
                        params['probe'] = [ei, di, val]
                    else:
                        seed, salt, origin = e['seed'], self.rng.randrange(1, 1 << 30), 'mutate'
                        mode = self._mode()
                p_op = e['p_opinfo']
                params['value_kind'] = e.get('value_kind', 'native') if origin == 'probe' else self._value_kind()
            else:
                params['value_kind'] = self._value_kind()
                seed, salt = self.next_fresh, 0
                self.next_fresh += 1
                mode = self._mode()
                p_op = self._source()
            params['p_opinfo'] = p_op
            params['cond_salt'] = salt
            if origin == 'fresh' or origin == 'mutate':
                params.pop('overrides', None)
            if self.arm.get('feedback'):
                params['pool'] = list(self.pool)
            return {'id': self.task_id, 'seed': seed, 'mode': mode, 'params': params,
                    'origin': origin}

    def _learn_points(self, kernels):
        for k in kernels:
            # A switch point is a change of the kernel kind Inductor selects
            # (e.g. persistent vs looped reduction, scan vs split scan) along
            # one axis, holding the fused ops and every other axis fixed.
            decision = k['kind']
            numels = k.get('numels') or {}
            for axis, n in numels.items():
                others = tuple(sorted((a, v) for a, v in numels.items() if a != axis))
                self.points[(k['ops'], axis, others)].setdefault(n, set()).add(decision)
        # Bisection: between adjacent observed numels on one axis whose decision
        # sets differ, propose the midpoint; when adjacent, record a boundary.
        new = []
        for axis, pts in self.points.items():
            xs = sorted(pts)
            for a, b in zip(xs, xs[1:]):
                if not pts[a].isdisjoint(pts[b]):
                    continue
                if b - a <= 1:
                    self.boundaries.add((axis, a, b))
                    for v in (a, b):
                        if v not in self.pool_set:
                            new.append(v)
                elif b / max(a, 1) < 64:
                    mid = (a + b) // 2
                    if mid not in self.pool_set:
                        new.append(mid)
        for v in new:
            if v > 1 and v not in self.pool_set:
                self.pool_set.add(v)
                self.pool.append(v)
        if len(self.pool) > 256:
            drop = self.pool[:-256]
            self.pool = self.pool[-256:]
            self.pool_set.difference_update(drop)

    def _learn_probe(self, probe, kernels):
        ei, di, val = probe
        e = self.corpus[ei]
        key = (e['seed'], e['salt'], di)
        pts = self.probes[key]
        if not pts and di < len(e['draws']):
            pts[e['draws'][di]] = e['kinds']  # the unmodified program is the first point
        pts[val] = tuple(sorted(k['kind'] for k in kernels))

        def axes(ks):
            m = {}
            for k in ks:
                for ax, n in (k.get('numels') or {}).items():
                    m[ax] = max(m.get(ax, 0), n)
            return m
        self.probe_axes[(key, val)] = axes(kernels)
        xs = sorted(pts)
        for a, b in zip(xs, xs[1:]):
            if pts[a] == pts[b]:
                continue
            if b - a <= 1:
                if (key, a, b) not in self.boundaries:
                    self.boundaries.add((key, a, b))
                    xa, xb = self.probe_axes.get((key, a), {}), self.probe_axes.get((key, b), {})
                    for ax in set(xa) & set(xb):
                        if xa[ax] != xb[ax]:
                            self.switch_catalog.add((ax, min(xa[ax], xb[ax]), max(xa[ax], xb[ax])))
                    for v in (a, b):
                        if v > 1 and v not in self.pool_set:
                            self.pool_set.add(v)
                            self.pool.append(v)
            else:
                mid = (a + b) // 2
                if mid not in pts and len(self.probe_queue) < 4096:
                    self.probe_queue.append((ei, di, mid))

    def observe(self, task, res):
        obs = res.get('observed') or {}
        kernels = obs.get('kernels') or []
        new = {1: 0, 2: 0, 3: 0}
        sigs3 = []
        with self.lock:
            for k in kernels:
                for lvl, s in zip((1, 2, 3), sig_levels(k)):
                    if self.hits[lvl][s] == 0:
                        new[lvl] += 1
                    self.hits[lvl][s] += 1
                    if lvl == 3:
                        sigs3.append(s)
            if self.arm.get('feedback'):
                probe = task['params'].get('probe')
                if probe and kernels:
                    self._learn_probe(probe, kernels)
                draws = [d[2] for d in ((res.get('meta') or {}).get('condition_draws') or [])]
                if sigs3 and (new[3] or new[2]) and task['params'].get('cond_salt') is not None:
                    self.corpus.append({'seed': task['seed'], 'salt': task['params'].get('cond_salt', 0),
                                        'sigs3': sorted(set(sigs3)), 'draws': draws,
                                        'kinds': tuple(sorted(k['kind'] for k in kernels)),
                                        'mode': task['mode'], 'p_opinfo': task['params'].get('p_opinfo', 0.0),
                                        'overrides': dict(task['params'].get('overrides') or {}),
                                        'value_kind': task['params'].get('value_kind', 'native')})
            if task.get('origin') == 'fresh':
                src = 'opinfo' if task['params'].get('p_opinfo', 0.0) >= 1.0 else 'torchfuzz'
                y = self.src_yield[src]
                y[0] = 0.999 * y[0] + new[2]
                y[1] = 0.999 * y[1] + 1
        return new

    def snapshot(self):
        with self.lock:
            return {'l1': len(self.hits[1]), 'l2': len(self.hits[2]), 'l3': len(self.hits[3]),
                    'corpus': len(self.corpus), 'pool': len(self.pool),
                    'boundaries': len(self.boundaries), 'probe_queue': len(self.probe_queue),
                    'probe_keys': len(self.probes), 'switch_catalog': len(self.switch_catalog),
                    'src_yield': {k: round(v[0] / v[1], 4) for k, v in self.src_yield.items()}}


class Campaign:
    def __init__(self, a, arm, scheduler=None):
        self.a, self.arm = a, arm
        self.out = Path(a.out).resolve()
        (self.out / 'results').mkdir(parents=True, exist_ok=True)
        (self.out / 'candidates').mkdir(exist_ok=True)
        self.sched = scheduler or Scheduler(arm, a.seed)
        self.sched.max_programs = getattr(a, 'max_programs', 0) or self.sched.max_programs
        self.code_root = Path(getattr(a, 'code_root', None) or ROOT)
        self.start = time.time()
        self.deadline = self.start + a.seconds
        self.wlock = threading.Lock()
        self.counts = collections.Counter()
        self.first_seen = {}
        self.done = False

    def write(self, rec):
        hour = int((time.time() - self.start) // 3600)
        cov = rec.pop('cov', None)
        line = json.dumps(rec, default=str)
        with self.wlock:
            if cov is not None:
                (self.out / 'cov').mkdir(exist_ok=True)
                with open(self.out / 'cov' / f'hour{hour:02d}.jsonl', 'a') as f:
                    f.write(json.dumps({'id': (rec.get('task') or {}).get('id'), 'slot': rec.get('slot'),
                                        'pid': rec.get('worker_pid'), **cov}) + '\n')
            with open(self.out / 'results' / f'hour{hour:02d}.jsonl', 'a') as f:
                f.write(line + '\n')
            self.counts[rec.get('status')] += 1
            if rec.get('status', '').startswith('candidate') and rec.get('source'):
                name = f"{rec['status']}_{rec['task']['id']:07d}"
                (self.out / 'candidates' / f'{name}.py').write_text(rec['source'])

    def spawn(self, slot, gpu):
        cache = self.out / 'cache' / f'slot{slot}'
        # compile caches are regenerable; reset per worker lifetime to bound disk use
        for sub in ('ind', 'tri', 'tmp', 'xdg'):
            shutil.rmtree(cache / sub, ignore_errors=True)
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(cache / 'ind'),
                   TRITON_CACHE_DIR=str(cache / 'tri'), TMPDIR=str(cache / 'tmp'),
                   XDG_CACHE_HOME=str(cache / 'xdg'), PYTHONWARNINGS='ignore',
                   CXX=self.a.cxx, PYTHONHASHSEED='0', TFK_OP_POOL=self.arm.get('op_pool', 'full'))
        env.update({k: str(v) for k, v in (self.arm.get('worker_env') or {}).items()})  # TVM port: e.g. LD_PRELOAD
        (cache / 'tmp').mkdir(exist_ok=True)
        log = open(self.out / f'worker_slot{slot}.log', 'a')
        p = subprocess.Popen([self.a.python, '-m', self.arm.get('worker', 'tfk.worker'), '--recycle', str(self.a.recycle)] + (['--cov'] if getattr(self.a, 'cov', False) else []),
                             cwd=str(self.code_root), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=log, text=True, bufsize=1)
        ready = self._readline(p, 300)
        if ready is None:
            p.kill()
            raise RuntimeError(f'worker slot {slot} failed to start')
        info = json.loads(ready)
        with self.wlock:
            with open(self.out / 'workers.jsonl', 'a') as f:
                f.write(json.dumps(dict(info, slot=slot, gpu=gpu, t=time.time())) + '\n')
        return p

    @staticmethod
    def _readline(p, timeout):
        r, _, _ = select.select([p.stdout], [], [], timeout)
        if not r:
            return None
        line = p.stdout.readline()
        return line or None

    def slot_loop(self, slot, gpu):
        p = None
        while time.time() < self.deadline:
            if p is None or p.poll() is not None:
                p = self.spawn(slot, gpu)
            task = self.sched.next_task()
            if task is None:
                if self.sched.finished():
                    break
                time.sleep(0.5)
                continue
            t0 = time.time()
            try:
                p.stdin.write(json.dumps(task) + '\n')
                p.stdin.flush()
            except BrokenPipeError:
                p = None
                continue
            line = self._readline(p, self.a.task_timeout)
            if line is None:
                status = 'timeout' if p.poll() is None else 'worker_died'
                p.kill()
                p.wait()
                p = None
                res = {'status': status}
            else:
                res = json.loads(line)
                if res.get('worker_fatal'):
                    p.stdin.close()
                    p.wait()
                    p = None
            new = self.sched.observe(task, res) if 'observed' in res else {}
            rec = dict(res, task=task, slot=slot, gpu=gpu, t_wall=time.time() - t0,
                       t_rel=time.time() - self.start, new_sigs=new)
            self.write(rec)
        if p is not None and p.poll() is None:
            p.stdin.close()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()

    def heartbeat(self):
        while time.time() < self.deadline + 5 and not self.done:
            snap = dict(self.sched.snapshot(), t_rel=time.time() - self.start, counts=dict(self.counts))
            with open(self.out / 'heartbeat.jsonl', 'a') as f:
                f.write(json.dumps(snap) + '\n')
            time.sleep(60)

    def run(self):
        slots = [(i, g) for i, g in enumerate(g for g in self.a.gpus for _ in range(self.a.per_gpu))]
        threads = [threading.Thread(target=self.slot_loop, args=s, daemon=True) for s in slots]
        hb = threading.Thread(target=self.heartbeat, daemon=True)
        hb.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.done = True
        final = dict(self.sched.snapshot(), counts=dict(self.counts), seconds=time.time() - self.start,
                     pool=self.sched.pool, boundaries=sorted(self.sched.boundaries),
                     switch_catalog=sorted(self.sched.switch_catalog))
        (self.out / 'final_state.json').write_text(json.dumps(final, indent=1, default=str))
        with open(self.out / 'sig_hits.json', 'w') as f:
            json.dump({str(k): dict(v) for k, v in self.sched.hits.items()}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help='arm JSON file')
    ap.add_argument('--python', required=True)
    ap.add_argument('--gpus', required=True, type=lambda s: [int(x) for x in s.split(',')])
    ap.add_argument('--per-gpu', type=int, default=1)
    ap.add_argument('--seconds', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--task-timeout', type=float, default=180)
    ap.add_argument('--recycle', type=int, default=300)
    ap.add_argument('--cxx', default='/data1/tzh/conda-envs/forkcert/bin/g++')
    ap.add_argument('--max-programs', type=int, default=0)
    ap.add_argument('--cov', action='store_true')
    a = ap.parse_args()
    arm = json.loads(Path(a.arm).read_text())
    prepare(a, arm)
    Campaign(a, arm).run()


def prepare(a, arm, extra=None):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Freeze the code: workers (and later replays) import tfk/ and vendor/ from this copy.
    import shutil
    snap = out / 'code'
    if not snap.exists():
        shutil.copytree(ROOT / 'tfk', snap / 'tfk', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT / 'vendor', snap / 'vendor', ignore=shutil.ignore_patterns('__pycache__'))
        for dep in ('pydeps', 'covdeps'):
            if (ROOT / dep).exists():
                shutil.copytree(ROOT / dep, snap / dep, ignore=shutil.ignore_patterns('__pycache__'))
    a.code_root = str(snap)
    manifest = {'argv': sys.argv, 'arm': arm, 'arm_sha256': hashlib.sha256(Path(a.arm).read_bytes()).hexdigest(),
                'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((snap / 'tfk').glob('*.py'))},
                'code_root': str(snap),
                'start': time.time(), **(extra or {})}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
