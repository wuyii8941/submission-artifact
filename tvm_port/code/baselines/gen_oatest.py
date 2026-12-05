"""OATest-Inductor (our port): fuzz driver, port of OATest ORT/run_fuzz_ort.py (Fuzzer.fuzz / single_task).

- DonorPool: Inductor-test donors (donors/*/donors.*.jsonl, sorted file order), max_num=5000, clustered
  by test id (analogue of the ORT pass directory).  BaseIRsPool: 40 NNSmith seeds (seeds/seeds.jsonl), cluster 'default'.
- Loop over donor clusters and donors; for each donor `_sample_n_seeds(pool, 5, None)` (fuzz_mod "random");
  each (seed, donor) pair -> splice_fx.synthesize (combine_models_random, dataflow level) -> one program.
- Each valid program is checked with the OATest differential oracle (oat_oracle.py; 5 parallel workers,
  as the artifact runs the 5 single_tasks of a donor in parallel); passing programs join the seed pool under
  the label "__".join(donor passes + seed passes - 'default').
- Every synthesized mutant counts as one program (total_mutant_num); stops at --n.
Output: tasks.jsonl in the run_external contract (rank, status, mode, source, + provenance).
"""
import argparse, glob, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/data1/tzh/new_experiments/main_eval_v1/oatest')  # donors/ and seeds/ re-extracted on the target nightly (P5)
sys.path.insert(0, str(HERE))
import splice_fx as S  # noqa  (sets random.seed(2024) like the artifact's splice module)
import torch  # noqa

# FAITHFUL: OATest uses the optimizer unit tests only (paper: 'all tests in onnxruntime/test/optimizer');
# test_torchinductor.py is Inductor's per-op lowering suite (analogue of ORT's provider/kernel tests), so it is excluded.
EXCLUDE = {'test_torchinductor'}


class IRs:
    def __init__(self, ident, ir, pass_name):
        self.filename, self.ir, self.pass_name = ident, ir, pass_name


def _sample_n_seeds(seed_pool, num, rng, target_cluster=None):
    out = []
    names = list(seed_pool.keys())
    if target_cluster and target_cluster in names:
        num = min(num, len(seed_pool[target_cluster]))
        return [(target_cluster, s) for s in rng.sample(seed_pool[target_cluster], num)]
    for _ in range(num):
        c = rng.choice(names)
        out.append((c, rng.choice(seed_pool[c])))
    return out


# ------------------------------------------------------------------ codegen (graph -> tfk program)
def py(a):
    if isinstance(a, dict):
        if '$v' in a:
            return a['$v']
        if '$l' in a:
            return '[' + ', '.join(py(x) for x in a['$l']) + ']'
        if '$t' in a:
            xs = [py(x) for x in a['$t']]
            return '(' + ', '.join(xs) + (',)' if len(xs) == 1 else ')')
        if '$d' in a:
            return '{' + ', '.join(f'{k!r}: {py(v)}' for k, v in a['$d'].items()) + '}'
        if '$dtype' in a:
            return f'torch.{a["$dtype"]}'
        if '$dev' in a:
            return "torch.device('cuda')"
        if '$layout' in a:
            return a['$layout'] if a['$layout'].startswith('torch.') else 'torch.' + a['$layout']
        if '$mf' in a:
            return f'torch.{a["$mf"]}'
        if '$f' in a:
            return f'float({a["$f"]!r})'
        if '$c' in a:
            return f'complex({a["$c"][0]!r}, {a["$c"][1]!r})'
    if isinstance(a, list):
        return '[' + ', '.join(py(x) for x in a) + ']'
    return repr(a)


NP_OK = {'float32', 'float16', 'float64', 'int64', 'int32', 'int16', 'int8', 'uint8', 'bool'}


def codegen(g, inseed):
    ins = [i['name'] for i in g['inputs']]
    L = ['import operator', 'import numpy as np', 'import torch', '', '',
         f'def fuzzed_program({", ".join(ins)}):']
    for nd in g['nodes']:
        tgt = 'operator.getitem' if nd['target'] == 'getitem' else 'torch.ops.' + nd['target']
        parts = [py(x) for x in nd['args']] + [f'{k}={py(v)}' for k, v in nd['kwargs'].items()]
        L.append(f'    {nd["name"]} = {tgt}({", ".join(parts)})')
    outs = g['outputs']
    L.append('    return (' + ', '.join(outs) + (',)' if len(outs) == 1 else ')'))
    L += ['', '', '# OATest random_input: np.random.rand(*shape).astype(dtype)', f'np.random.seed({inseed})',
          'args = (']
    for i in g['inputs']:
        shape = tuple(d if d > 0 else 1 for d in i['shape'])
        dt = i['dtype']
        if dt in NP_OK:
            L.append(f"    torch.from_numpy(np.asarray(np.random.rand(*{shape!r})).astype({dt!r})).to('cuda'),")
        else:
            L.append(f"    torch.from_numpy(np.asarray(np.random.rand(*{shape!r})).astype('float32')).to('cuda').to(torch.{dt}),")
    L.append(')')
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------ oracle workers
class Oracles:
    def __init__(self, gpus, cache_root, timeout):
        self.gpus, self.cache_root, self.timeout = gpus, cache_root, timeout
        self.procs = [None] * len(gpus)

    def _start(self, k):
        env = dict(os.environ)
        d = Path(self.cache_root) / f'slot{k}'
        env.update(CUDA_VISIBLE_DEVICES=str(self.gpus[k]), TORCHINDUCTOR_CACHE_DIR=str(d / 'inductor'),
                   TRITON_CACHE_DIR=str(d / 'triton'), XDG_CACHE_HOME=str(d / 'xdg'), PYTHONUNBUFFERED='1')
        self.procs[k] = subprocess.Popen([sys.executable, '-I', str(HERE / 'oat_oracle.py')], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True,
                                         start_new_session=True)  # own group: kill also reaps its compile workers
        self.n_used = 0

    def _kill(self, k):
        import signal
        try:
            os.killpg(self.procs[k].pid, signal.SIGKILL)
        except Exception:
            pass
        self.procs[k].wait(); self.procs[k] = None

    def run(self, items):
        """items: list of (id, source); returns {id: (ok, err)}. Review fix 2026-11-26: a donor batch has
        up to 5 programs but job_oat.sh gives 4 slots (2 GPUs x 2) -> IndexError; run in chunks of
        len(gpus) instead (verdicts unchanged, each program still gets its own slot)."""
        if len(items) > len(self.gpus):
            res = {}
            for i in range(0, len(items), len(self.gpus)):
                res.update(self._run(items[i:i + len(self.gpus)]))
            return res
        return self._run(items)

    def _run(self, items):
        import select
        res, live = {}, {}
        for k, (i, src) in enumerate(items):
            p = self.procs[k]
            if p is None or p.poll() is not None:
                self._start(k)
                p = self.procs[k]
            p.stdin.write(json.dumps({'id': i, 'source': src}) + '\n')
            p.stdin.flush()
            live[p.stdout.fileno()] = (k, i)
        t0 = time.time()
        while live:
            left = self.timeout - (time.time() - t0)
            if left <= 0:
                break
            r, _, _ = select.select(list(live), [], [], left)
            for fd in r:
                k, i = live.pop(fd)
                line = self.procs[k].stdout.readline()
                if not line:
                    res[i] = (False, 'ORACLE_CRASH')
                    self.procs[k] = None
                else:
                    o = json.loads(line)
                    res[i] = (o['ok'], o['err'])
                    if not o['ok']:  # FAITHFUL: artifact uses a fresh process per test; drop possibly-poisoned CUDA context
                        self._kill(k)
        for fd, (k, i) in live.items():
            res[i] = (False, 'ORACLE_TIMEOUT')
            self._kill(k)
        return res

    def close(self):
        for k, p in enumerate(self.procs):
            if p is not None:
                self._kill(k)


# ------------------------------------------------------------------ main
def load_pool(paths, max_num, default_cluster=None):
    pool, stats = {}, {'loaded': 0, 'dropped': {}}
    cnt = 0
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            c = default_cluster or r['cluster']
            try:
                prefix = ('s' if default_cluster else 'd') + r['id'][:6] + '_'
                g = S.from_code(r['code'], r['inputs'], prefix)
                S.infer(g)
            except Exception as e:
                k = f'{type(e).__name__}: {str(e)[:40]}'
                k = 'get_attr constant' if 'get_attr' in str(e) or '_tensor_constant' in str(e) else type(e).__name__
                stats['dropped'][k] = stats['dropped'].get(k, 0) + 1
                continue
            pool.setdefault(c, []).append(IRs(r['id'], g, c))
            cnt += 1
            stats['loaded'] += 1
            if cnt >= max_num:
                return pool, stats
    return pool, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--gpus', type=lambda s: [int(x) for x in s.split(',')], required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--timeout', type=float, default=180)
    a = ap.parse_args()
    rng = random.Random(a.seed)  # driver RNG (seed sampling); splice RNG is random.seed(2024) as in the artifact
    donor_files = sorted([p for p in glob.glob(str(BASE / 'donors' / '*' / 'donors.*.jsonl')) if Path(p).parent.name not in EXCLUDE])
    donors, dstats = load_pool(donor_files, 5000)
    seeds, sstats = load_pool([str(BASE / 'seeds' / 'seeds.jsonl')], 40, default_cluster='default')
    man = {'tool': 'OATest-Inductor (faithful)', 'artifact': 'github.com/ShenQingchao/OATest@7a56232', 'seed': a.seed,
           'n': a.n, 'torch': torch.__version__, 'donor_files': [str(Path(p).relative_to(BASE)) for p in donor_files],
           'donor_pool': dstats, 'donor_clusters': len(donors), 'seed_pool': sstats,
           'sources_sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                              for f in ['splice_fx.py', 'gen_oatest.py', 'oat_oracle.py', ]} | {'seeds/seeds.jsonl': hashlib.sha256((BASE / 'seeds/seeds.jsonl').read_bytes()).hexdigest()}, 'excluded_donor_files': sorted(EXCLUDE), 'variant': 'faithful'}
    print(json.dumps(man), flush=True)
    orc = Oracles(a.gpus, a.cache, a.timeout)
    stats = {'ok': 0, 'synth_invalid': 0, 'synth_none': 0, 'oracle_pass': 0, 'oracle_fail': 0, 'pool_added': 0}
    total = 0
    t0 = time.time()
    out = open(a.out, 'w')
    try:
        while total < a.n:
            for cl in list(donors.keys()):
                for donor in donors[cl]:
                    if total >= a.n:
                        break
                    dpass = cl.split('__')
                    batch, recs = [], []
                    for scl, seed in _sample_n_seeds(seeds, 5, rng, None):
                        if total >= a.n:
                            break
                        passes = [p for p in dpass + scl.split('__') if p != 'default']
                        rank = total
                        total += 1
                        rec = {'rank': rank, 'mode': 'no_grad_inside', 'donor_id': donor.filename, 'donor_cluster': cl,
                               'seed_id': seed.filename, 'seed_cluster': scl, 'seed_depth': len(scl.split('__')) if scl != 'default' else 0}
                        res = S.synthesize(seed.ir, donor.ir)
                        if res is None:
                            rec.update(status='synth_none', error='no splice point')
                            stats['synth_none'] += 1
                        elif res is False:
                            rec.update(status='synth_invalid', error=getattr(S.synthesize, 'last_error', 'invalid synthesized graph'))
                            stats['synth_invalid'] += 1
                        else:
                            src = codegen(res, a.seed * 1000000 + rank)
                            rec.update(status='ok', source=src, n_nodes=len(res['nodes']))
                            stats['ok'] += 1
                            batch.append((rank, src, res, passes))
                        recs.append(rec)
                    verdict = orc.run([(r, s) for r, s, _, _ in batch]) if batch else {}
                    for rank, src, g, passes in batch:
                        ok, err = verdict[rank]
                        for rec in recs:
                            if rec['rank'] == rank:
                                rec['oat_verdict'] = 'pass' if ok else 'fail'
                                rec['oat_error'] = err
                        if ok:
                            stats['oracle_pass'] += 1
                            label = '__'.join(passes) or 'default'
                            seeds.setdefault(label, []).append(IRs(f'm{rank}', g, label))
                            stats['pool_added'] += 1
                        else:
                            stats['oracle_fail'] += 1
                    for rec in recs:
                        out.write(json.dumps(rec) + '\n')
                    out.flush()
                    if total % 200 < 5:
                        print(f'[{time.time() - t0:.0f}s] total={total} {stats}', flush=True)
                if total >= a.n:
                    break
    finally:
        out.close()
        orc.close()
    man['stats'] = stats
    man['wall_s'] = time.time() - t0
    man['tasks_sha256'] = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
    Path(a.out + '.manifest.json').write_text(json.dumps(man, indent=1))
    print('DONE', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
