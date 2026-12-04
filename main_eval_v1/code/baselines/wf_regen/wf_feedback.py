"""WhiteFox feedback-loop driver, regenerated on torch 2.16.0.dev20261125 (main_eval_v1, option b).

Per seed (chain), per step k = 1, 2, ... until `--budget` programs have been GENERATED:
  1. Prompts, one per optimization (OPTS, 78 = 54 of the 61 released (6 gone on the nightly, fuse_conv_bn never fires) + the
     24 nightly sfdp patterns sfdp=6..29), requirement descriptions re-summarized on the nightly
     (REQ_DIR = whitefox/req_new, gpt-4.1-2025-04-14 via req_regen/summarize.py):
       - k == 1, or no triggering example yet: step-1 prompt REQ_DIR/req2test/<opt>.txt
         (built with WhiteFox's nl2test template, as Prompts/torch-inductor/req2test);
       - otherwise template-torch/feedback-loop-NL.txt filled with the requirement
         REQ_DIR/req/<opt>/<opt>_1.txt and 3 examples chosen by WhiteFox's
         prompt_gen.select_examples(use_rl=True) (Thompson sampling over Beta(alpha, beta)),
         formatted with prompt_gen.feedback_template (= prompt_gen.py mode "template_nl", num_model=3).
  2. StarCoder-GPTQ via vLLM (wf_gen_server.py), n=10 per prompt; the last step is truncated in
     fixed OPTS order so that exactly `budget` programs are generated.
  3. Every program is compiled on CPU and CUDA by wf_probe.py (WhiteFox trigger instrumentation).
  4. Update exactly as WhiteFox torch-exec/eval/match.py: file `<opt>_<j>` counts for every logged
     optimization `name` with `<opt>_<j>`.startswith(name) (verbatim quirk: unary=10_3 can count
     for unary=1); per_cnt[name]; each example selected for `name` this step gets
     alpha += per_cnt, beta += 10 - per_cnt; newly triggering programs (CodeParser.split_func_tensor,
     dedup on (model_code, input_code)) join the pool with (floor-avg alpha, floor-avg beta) of the
     updated selected examples, or (1, 1).
State is checkpointed after every step (resume restarts the unfinished step from scratch).
Formal execution (oracle, live coverage, K2) is separate: wf_convert_regen.py + run_external.py.
"""
import argparse, contextlib, hashlib, io, json, os, queue, select, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WF = Path('/data1/tzh/WhiteFox')
sys.path.insert(0, str(WF))
sys.path.insert(1, str(WF / 'torch-exec'))
sys.path.append('/data1/tzh/new_experiments/main_eval_v1/code/wfdeps')  # frozen copy of tfk_v1/baselines_v1/pydeps (2026-11-26)
import prompt_gen  # noqa  (WhiteFox: select_examples, feedback_template)
import template_exec as te  # noqa  (WhiteFox CodeParser)

MAIN_PY = '/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python'
VLLM_PY = '/data1/tzh/conda-envs/forkcert-vllm/bin/python'
MODEL = '/data1/tzh/models/starcoder-GPTQ'
REMOVED = ['replace_fx', 'cat_mm', 'cat_addmm',  # no definition left in torch/
           'binary_unary=4', 'binary_unary=6', 'binary_unary=10',  # linear binary+relu fusion dropped
           'fuse_conv_bn']  # user decision 2026-11-26: pre_grad.fuse_fx returns early with grad enabled -> never fires
# Requirement descriptions (config): REQ_DIR holds WhiteFox step-1 output regenerated on the nightly
# (req_regen/summarize.py: req2test/<opt>.txt, req/<opt>/<opt>_1.txt). Set REQ_DIR = WF with
# REQ2TEST/REQS below pointing at Prompts/... and Requirements/... to use the released descriptions.
REQ_DIR = Path(os.environ.get('WF_REQ_DIR', str(HERE.parents[2] / 'whitefox/req_new')))
REQ2TEST = REQ_DIR / 'req2test'   # released: WF / 'Prompts/torch-inductor/req2test'
REQS = REQ_DIR / 'req'            # released: WF / 'Requirements/torch-inductor/req'
ALL_OPTS = sorted(p.stem for p in REQ2TEST.glob('*.txt'))  # 79 = 55 released-surviving + sfdp=6..29; OPTS = 78 (minus fuse_conv_bn)
OPTS = [o for o in ALL_OPTS if o not in REMOVED]
BATCH = 10   # WhiteFox: 10 programs per optimization per iteration (match.py --batch_size 10)
KSHOT = 3    # WhiteFox: 3 triggering examples
STEP1 = {o: (REQ2TEST / f'{o}.txt').read_text() for o in OPTS}
NL = {o: (REQS / o / f'{o}_1.txt').read_text() for o in OPTS}
TEMPLATE = (WF / 'template-torch/feedback-loop-NL.txt').read_text()
NP_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()


def log(*a):
    with LOG_LOCK:
        print(time.strftime('%H:%M:%S'), *a, flush=True)


class Fut:
    def __init__(self):
        self.ev, self.val = threading.Event(), None

    def set(self, v):
        self.val = v; self.ev.set()

    def get(self):
        self.ev.wait(); return self.val


class Pool:
    """Thread per persistent subprocess; jobs are (payload, Fut)."""

    def __init__(self, name, specs, reply_timeout):
        self.q, self.name, self.reply_timeout = queue.Queue(), name, reply_timeout
        self.threads = [threading.Thread(target=self._loop, args=(s,), daemon=True) for s in specs]
        self.stats = {'restarts': 0, 'failed': 0}
        for t in self.threads:
            t.start()

    def submit(self, payload):
        f = Fut(); self.q.put((payload, f)); return f

    def _start(self, spec):
        p = subprocess.Popen(spec['cmd'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=open(spec['err'], 'a'), env=spec['env'], text=True, bufsize=1, cwd=str(HERE))
        line = self._read(p, spec.get('ready_timeout', 900))
        if line is None:
            p.kill(); p.wait()
            raise RuntimeError(f'{self.name}: server did not start ({spec["err"]})')
        return p

    @staticmethod
    def _read(p, timeout):
        end = time.time() + timeout
        while True:
            r, _, _ = select.select([p.stdout], [], [], max(0.0, end - time.time()))
            if not r:
                return None
            line = p.stdout.readline()
            if not line:
                return None
            try:
                return json.loads(line)
            except ValueError:
                continue

    def _loop(self, spec):
        p = None
        while True:
            payload, fut = self.q.get()
            for attempt in range(3):
                if p is None or p.poll() is not None:
                    try:
                        p = self._start(spec)
                    except Exception as e:  # noqa
                        log(self.name, 'start failed', e); time.sleep(30); p = None; continue
                p.stdin.write(json.dumps(payload) + '\n'); p.stdin.flush()
                res = self._read(p, self.reply_timeout(payload))
                if res is not None:
                    break
                p.kill(); p.wait(); p = None; self.stats['restarts'] += 1
                if not spec.get('retry', True):
                    break
            if res is None:
                self.stats['failed'] += 1
            fut.set(res)


def split_code(code):
    """match.py extract_code: (model_code, _, input_code) = CodeParser().split_func_tensor(code)."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model_code, _, input_code = te.CodeParser().split_func_tensor(code)
    return model_code, input_code


def make_prompt(tests, opt, rng_state):
    if not tests.get(opt):  # prompt_gen 'template_nl': no triggering tests -> step-1 prompt
        tests.pop(f'{opt}_selected', None)
        return STEP1[opt], rng_state
    with NP_LOCK:
        np.random.set_state(rng_state)
        idxs = prompt_gen.select_examples(tests[opt], KSHOT, use_rl=True)
        rng_state = np.random.get_state()
    tests[f'{opt}_selected'] = idxs
    infill = []
    for i in idxs:
        mc = '\n'.join(l for l in tests[opt][i]['model_code'].splitlines()
                       if not l.startswith('func =') and l.strip() != '').strip()
        ic = '\n'.join(l for l in tests[opt][i]['input_code'].strip().splitlines() if l != '').strip()
        infill.append(prompt_gen.feedback_template.format(mc, ic))
    return TEMPLATE.format(NL[opt].strip(), '\n'.join(infill)), rng_state


def update(tests, files_by_opt, trig_by_file):
    """WhiteFox torch-exec/eval/match.py (default batch_size 10)."""
    per_cnt, triggered = {}, {}
    for opt in OPTS:
        for stem in files_by_opt.get(opt, []):
            for name in trig_by_file.get(stem, ()):
                if not stem.startswith(name):
                    continue
                per_cnt[name] = per_cnt.get(name, 0) + 1
                triggered.setdefault(name, set()).add(stem)
    init = {}
    for opt in OPTS:
        sel = tests.get(f'{opt}_selected')
        if not sel:
            continue
        aa = bb = 0
        for i in sel:
            e = tests[opt][i]
            e['alpha'] = e.get('alpha', 1) + per_cnt.get(opt, 0)
            e['beta'] = e.get('beta', 1) + BATCH - per_cnt.get(opt, 0)
            aa += e['alpha']; bb += e['beta']
        init[opt] = (aa // len(sel), bb // len(sel))
    new = {}
    for name in sorted(triggered):
        seen, lst = set(), []
        for stem in sorted(triggered[name]):
            try:
                mc, ic = split_code(files_by_opt['_code'][stem])
            except Exception:
                continue
            if (mc, ic) in seen:
                continue
            seen.add((mc, ic))
            a, b = init.get(name, (1, 1))
            lst.append({'model_code': mc, 'input_code': ic, 'alpha': a, 'beta': b, 'src': stem})
        new[name] = lst
    merged = {o: tests.get(o, []) + new.get(o, []) for o in OPTS if tests.get(o) or new.get(o)}
    return merged, per_cnt, {k: len(v) for k, v in new.items()}


class Chain:
    def __init__(self, seed, a, gen, probe):
        self.seed, self.a, self.gen, self.probe = seed, a, gen, probe
        self.dir = Path(a.out) / f'seed{seed}'
        self.dir.mkdir(parents=True, exist_ok=True)
        ck = self.dir / 'state.json'
        if ck.exists():
            st = json.loads(ck.read_text())
            self.step, self.generated, self.tests = st['step'], st['generated'], st['tests']
            self.rng = tuple(st['rng'][:1]) + (np.array(st['rng'][1], dtype=np.uint32),) + tuple(st['rng'][2:])
            log(f'seed{seed}: resume after step {self.step}, generated {self.generated}')
        else:
            self.step, self.generated, self.tests = 0, 0, {}
            self.rng = np.random.RandomState(seed).get_state()

    def save(self):
        rng = [self.rng[0], self.rng[1].tolist(), *[int(x) if not isinstance(x, float) else x for x in self.rng[2:]]]
        tmp = self.dir / 'state.json.tmp'
        tmp.write_text(json.dumps({'step': self.step, 'generated': self.generated, 'tests': self.tests, 'rng': rng}))
        os.replace(tmp, self.dir / 'state.json')

    def run_step(self):
        k = self.step + 1
        remaining = self.a.budget - self.generated
        plan = []
        for opt in OPTS:
            n = min(BATCH, remaining - sum(x[1] for x in plan))
            if n > 0:
                plan.append((opt, n))
        tests = json.loads(json.dumps(self.tests))
        prompts = {}
        rng = self.rng
        for opt, _ in plan:
            prompts[opt], rng = make_prompt(tests, opt, rng)
        # generation, sharded across the gen pool
        t0 = time.time()
        sh = self.a.shard
        futs = []
        for i in range(0, len(plan), sh):
            part = plan[i:i + sh]
            futs.append((part, self.gen.submit({'job': f's{self.seed}k{k}i{i}', 'prompts': [prompts[o] for o, _ in part],
                                                'n': [n for _, n in part], 'seed': self.seed * 100000 + k * 100 + i})))
        sdir = self.dir / 'gen' / f'step{k}'
        files_by_opt, code_of, recs, ntok = {}, {}, [], 0
        for part, f in futs:
            res = f.get()
            if res is None:
                raise RuntimeError(f'seed{self.seed} step{k}: generation failed')
            ntok += res['tokens']
            for (opt, n), texts, fins in zip(part, res['outputs'], res['finish']):
                od = sdir / opt
                od.mkdir(parents=True, exist_ok=True)
                (od / 'prompt.txt').write_text(prompts[opt])
                for j, (txt, fin) in enumerate(zip(texts, fins), 1):
                    stem = f'{opt}_{j}'
                    (od / f'{stem}.py').write_text(txt)
                    files_by_opt.setdefault(opt, []).append(stem)
                    code_of[stem] = txt
                    recs.append({'step': k, 'opt': opt, 'j': j, 'file': f'gen/step{k}/{opt}/{stem}.py',
                                 'sha256': hashlib.sha256(txt.encode()).hexdigest(), 'finish': fin})
        t_gen = time.time() - t0
        # trigger probe on CPU and CUDA (WhiteFox: union of cpu and cuda match logs)
        t1 = time.time()
        pf = [(r, dev, self.probe[dev].submit({'id': f'{r["opt"]}_{r["j"]}', 'opt': r['opt'],
                                                'code': code_of[f'{r["opt"]}_{r["j"]}'], 'timeout': 60}))
              for r in recs for dev in ('cpu', 'cuda')]
        trig, prec = {}, []
        for r, dev, f in pf:
            res = f.get() or {'id': f'{r["opt"]}_{r["j"]}', 'status': 'probe_crash', 'opts': [], 'hits': []}
            res['device'] = dev
            prec.append(res)
            trig.setdefault(res['id'], set()).update(res['opts'])
        t_probe = time.time() - t1
        files_by_opt['_code'] = code_of
        merged, per_cnt, n_new = update(tests, files_by_opt, trig)
        # commit step
        order0 = self.generated
        with open(self.dir / 'programs.jsonl', 'a') as fp:
            for i, r in enumerate(recs):
                r['rank'] = order0 + i
                r['triggered_own'] = r['opt'] in trig.get(f'{r["opt"]}_{r["j"]}', ())
                fp.write(json.dumps(r) + '\n')
        with open(self.dir / 'probe.jsonl', 'a') as fp:
            for res in prec:
                res['step'] = k
                fp.write(json.dumps(res) + '\n')
        st = {'step': k, 'generated': len(recs), 'gen_tokens': ntok, 't_gen': t_gen, 't_probe': t_probe,
              'own_triggered': sum(r['triggered_own'] for r in recs), 'per_cnt': per_cnt, 'new_examples': n_new,
              'opts_with_examples': sum(1 for o in OPTS if merged.get(o)),
              'feedback_prompts': sum(1 for o, _ in plan if tests.get(f'{o}_selected')),
              'probe_status': {s: sum(1 for x in prec if x.get('status') == s) for s in {x.get('status') for x in prec}},
              'probe_cpu_s': sum(x.get('t', 0) for x in prec if x['device'] == 'cpu'),
              'probe_cuda_s': sum(x.get('t', 0) for x in prec if x['device'] == 'cuda'), 'wall': time.time()}
        with open(self.dir / 'steps.jsonl', 'a') as fp:
            fp.write(json.dumps(st) + '\n')
        self.tests, self.rng, self.step, self.generated = merged, rng, k, self.generated + len(recs)
        self.save()
        log(f'seed{self.seed} step{k}: gen {len(recs)} in {t_gen:.0f}s, probe {t_probe:.0f}s, own-trig {st["own_triggered"]}, '
            f'opts w/ examples {st["opts_with_examples"]}, total {self.generated}')

    def run(self):
        try:
            while self.generated < self.a.budget and (self.a.max_steps == 0 or self.step < self.a.max_steps):
                self.run_step()
        except Exception as e:  # noqa
            log(f'seed{self.seed}: FAILED {type(e).__name__}: {e}')
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=lambda s: [int(x) for x in s.split(',')], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--budget', type=int, default=100000)
    ap.add_argument('--max-steps', type=int, default=0, help='0 = until budget (pilot: 1-2)')
    ap.add_argument('--gen-gpus', type=lambda s: [int(x) for x in s.split(',')], required=True)
    ap.add_argument('--probe-gpus', type=lambda s: [int(x) for x in s.split(',')], required=True)
    ap.add_argument('--cuda-probes-per-gpu', type=int, default=6)
    ap.add_argument('--cpu-probes', type=int, default=16)
    ap.add_argument('--shard', type=int, default=11, help='prompts per generation job')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)
    base_env = {k: v for k, v in os.environ.items()}
    base_env.update(TMPDIR='/data1/tzh/tmp', XDG_CACHE_HOME='/data1/tzh/cache/xdg', HF_HUB_OFFLINE='1',
                    HF_HOME='/data1/tzh/cache/hf', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1',
                    PYTHONNOUSERSITE='1')
    gen_specs = []
    for g in a.gen_gpus:
        env = dict(base_env, CUDA_VISIBLE_DEVICES=str(g), VLLM_CACHE_ROOT=f'/data1/tzh/cache/vllm/gpu{g}',
                   TRITON_CACHE_DIR=f'/data1/tzh/cache/triton_vllm/gpu{g}')
        gen_specs.append({'cmd': [VLLM_PY, '-I', str(HERE / 'wf_gen_server.py'), MODEL], 'env': env,
                          'err': str(out / 'logs' / f'gen_gpu{g}.log'), 'ready_timeout': 900})
    gen = Pool('gen', gen_specs, reply_timeout=lambda p: 3600)
    probe = {}
    specs = []
    for i in range(a.cpu_probes):
        env = dict(base_env, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                   TORCHINDUCTOR_CACHE_DIR=f'/data1/tzh/cache/inductor_wfprobe/cpu{i}',
                   CXX='/data1/tzh/conda-envs/forkcert/bin/g++')
        specs.append({'cmd': [MAIN_PY, '-I', str(HERE / 'wf_probe.py'), '--device', 'cpu'], 'env': env,
                      'err': str(out / 'logs' / f'probe_cpu{i}.log'), 'ready_timeout': 300, 'retry': False})
    probe['cpu'] = Pool('probe_cpu', specs, reply_timeout=lambda p: 120)
    specs = []
    for g in a.probe_gpus:
        for i in range(a.cuda_probes_per_gpu):
            env = dict(base_env, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='1',
                       TORCHINDUCTOR_CACHE_DIR=f'/data1/tzh/cache/inductor_wfprobe/gpu{g}_{i}',
                       TRITON_CACHE_DIR=f'/data1/tzh/cache/triton_wfprobe/gpu{g}_{i}',
                       CXX='/data1/tzh/conda-envs/forkcert/bin/g++')
            specs.append({'cmd': [MAIN_PY, '-I', str(HERE / 'wf_probe.py'), '--device', 'cuda'], 'env': env,
                          'err': str(out / 'logs' / f'probe_gpu{g}_{i}.log'), 'ready_timeout': 300, 'retry': False})
    probe['cuda'] = Pool('probe_cuda', specs, reply_timeout=lambda p: 120)
    man = {'argv': sys.argv, 'req_dir': str(REQ_DIR), 'opts': OPTS, 'removed': REMOVED, 'start': time.time(),
           'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}}
    (out / f'manifest_{int(time.time())}.json').write_text(json.dumps(man, indent=1))
    chains = [Chain(s, a, gen, probe) for s in a.seeds]
    ths = [threading.Thread(target=c.run) for c in chains]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log('done', {c.seed: c.generated for c in chains}, 'gen pool', gen.stats, 'probe', probe['cpu'].stats, probe['cuda'].stats)


if __name__ == '__main__':
    main()
