"""Model arms B (Opus 5.5 + native TorchFuzz) and D (Opus 5.5 + TFK).

One sequential model conversation-per-turn (stateless turns: system + one user
message carrying results/summary).  Each turn's programs (model-written and
tool-generated) go into a queue consumed by the ordinary campaign workers, so
execution, oracle, logging, replay, triage and coverage are identical to arms A/C.

Provenance: every model call is logged (request id, model, usage, cost, stop
reason, raw JSON) in model_calls.jsonl; every task carries origin
('model' | 'tool' | 'fill'), turn and call index.  No model fallback: a refusal
is logged and the turn retried once, then skipped.
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'llmdeps'))
sys.path.insert(0, str(HERE))
from tfk import campaign as C  # noqa: E402
from tfk.triage import norm_msg  # noqa: E402
import prompts as P  # noqa: E402
# E6 (TVM model arms): TFK_TVM_PROMPTS=1 swaps in the TVM prompt text and the arms/tvm_*.json configs.
# The PyTorch protocol is untouched when the variable is unset (the frozen prompts stay the default).
TVM = os.environ.get('TFK_TVM_PROMPTS') == '1'
if TVM:
    import prompts_tvm as P  # noqa: E402,F811

PRICE = {'in': 4.0, 'out': 20.0, 'cache_read': 0.20, 'cache_write': 5.0}  # USD / MTok, Opus 5.5
MODEL = 'claude-opus-5-5'
BASE = {'B': json.loads((ROOT / 'arms' / ('tvm_torchfuzz.json' if TVM else 'tf_native.json')).read_text()),
        'D': json.loads((ROOT / 'arms' / ('tvm_ours.json' if TVM else 'tfk_full.json')).read_text())}
OPINFO = P.OPS['opinfo']
TF_DEFAULT = P.OPS['torchfuzz_default']
TF_FULL = set(P.OPS['full'])


def cost_of(u):
    return (u.input_tokens * PRICE['in'] + u.output_tokens * PRICE['out'] +
            (u.cache_read_input_tokens or 0) * PRICE['cache_read'] +
            (u.cache_creation_input_tokens or 0) * PRICE['cache_write']) / 1e6


class FeedScheduler(C.Scheduler):
    """Scheduler whose dispatch order comes from a queue filled by the controller.
    For D the inherited TFK machinery (corpus, probes, switch points) produces the
    tool programs and learns from every observed program, as in arm C."""

    def __init__(self, arm_key, base_seed):
        super().__init__(copy.deepcopy(BASE[arm_key]), base_seed)
        self.queue = collections.deque()
        self.qlock = threading.Lock()
        self.closed = False
        self.ids = 0

    def finished(self):
        return self.closed and not self.queue

    def next_task(self):
        with self.qlock:
            return self.queue.popleft() if self.queue else None

    def new_id(self):
        with self.qlock:
            self.ids += 1
            return self.ids

    def tool_task(self, arm_over, extra_params):
        saved = self.arm
        self.arm = arm_over
        self.modes = list(arm_over['modes'].items())
        try:
            t = C.Scheduler.next_task(self)  # increments self.task_id (unused for ids)
        finally:
            self.arm = saved
            self.modes = list(saved['modes'].items())
        t['params'].update(extra_params)
        return t
def _weights(w, keys):
    if not w:
        return None
    out = {k: max(0.0, float(w.get(k, 0) or 0)) for k in keys}
    return out if sum(out.values()) > 0 else None


def build_tool_tasks(arm_key, sched, req, n, rng, notes):
    """Translate a validated tool request into n tasks. Invalid fields are
    dropped (reported back to the model in notes), never silently repaired."""
    tasks = []
    if arm_key == 'B':
        ops = [o for o in (req.get('supported_ops') or []) if o in TF_FULL]
        bad = [o for o in (req.get('supported_ops') or []) if o not in TF_FULL]
        if bad:
            notes.append(f'ignored unknown TorchFuzz ops: {bad[:8]}')
        depth = req.get('max_depth')
        if depth is not None and not 1 <= int(depth) <= 6:
            notes.append(f'max_depth {depth} out of range; default used')
            depth = None
        extra = {'supported_ops': ops or list(TF_DEFAULT)}
        if depth:
            extra['max_depth'] = int(depth)
        for _ in range(n):
            tasks.append(sched.tool_task(BASE['B'], dict(extra)))
        return tasks
    arm = copy.deepcopy(BASE['D'])
    mw = _weights(req.get('mode_weights'), arm['modes'])
    if mw:
        arm['modes'] = mw
    vw = _weights(req.get('value_weights'), arm['value_kinds'])
    if vw:
        arm['value_kinds'] = vw
    se = req.get('size_emphasis') or 'default'
    if se == 'large':
        arm['condition'].update(p_native=0.2, p_log=0.6)
    elif se == 'boundary':
        arm['condition'].update(p_native=0.2, p_log=0.2)  # remaining mass: learned switch-point pool
    pats = []
    for p in (req.get('focus_ops') or [])[:12]:
        try:
            rx = re.compile(p)
        except re.error:
            notes.append(f'invalid regex ignored: {p!r}')
            continue
        if any(rx.search(k) for k in OPINFO):
            pats.append(p)
        else:
            notes.append(f'focus regex matches no OpInfo operator: {p!r}')
    frac = min(0.7, max(0.0, float(req.get('focus_fraction') or 0.0)))
    filt = '|'.join(f'(?:{p})' for p in pats)
    for _ in range(n):
        t = sched.tool_task(arm, {})
        if filt and t['params'].get('p_opinfo', 0) >= 1.0 and rng.random() < frac:
            t['params']['opinfo_filter'] = filt
        tasks.append(t)
    return tasks


def own_task(sched, prog, turn, k):
    src = prog['code']
    seed = int(hashlib.sha256(src.encode()).hexdigest()[:8], 16)
    return {'id': 0, 'seed': seed, 'mode': prog['mode'], 'source': src,
            'params': {'value_kind': 'native'}, 'origin': 'model', 'via': 'model',
            'turn': turn, 'k': k, 'rationale': prog.get('rationale', '')[:300]}


def outcome(rec):
    st = rec.get('status')
    if st == 'candidate_crash' or st in ('eager_invalid', 'unsupported', 'gen_failed'):
        return st, norm_msg(rec.get('error'))[:200]
    if st == 'candidate_numeric':
        kinds = sorted({f"{ph}:{m.get('kind')}" for ph in ('forward', 'backward', 'double')
                        for m in rec.get(ph, [])})
        return st, ','.join(kinds)
    return st, ''


def failure_sig(rec):
    st, msg = outcome(rec)
    if st == 'candidate_crash':
        return f'crash[{rec.get("stage")}] {msg}'
    if st == 'candidate_numeric':
        ops = sorted({o for o in (rec.get('meta') or {}).get('ops', []) if o != 'constant'})[:6]
        return f'numeric[{msg}] ops={ops}'
    return None
class TransientAPIError(Exception):
    pass


class LLMCampaign(C.Campaign):
    def __init__(self, a, arm_key):
        self.arm_key = arm_key
        sched = FeedScheduler(arm_key, a.seed)
        arm = dict(BASE[arm_key], name=f'llm_{arm_key}', op_pool='full')
        super().__init__(a, arm, scheduler=sched)
        self.sched.max_programs = 0
        self.cv = threading.Condition()
        self.pending = set()
        self.turn_recs = []
        self.programs_queued = 0
        self.sigs = collections.OrderedDict()
        self.status_by_origin = collections.defaultdict(collections.Counter)
        self.seen_numel = set()
        self.cost = 0.0

    def write(self, rec):
        super().write(rec)
        t = rec.get('task') or {}
        self.status_by_origin[t.get('via', '?')][rec.get('status')] += 1
        s = failure_sig(rec)
        for k in (rec.get('observed') or {}).get('kernels') or []:
            for ax, n in (k.get('numels') or {}).items():
                self.seen_numel.add((ax, n))
        with self.cv:
            if s and s not in self.sigs:
                self.sigs[s] = t.get('turn')
            if t.get('id') in self.pending:
                self.pending.discard(t['id'])
                self.turn_recs.append(rec)
                self.cv.notify_all()

    def enqueue(self, tasks, turn):
        with self.cv:
            for t in tasks:
                t['id'] = self.sched.new_id()
                t['turn'] = turn
                self.pending.add(t['id'])
            self.turn_recs = []
        with self.sched.qlock:
            self.sched.queue.extend(tasks)
        self.programs_queued += len(tasks)

    def wait_turn(self, timeout):
        end = time.time() + timeout
        with self.cv:
            while self.pending and time.time() < end and time.time() < self.deadline:
                self.cv.wait(5)
            left = len(self.pending)
            self.pending.clear()
            return list(self.turn_recs), left
    # ---------- feedback text shown to the model ----------
    def last_results(self, recs, notes):
        own = sorted([r for r in recs if r['task'].get('via') == 'model'], key=lambda r: r['task']['k'])
        tool = [r for r in recs if r['task'].get('via') != 'model']
        lines = []
        for r in own:
            st, msg = outcome(r)
            lines.append(f"- own program {r['task']['k']} ({r['task']['mode']}): {st}" + (f" | {msg}" if msg else ''))
        if not own:
            lines.append('- no own programs')
        cnt = collections.Counter(r.get('status') for r in tool)
        lines.append(f'- tool batch: {len(tool)} programs; status counts {dict(cnt)}')
        fails = collections.Counter(failure_sig(r) for r in tool if failure_sig(r))
        for s, c in fails.most_common(10):
            lines.append(f'    x{c} {s}')
        if self.arm_key == 'D':
            lines.append(self.kernel_digest(recs))
        lines += [f'- note: {n}' for n in notes]
        return '\n'.join(lines)

    def kernel_digest(self, recs):
        kinds = collections.Counter()
        newk2 = []
        for r in recs:
            for k in (r.get('observed') or {}).get('kernels') or []:
                kinds[k['kind']] += 1
            if (r.get('new_sigs') or {}).get(2):
                for k in (r.get('observed') or {}).get('kernels') or []:
                    if k['ops'] not in newk2:
                        newk2.append(k['ops'])
        h2 = self.sched.hits[2]
        rare = [s for s, _ in sorted(h2.items(), key=lambda x: x[1])[:5]]
        cat = sorted(self.sched.switch_catalog)
        one_side = [(ax, lo, hi) for ax, lo, hi in cat
                    if ((ax, lo) in self.seen_numel) != ((ax, hi) in self.seen_numel)]
        sy = {k: round(v[0] / v[1], 4) for k, v in self.sched.src_yield.items()}
        return ('- kernel digest: kinds this turn ' + json.dumps(dict(kinds)) +
                f'; new fused kernels this turn {len(newk2)}: {newk2[:10]}' +
                f'; rarest fused-kernel signatures so far: {rare}' +
                f'; switch points found {len(cat)} (e.g. {cat[-6:]}), exercised on one side only: {one_side[:8]}' +
                f'; new-fused-kernel yield per program by source: {sy}')

    def summary(self):
        s = self.sched.snapshot()
        return (f"programs executed {sum(sum(c.values()) for c in self.status_by_origin.values())}; "
                f"own-program statuses {dict(self.status_by_origin['model'])}; "
                f"tool statuses {dict(self.status_by_origin['tool'])}; "
                f"kernel decisions seen {s['l1']}, fused kernels {s['l2']}, kernel x size {s['l3']}")

    def known(self):
        ks = list(self.sigs)
        txt = '\n'.join(f'- {k[:220]}' for k in ks[-60:])
        return (f'({len(ks)} total, last 60 shown)\n' if len(ks) > 60 else '') + (txt or '- none yet')
    # ---------- model loop ----------
    def call_model(self, client, system, user, turn, attempt):
        t0 = time.time()
        rec = {'turn': turn, 'attempt': attempt, 't_rel': t0 - self.start, 'user_sha': hashlib.sha256(user.encode()).hexdigest()}
        try:
            r = client.messages.create(
                model=MODEL, max_tokens=self.a.max_tokens,
                system=[{'type': 'text', 'text': system, 'cache_control': {'type': 'ephemeral'}}],
                messages=[{'role': 'user', 'content': user}],
                output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': P.schema(self.arm_key)}})
        except Exception as e:  # SDK already retried 429/5xx/connection
            rec.update(error=f'{type(e).__name__}: {e}'[:1000], latency=time.time() - t0)
            import anthropic
            # review fix 2026-11-26: relay-side failures (401/402/403/408) are also infrastructure
            # outages and must not consume a turn
            transient = isinstance(e, (anthropic.APIConnectionError, anthropic.APITimeoutError,
                                       anthropic.InternalServerError, anthropic.RateLimitError,
                                       anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                                       anthropic.PaymentRequiredError, anthropic.RequestTimeoutError))
            rec['transient'] = transient
            self.log_call(rec)
            if transient:  # deviation R-1: infrastructure errors never consume a turn
                raise TransientAPIError(rec['error'])
            return None
        c = cost_of(r.usage)
        self.cost += c
        text = ''.join(b.text for b in r.content if b.type == 'text')
        rec.update(id=r.id, model=r.model, stop_reason=r.stop_reason,
                   stop_details=getattr(r, 'stop_details', None) and str(r.stop_details),
                   usage=r.usage.model_dump(), cost=c, cum_cost=self.cost, latency=time.time() - t0, raw=text)
        self.log_call(rec)
        if r.stop_reason != 'end_turn' or r.model != MODEL:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def log_call(self, rec):
        with open(self.out / 'model_calls.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=str) + '\n')

    def ask(self, client, system, user, turn):
        """Two attempts per turn as before; transient API errors retry the same turn with
        exponential backoff, the outage is logged and the arm clock is paused (deviation R-1)."""
        backoff, t_out = 30.0, None
        while True:
            try:
                out = self.call_model(client, system, user, turn, 0) or self.call_model(client, system, user, turn, 1)
            except TransientAPIError as e:
                if t_out is None:
                    t_out = time.time()
                    self.log_outage({'event': 'start', 'turn': turn, 't_rel': t_out - self.start, 'error': str(e)[:300]})
                time.sleep(backoff)
                backoff = min(600.0, backoff * 2)
                continue
            if t_out is not None:
                dur = time.time() - t_out
                self.deadline += dur
                self.log_outage({'event': 'end', 'turn': turn, 't_rel': time.time() - self.start,
                                 'duration_s': dur, 'deadline_extended_s': dur})
            return out

    def log_outage(self, rec):
        with open(self.out / 'outages.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')

    def restore(self, src, upto):
        """Rebuild controller + scheduler state at the end of turn upto-1 from a previous run's
        non-fill records (deviation R-2). Records are replayed, not re-executed."""
        src = Path(src)
        recs = []
        for f in sorted((src / 'results').glob('*.jsonl')):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    t = r.get('task') or {}
                    if t.get('via') != 'fill' and (t.get('turn') or 0) < upto:
                        recs.append(r)
        recs.sort(key=lambda r: r.get('t_rel') or 0)
        for r in recs:
            t = r['task']
            if 'observed' in r:
                self.sched.observe(t, r)
            self.status_by_origin[t.get('via', '?')][r.get('status')] += 1
            for k in (r.get('observed') or {}).get('kernels') or []:
                for ax, n in (k.get('numels') or {}).items():
                    self.seen_numel.add((ax, n))
            s = failure_sig(r)
            if s and s not in self.sigs:
                self.sigs[s] = t.get('turn')
        turns = [json.loads(l) for l in open(src / 'turns.jsonl') if l.strip()]
        self.programs_queued = sum(t['n_own'] + t['n_tool'] for t in turns if t['turn'] < upto)
        calls = [json.loads(l) for l in open(src / 'model_calls.jsonl') if l.strip()]
        self.cost = sum(c.get('cost') or 0 for c in calls)
        with self.sched.qlock:
            self.sched.ids = max(self.sched.ids, 100000)  # new task ids start above the old run's
        prev = [t for t in turns if t['turn'] == upto - 1]
        last_recs = [r for r in recs if r['task'].get('turn') == upto - 1]
        self.resume_last = self.last_results(last_recs, prev[-1]['notes'] if prev else [])
        info = {'resume_from': str(src), 'resume_turn': upto, 'records_replayed': len(recs),
                'programs_queued': self.programs_queued, 'cost': self.cost, 'sigs': len(self.sigs),
                'sched': self.sched.snapshot()}
        (self.out / 'resume_state.json').write_text(json.dumps(info, indent=1, default=str))

    def controller(self):
        import anthropic
        # review fix 2026-11-26: the relay URL is pinned here instead of inherited from the launching
        # shell's ANTHROPIC_BASE_URL (unset in a plain login shell -> api.anthropic.com -> 401 per turn)
        client = anthropic.Anthropic(api_key=Path(self.a.key_file).read_text().strip(), base_url=self.a.base_url,
                                     max_retries=4, timeout=600)
        system = P.system(self.arm_key, self.a.turns, self.a.budget)
        rng = random.Random(self.a.seed ^ 0xD1CE)
        last, notes = 'none (first turn)', []
        first = 1
        if self.a.resume_from:
            self.restore(self.a.resume_from, self.a.resume_turn)
            last, first = self.resume_last, self.a.resume_turn
        stop = 'turns'
        try:
            for turn in range(first, self.a.turns + 1):
                t_turn = time.time()
                remaining = self.a.budget - self.programs_queued
                if remaining <= 0:
                    stop = 'budget'
                    break
                if self.cost >= self.a.cost_cap:
                    stop = 'cost_cap'
                    break
                if time.time() > self.deadline - 60:
                    stop = 'deadline'
                    break
                user = P.USER.format(turn=turn, turns=self.a.turns, remaining_programs=remaining,
                                     last_turn_results=last, campaign_summary=self.summary(),
                                     known_signatures=self.known())
                out = self.ask(client, system, user, turn)
                notes = []
                if out is None:
                    last = 'your previous response was unusable (refusal, truncation or invalid JSON); nothing was run.'
                    continue
                progs = [p for p in (out.get('programs') or [])][:8]
                if len(out.get('programs') or []) > 8:
                    notes.append('more than 8 own programs; extra ignored')
                progs = progs[:remaining]
                req = out.get('tool_request') or {}
                n_tool = max(0, min(100, int(req.get('count') or 0), remaining - len(progs)))
                tasks = [own_task(self.sched, p, turn, k) for k, p in enumerate(progs)]
                try:
                    tasks += build_tool_tasks(self.arm_key, self.sched, req, n_tool, rng, notes)
                except Exception as e:
                    notes.append(f'tool request rejected: {type(e).__name__}: {e}'[:300])
                for t in tasks:
                    t.setdefault('via', 'tool')
                self.enqueue(tasks, turn)
                with open(self.out / 'turns.jsonl', 'a') as f:
                    f.write(json.dumps({'turn': turn, 'plan': out.get('plan'), 'n_own': len(progs), 'n_tool': n_tool,
                                        'tool_request': req, 'notes': notes, 'cum_cost': self.cost,
                                        't_rel': time.time() - self.start}) + '\n')
                recs, left = self.wait_turn(self.a.turn_timeout)
                if left:
                    notes.append(f'{left} programs still running at turn timeout; results not shown')
                last = self.last_results(recs, notes)
                # Fixed cadence (deviation Q3-2): equal turn rate for B and D, bounded cost.
                pause = t_turn + self.a.min_turn_interval - time.time()
                if pause > 0:
                    time.sleep(min(pause, max(0.0, self.deadline - 60 - time.time())))
            # Pre-registered fill: unused program budget is spent by the arm's tool with default request.
            # review fix 2026-11-26: PREREG §2 says a run that stops on turns or cost before the budget is
            # reported at the programs reached (not extended); the old unconditional fill contradicted it.
            while self.a.fill and stop == 'turns' and time.time() < self.deadline - 30:
                remaining = self.a.budget - self.programs_queued
                if remaining <= 0:
                    break
                n = min(200, remaining)
                fill = build_tool_tasks(self.arm_key, self.sched, {'count': n}, n, rng, [])
                for t in fill:
                    t['via'] = 'fill'
                self.enqueue(fill, self.a.turns + 1)
                self.wait_turn(self.deadline - time.time())
        finally:
            (self.out / 'controller_final.json').write_text(json.dumps(
                {'stop': stop, 'programs_queued': self.programs_queued, 'cost': self.cost}, indent=1))
            self.sched.closed = True

    def run(self):
        th = threading.Thread(target=self.controller, daemon=True)
        th.start()
        super().run()
        th.join(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['B', 'D'])
    ap.add_argument('--python', required=True)
    ap.add_argument('--gpus', required=True, type=lambda s: [int(x) for x in s.split(',')])
    ap.add_argument('--per-gpu', type=int, default=2)
    ap.add_argument('--seconds', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--turns', type=int, default=1500)
    ap.add_argument('--budget', type=int, default=100000)
    ap.add_argument('--cost-cap', type=float, default=120.0)
    ap.add_argument('--max-tokens', type=int, default=16000)
    ap.add_argument('--min-turn-interval', type=float, default=0.0)
    ap.add_argument('--turn-timeout', type=float, default=900)
    ap.add_argument('--key-file', default='/data1/tzh/new_experiments/tfk_v1/secrets/anthropic_key')
    ap.add_argument('--base-url', default='https://api.88api.ai', help='third-party relay (same for B and D)')
    ap.add_argument('--task-timeout', type=float, default=180)
    ap.add_argument('--recycle', type=int, default=300)
    ap.add_argument('--resume-from', default=None)
    ap.add_argument('--resume-turn', type=int, default=1)
    ap.add_argument('--cxx', default='/data1/tzh/conda-envs/forkcert/bin/g++')
    ap.add_argument('--cov', action='store_true')
    ap.add_argument('--fill', action='store_true', help='spend unused budget after the last turn with default tool requests (off: PREREG)')
    a = ap.parse_args()
    key = a.arm
    a.arm = str(ROOT / 'arms' / (('tvm_torchfuzz.json' if key == 'B' else 'tvm_ours.json') if TVM
                                 else ('tf_native.json' if key == 'B' else 'tfk_full.json')))
    arm = dict(BASE[key], name=f'llm_{key}', op_pool='full')
    import shutil
    a.out = str(Path(a.out).resolve())
    llm_snap = Path(a.out) / 'llm_code'
    if not llm_snap.exists():
        shutil.copytree(HERE, llm_snap, ignore=shutil.ignore_patterns('__pycache__'))
    C.prepare(a, arm, extra={'model': MODEL, 'effort': 'low', 'turns': a.turns, 'budget': a.budget,
                             'cost_cap': a.cost_cap, 'min_turn_interval': a.min_turn_interval, 'model_arm': key,
                             'base_url': a.base_url, 'fill': a.fill,
                             'llm_code_sha256': {q.name: hashlib.sha256(q.read_bytes()).hexdigest()
                                                 for q in sorted(llm_snap.glob('*.py'))},
                             'system_prompt': P.system(key, a.turns, a.budget)})
    LLMCampaign(a, key).run()


if __name__ == '__main__':
    main()
