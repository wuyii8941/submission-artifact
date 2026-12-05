"""Pre-registered endpoints and qualification gates G1-G7 (PREREG.md).

Usage: python -I analysis/final.py --root qual3 [--gates] [--hours 0.5]
Reads each arm dir (A,B,C,D) under --root; writes <root>/final.json.
"""
import argparse, ast, collections, json, re, sys
from pathlib import Path

ARMS = ['A', 'B', 'C', 'D', 'OATF', 'WF']  # main_eval_v1: + OATest faithful, WhiteFox
MODEL = 'claude-opus-5-5'
INVALID = ('eager_invalid', 'unsupported', 'gen_failed')


def jl(p):
    if not p.exists():
        return []
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def results(d):
    rs = []
    for f in sorted((d / 'results').glob('*.jsonl')):
        rs += jl(f)
    return rs


def skeleton(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return None
    for n in ast.walk(t):
        if isinstance(n, ast.Constant):
            n.value = 0
        if isinstance(n, ast.Name) and not isinstance(getattr(n, 'ctx', None), ast.Load):
            n.id = '_'
    return ast.dump(t, annotate_fields=False)


def arm_stats(d):
    rs = results(d)
    st = collections.Counter(r.get('status') for r in rs)
    origin = lambda r: (r.get('task') or {}).get('origin', 'tool')
    tool = [r for r in rs if origin(r) != 'model']
    inv_tool = sum(1 for r in tool if r.get('status') in INVALID)
    opsets, skels = set(), set()
    bf16 = 0
    for r in rs:
        src = (r.get('task') or {}).get('source') or ''
        if 'bfloat16' in src and r.get('status') not in ('gen_failed',):
            bf16 += 1
        ops = (r.get('meta') or {}).get('ops')
        if ops:
            opsets.add(tuple(sorted(ops)))
        s = skeleton(src) if src else None
        if s:
            skels.add(hash(s))
    n = max(1, len(rs))
    tri = {}
    if (d / 'triage.json').exists():
        tri = json.loads((d / 'triage.json').read_text())
    mins = {p.stem for p in (d / 'minimized').glob('*.json')} if (d / 'minimized').exists() else set()
    causes = []
    for c in tri.get('clusters', []):
        if not c.get('reproduced') or str(c.get('label', '')).startswith('benign'):
            continue
        rep = str(c.get('representative'))
        causes.append({'label': c['label'], 'n': c['n'], 'rep': rep, 'minimized': rep in mins,
                       'known': str(c['label']).startswith('known:')})
    return {'programs': len(rs), 'status': dict(st), 'tool_programs': len(tool),
            'invalid_tool_frac': inv_tool / max(1, len(tool)), 'bf16_executed': bf16,
            'opsets_per_1k': 1000 * len(opsets) / n, 'skeletons_per_1k': 1000 * len(skels) / n,
            'alarms': st['candidate_numeric'] + st['candidate_crash'],
            'reproduced_clusters': (tri.get('summary') or {}).get('reproduced_clusters'),
            'candidate_root_causes': [c for c in causes if c['minimized']],
            'unminimized_reproduced': [c for c in causes if not c['minimized']],
            'triaged': bool(tri), 'minimized': len(mins)}


def g1(d):
    calls = jl(d / 'model_calls.jsonl')
    ok = {c['turn'] for c in calls if c.get('model') == MODEL and c.get('stop_reason') == 'end_turn'
          and str(c.get('id', '')).startswith('msg_')}
    bad = [r['task'].get('turn') for r in results(d)
           if (r.get('task') or {}).get('origin') == 'model' and r['task'].get('turn') not in ok]
    return len(bad) == 0 and bool(ok), f'ok_turns={len(ok)} unmatched={len(bad)}'


def g2(d, frozen):
    m = json.loads((d / 'manifest.json').read_text())
    keys = ('arm_sha256', 'code_sha256', 'llm_code_sha256')
    diff = [k for k in keys if k in frozen and m.get(k) != frozen[k]]
    finals = list(d.glob('controller_final*.json'))
    turns = [t['turn'] for t in jl(d / 'turns.jsonl')]
    mono = all(a < b for a, b in zip(turns, turns[1:]))
    model_arm = bool(m.get('model_arm'))
    ok = not diff and (not model_arm or (len(finals) == 1 and mono))
    return ok, f'sha_diff={diff} finals={len(finals)} turns_monotone={mono}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--gates', action='store_true')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--budget', type=int, default=100000, help='main_eval_v1 G7: project cost to this many programs')
    ap.add_argument('--cost-cap', type=float, default=400.0)
    a = ap.parse_args()
    root = Path(a.root)
    frozen = json.loads((root / 'FROZEN.json').read_text()) if (root / 'FROZEN.json').exists() else {}
    out = {'arms': {}, 'gates': {}}
    for arm in ARMS:
        d = root / arm
        if not d.exists():
            continue
        s = arm_stats(d)
        gpu_h = a.hours * 4 if a.hours >= 1 else a.hours  # qual: 1 GPU; 24h: 4 GPUs
        s['root_causes_per_gpu_h'] = len(s['candidate_root_causes']) / max(1e-9, gpu_h)
        fs = d / 'controller_final.json'
        if fs.exists():
            fin = json.loads(fs.read_text())
            s['model_cost'] = fin.get('cum_cost') or fin.get('cost')
            s['turns_done'] = fin.get('turns_done') or fin.get('turn')
        out['arms'][arm] = s
        if a.gates:
            g = {}
            model = arm in ('B', 'D')
            if model:
                g['G1'] = g1(d)
            g['G2'] = g2(d, frozen.get(arm, {}))
            live = s['programs'] >= 500 and (not model or len(jl(d / 'turns.jsonl')) >= 10)
            g['G3'] = (live, f"programs={s['programs']} turns={len(jl(d / 'turns.jsonl'))}")
            g['G4'] = (s['bf16_executed'] == 0 and s['invalid_tool_frac'] <= 0.5,
                       f"bf16={s['bf16_executed']} invalid_tool={s['invalid_tool_frac']:.2f}")
            g['G5'] = (s['triaged'] and not s['unminimized_reproduced'],
                       f"triaged={s['triaged']} unminimized={len(s['unminimized_reproduced'])}")
            if model:
                c = float(s.get('model_cost') or 0)
                # main_eval_v1 G7 (adapted): projected cost of one --budget-program run <= --cost-cap
                proj = c * a.budget / max(1, s['programs'])
                g['G7'] = (proj <= a.cost_cap, f'cost={c:.2f} programs={s["programs"]} projected_{a.budget}={proj:.1f} cap={a.cost_cap}')
            out['gates'][arm] = {k: {'pass': bool(v[0]), 'detail': v[1]} for k, v in g.items()}
    if a.gates:
        out['all_pass'] = all(x['pass'] for g in out['gates'].values() for x in g.values())
    (root / 'final.json').write_text(json.dumps(out, indent=1, default=str))
    json.dump({'gates': out['gates'], 'all_pass': out.get('all_pass')}, sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
