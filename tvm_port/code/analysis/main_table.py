"""main_eval_v1 frozen main-table script (PLAN §4/§5/§7, PREREG §4/§5).

Input layout: ROOT/<arm>_s<seed>/ (arm in A, OAT, WF, B, C, D), as written by launch_all.sh.
External arms (OAT, WF) are found through manifest.json `tasks_file` (prep/tasks*.jsonl, one line per
GENERATED program, status != ok = synthesis/conversion failure, not executed).

Per run (arm, seed):
  generated, executed, valid_frac (= executed and not in INVALID, over generated; synthesis /
  conversion failures, gen_failed, eager_invalid, unsupported are invalid), status counts,
  lines, branches, K2 (final, and curves vs program count on the executed axis and, for every arm,
  the generated axis; for A/B/C/D both axes coincide), candidate clusters (2/2 reproduced, minimised,
  triage label not benign) and, given --rc FILE, root causes and new root causes,
  wall time (execution; plus generation for OAT/WF), GPU hours, LLM cost, outages.
Per arm: 3-seed mean/min/max of every numeric column; unique lines / branches / K2 / root causes
  (pooled over the arm's seeds, minus the union of all other arms).
Stats: for each (C|D) vs baseline (A, OAT, WF, B) and D vs C: Mann-Whitney U (two-sided, scipy) and
  Vargha-Delaney A12 (P(X>Y) + 0.5 P(X=Y), X = Ours arm).

Root-cause mapping (--rc, made by the one-person mechanism dedup): JSON list or JSONL of
  {"run": "C_s2026", "rep": "<triage representative id>", "rc": "<root-cause id>",
   "status": "new" | "known" | "benign" | "reject"}.
  benign / reject entries are dropped; candidate clusters missing from the map are counted in
  `rc_unmapped` (and listed in the output) so the mapping can be completed.

Coverage/K2: same definitions as analysis/cov_k2.py (branch = arc from a line with >1 exits in
coverage.py's static parse). Each element is indexed by the first task id that covers it, so
curves are exact unions in task-id order without keeping per-program deltas in memory.

Usage: python -I code/analysis/main_table.py --root runs --out runs/main_table.json [--rc rc_map.json]
       [--points 1000,2000,...] [--at 61000]
"""
import argparse, bisect, json, re, statistics as stt, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'covdeps'))
sys.path.insert(0, str(HERE))
from cov_k2 import branch_lines  # noqa: E402

TR = '/data1/tzh/conda-envs/main_eval_cu132_1125/lib/python3.11/site-packages/torch'
INVALID = ('eager_invalid', 'unsupported', 'gen_failed')
LABEL = {'A': 'TorchFuzz', 'OAT': 'OATest', 'WF': 'WhiteFox', 'B': 'LLM+TorchFuzz', 'C': 'Ours', 'D': 'Ours+LLM'}
OURS, BASE = ('C', 'D'), ('A', 'OAT', 'WF', 'B')
NUM_COLS = ('generated', 'executed', 'valid_frac', 'lines', 'branches', 'k2', 'candidate_clusters',
            'root_causes', 'new_root_causes', 'wall_s', 'gen_wall_s', 'gpu_h', 'cost_usd', 'outage_s')
TEST_COLS = ('root_causes', 'new_root_causes', 'candidate_clusters', 'lines', 'branches', 'k2', 'valid_frac')
DEFAULT_POINTS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000, 60000, 61000,
                  70000, 80000, 90000, 100000]


def jl(path):
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def first_seen(run):
    """status per task id, and element -> min task id for lines, branches, K2."""
    status, fl, fb, fk = {}, {}, {}, {}
    for f in sorted((run / 'results').glob('*.jsonl')):
        for r in jl(f):
            tid = (r.get('task') or {}).get('id')
            if tid is None:
                continue
            status[tid] = r.get('status')
            for k in (r.get('observed') or {}).get('k2') or []:
                if tid < fk.get(k, 1 << 62):
                    fk[k] = tid
    for f in sorted((run / 'cov').glob('*.jsonl')) if (run / 'cov').exists() else []:
        for c in jl(f):
            tid = c.get('id')
            if tid not in status:   # same as cov_k2: only programs with a result record
                continue
            for fn, xs in c.get('l', {}).items():
                for x in xs:
                    e = (fn, x)
                    if tid < fl.get(e, 1 << 62):
                        fl[e] = tid
            for fn, flat in c.get('a', {}).items():
                bl = branch_lines(TR, fn)
                for i in range(0, len(flat), 2):
                    a, b = flat[i], flat[i + 1]
                    if a > 0 and a in bl:
                        e = (fn, a, b)
                        if tid < fb.get(e, 1 << 62):
                            fb[e] = tid
    return status, fl, fb, fk


def run_row(run, points, at):
    m = json.loads((run / 'manifest.json').read_text())
    arm, seed = run.name.rsplit('_s', 1)
    status, fl, fb, fk = first_seen(run)
    ids = sorted(status)
    executed = len(ids)
    exec_axis = {t: i for i, t in enumerate(ids, 1)}
    tf = m.get('tasks_file')
    gen_status = {}
    if tf:   # external arm: task id == rank in the generated list
        for r in jl(tf):
            gen_status[r['rank']] = r.get('status')
        generated = len(gen_status)
        gen_axis = {t: t + 1 for t in ids}
    else:
        generated = executed
        gen_axis = exec_axis
    not_exec = sum(1 for s in gen_status.values() if s != 'ok')
    st = {}
    for s in status.values():
        st[s] = st.get(s, 0) + 1
    for s in gen_status.values():
        if s != 'ok':
            st['not_executed:' + str(s)] = st.get('not_executed:' + str(s), 0) + 1
    inval = sum(v for k, v in st.items() if k in INVALID)
    row = dict(arm=arm, label=LABEL.get(arm, arm), seed=int(seed), generated=generated, executed=executed,
               not_executed=not_exec, status=st, valid_frac=(executed - inval) / max(1, generated),
               lines=len(fl), branches=len(fb), k2=len(fk))
    # curves
    pe = sorted(set(p for p in points if p <= executed) | {executed})
    pg = sorted(set(p for p in points if p <= generated) | {generated})
    def cv(axis, pts):
        out = []
        for name, first in (('lines', fl), ('branches', fb), ('k2', fk)):
            pos = sorted(axis[t] for t in first.values())
            out.append([bisect.bisect_right(pos, n) for n in pts])
        return [{'n': n, 'lines': a, 'branches': b, 'k2': c} for n, a, b, c in zip(pts, *out)]
    row['curve_executed'] = cv(exec_axis, pe)
    row['curve_generated'] = cv(gen_axis, pg)
    for n in at:   # equal-program-count columns (e.g. N = 61,000)
        for axname, axis, tot in (('executed', exec_axis, executed), ('generated', gen_axis, generated)):
            if n <= tot:
                c = cv(axis, [n])[0]
                row[f'at{n}_{axname}'] = {k: c[k] for k in ('lines', 'branches', 'k2')}
    # bugs
    tri = json.loads((run / 'triage.json').read_text()) if (run / 'triage.json').exists() else {}
    mins = {p.stem for p in (run / 'minimized').glob('*.json')} if (run / 'minimized').exists() else set()
    cl = [str(c.get('representative')) for c in tri.get('clusters', [])
          if int(c.get('reproduced') or 0) > 0 and not str(c.get('label', '')).startswith('benign')
          and str(c.get('representative')) in mins]
    row['candidate_clusters'] = len(cl)
    row['_clusters'] = cl
    row['postproc'] = {'triage': bool(tri), 'minimized': len(mins)}
    # time / cost
    fs = run / 'final_state.json'
    row['wall_s'] = json.loads(fs.read_text()).get('seconds') if fs.exists() else None
    gpus = m.get('argv', [])
    ng = 0
    if '--gpus' in gpus:
        ng = len(str(gpus[gpus.index('--gpus') + 1]).split(','))
    row['n_gpus'] = ng
    row['gen_wall_s'] = gen_wall(run, arm, tf, int(seed))
    gw = row['gen_wall_s'] or 0
    gen_g = {'OAT': ng, 'WF': 16 / 3}.get(arm, 0)   # WF: 3 chains share 16 GPUs -> 1/3 each (approx.)
    row['gpu_h'] = ((row['wall_s'] or 0) * ng + gw * gen_g) / 3600
    cf = run / 'controller_final.json'
    row['cost_usd'] = json.loads(cf.read_text()).get('cost') if cf.exists() else 0.0
    row['stop'] = json.loads(cf.read_text()).get('stop') if cf.exists() else None
    out = 0.0
    if (run / 'outages.jsonl').exists():
        out = sum(r.get('duration_s', 0) for r in jl(run / 'outages.jsonl') if r.get('event') == 'end')
    row['outage_s'] = out
    return row, (set(fl), set(fb), set(fk))


def gen_wall(run, arm, tf, seed):
    if arm == 'OAT':
        mf = run / 'prep' / 'tasks.jsonl.manifest.json'
        if mf.exists() and json.loads(mf.read_text()).get('wall_s') is not None:
            return json.loads(mf.read_text())['wall_s']
        g = run / 'prep' / 'gen.log'
        if g.exists():
            ts = re.findall(r'^\[(\d+)s\]', g.read_text(), re.M)
            return float(ts[-1]) if ts else None
    if arm == 'WF' and tf:
        st = Path(tf).parent.parent / 'gen' / f'seed{seed}' / 'steps.jsonl'
        if st.exists():
            return sum((r.get('t_gen') or 0) + (r.get('t_probe') or 0) for r in jl(st))
    return None


def load_rc(path):
    txt = Path(path).read_text().strip()
    ents = json.loads(txt) if txt.startswith('[') else [json.loads(l) for l in txt.splitlines() if l.strip()]
    return {(e['run'], str(e['rep'])): e for e in ents}


def a12(x, y):
    return sum((xi > yi) + 0.5 * (xi == yi) for xi in x for yi in y) / (len(x) * len(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rc', help='root-cause mapping file (see module doc); omit before dedup')
    ap.add_argument('--points', default=','.join(map(str, DEFAULT_POINTS)))
    ap.add_argument('--at', default='61000', help='comma list of equal-program-count points')
    a = ap.parse_args()
    points = [int(x) for x in a.points.split(',')]
    at = [int(x) for x in a.at.split(',') if x]
    root = Path(a.root)
    rcmap = load_rc(a.rc) if a.rc else None
    runs, sets = {}, {}
    for d in sorted(root.glob('*_s20*')):
        if not d.is_dir() or not (d / 'manifest.json').exists():
            continue
        row, s = run_row(d, points, at)
        cl = row.pop('_clusters')
        if rcmap is not None:
            ent = [rcmap.get((d.name, c)) for c in cl]
            row['rc_unmapped'] = [c for c, e in zip(cl, ent) if e is None]
            keep = [e for e in ent if e and e.get('status') in ('new', 'known')]
            rcs = {e['rc'] for e in keep}
            row['root_causes'] = len(rcs)
            row['new_root_causes'] = len({e['rc'] for e in keep if e['status'] == 'new'})
            row['rc_ids'] = sorted(rcs)
        else:
            row['root_causes'] = row['new_root_causes'] = None
            rcs = set()
        runs[d.name] = row
        sets[d.name] = s + (rcs,)
        print(f"{d.name:10s} gen={row['generated']} exec={row['executed']} valid={row['valid_frac']:.3f} "
              f"L={row['lines']} B={row['branches']} K2={row['k2']} cl={row['candidate_clusters']} "
              f"rc={row['root_causes']} wall={row['wall_s']} gen_wall={row['gen_wall_s']} cost={row['cost_usd']}",
              flush=True)
    order = [x for x in ('A', 'OAT', 'WF', 'B', 'C', 'D') if any(r['arm'] == x for r in runs.values())]
    order += sorted({r['arm'] for r in runs.values()} - set(order))
    pool = {x: [set().union(*[sets[k][i] for k, r in runs.items() if r['arm'] == x]) for i in range(4)] for x in order}
    table = {}
    for x in order:
        rr = [r for r in runs.values() if r['arm'] == x]
        row = {'label': LABEL.get(x, x), 'seeds': sorted(r['seed'] for r in rr)}
        for col in NUM_COLS:
            v = [r[col] for r in rr if r.get(col) is not None]
            row[col] = {'mean': stt.mean(v), 'min': min(v), 'max': max(v), 'n': len(v)} if v else None
        oth = [pool[y] for y in order if y != x]
        for i, nm in enumerate(('unique_lines', 'unique_branches', 'unique_k2', 'unique_root_causes')):
            if nm == 'unique_root_causes' and rcmap is None:
                row[nm] = None
                continue
            row[nm] = len(pool[x][i] - set().union(*[o[i] for o in oth]))
        row['union_lines'], row['union_branches'], row['union_k2'] = (len(pool[x][i]) for i in range(3))
        table[x] = row
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        mannwhitneyu = None
    stats = {}
    pairs = [(o, b) for o in OURS for b in BASE] + [('D', 'C')]
    for o, b in pairs:
        if o not in table or b not in table:
            continue
        for col in TEST_COLS:
            xs = [r[col] for r in runs.values() if r['arm'] == o and r.get(col) is not None]
            ys = [r[col] for r in runs.values() if r['arm'] == b and r.get(col) is not None]
            if not xs or not ys:
                continue
            p = U = None
            if mannwhitneyu and len(xs) > 1 and len(ys) > 1:
                res = mannwhitneyu(xs, ys, alternative='two-sided')
                p, U = float(res.pvalue), float(res.statistic)
            stats[f'{o}_vs_{b}|{col}'] = {'U': U, 'p': p, 'A12': a12(xs, ys), 'n': [len(xs), len(ys)]}
    meta = {'root': str(root.resolve()), 'rc_file': a.rc, 'points': points, 'at': at,
            'invalid_statuses': list(INVALID) + ['not_executed (synthesis/conversion failure)'],
            'scipy': (__import__('scipy').__version__ if mannwhitneyu else None),
            'note': 'n=3 seeds per arm: min two-sided MWU p is 0.1; report A12 as effect size.'}
    Path(a.out).write_text(json.dumps({'meta': meta, 'runs': runs, 'table': table, 'stats': stats}, indent=1,
                                      default=str))
    print('\narm      ' + ' '.join(f'{c:>12s}' for c in ('valid', 'lines', 'branches', 'k2', 'clusters', 'rc',
                                                         'uniqB', 'uniqK2', 'wall_h', 'cost')))
    for x, row in table.items():
        f = lambda c: (row[c]['mean'] if row.get(c) else float('nan'))
        print(f'{x:8s} ' + ' '.join(f'{v:12.3f}' for v in (f('valid_frac'), f('lines'), f('branches'), f('k2'),
              f('candidate_clusters'), f('root_causes'), row['unique_branches'], row['unique_k2'],
              f('wall_s') / 3600, f('cost_usd'))))
    print('stats', len(stats), 'pairs; scipy', meta['scipy'])


if __name__ == '__main__':
    main()
