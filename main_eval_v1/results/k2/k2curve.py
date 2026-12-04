"""Per-program K2 analysis: curves under normalizations, singleton share, per-program yield. Same run/filter spec as rootcause/work/cov_all.py."""
import json, glob, collections, itertools, sys
from pathlib import Path
src = open('k2norm.py').read()
exec(src.split('out = {}')[0].replace("K = {a: pickle.load(open(f'../cov/merged/{a}.pkl', 'rb'))[2] for a in ARMS}", ''))
R = Path('/data1/tzh/new_experiments/main_eval_v1/runs')
def turn(r): return ((r.get('task') or {}).get('turn'))
def spec(arm):
    if arm == 'B': return [(R / 'B_s2026', lambda r: (turn(r) is None) or turn(r) < 758), (R / 'B_s2026_r2', None)]
    if arm == 'D': return [(R / 'D_s2026', lambda r: (turn(r) is None) or turn(r) < 27), (R / 'D_s2026_r2', None)]
    if arm == 'OAT': return [(R / 'OAT_s2026', None)] + [(Path(p), None) for p in sorted(glob.glob(str(R / 'OAT_s2026_x*_g*'))) if Path(p).is_dir()]
    return [(R / f'{arm}_s2026', None)]
def load(run):
    recs = {}
    for f in sorted((run / 'results').glob('*.jsonl')):
        for line in open(f):
            try: r = json.loads(line)
            except ValueError: continue
            tid = (r.get('task') or {}).get('id')
            if tid is not None: recs[tid] = r
    return recs
def norm(n):
    kind, o = parse(n)
    if o is None: return n, n, ()
    kk = KIND.get(kind, kind)
    o3 = tuple(x for x in o if x not in VIEW and x not in CONST)
    return (kk, o), (kk, o3), o3
PTS = {1000, 10000, 25000, 50000, 75000, 90000, 100000}
res = {}
for arm in (sys.argv[1:] or ['A', 'B', 'C', 'D', 'OAT', 'WF']):
    recs, order = {}, []
    for d, flt in spec(arm):
        rr = load(d)
        for tid in sorted(rr):
            r = rr[tid]
            if flt is not None and not flt(r): continue
            if tid in recs: continue
            recs[tid] = r; order.append(tid)
    S0, S3, P, O = set(), set(), set(), set(); freq = collections.Counter(); curve = []; withk = 0; per_prog = []
    for n, tid in enumerate(order, 1):
        ks = set((recs[tid].get('observed') or {}).get('k2') or [])
        if ks: withk += 1
        per_prog.append(len(ks))
        freq.update(ks)
        for k in ks:
            if k in S0: continue
            S0.add(k); _, n3, o3 = norm(k); S3.add(n3); O.update(o3); P.update(itertools.combinations(sorted(set(o3)), 2))
        if n in PTS or n == len(order):
            curve.append((n, len(S0), len(S3), len(P), len(O)))
    single = sum(1 for k, c in freq.items() if c == 1)
    tail = curve[-1][1] - next((c[1] for c in curve if c[0] == 50000), curve[-1][1])
    res[arm] = dict(programs=len(order), with_kernels=withk, K2=len(S0), singleton_share=round(single / max(1, len(S0)), 3),
                    mean_k2_per_prog=round(sum(per_prog) / max(1, withk), 2), curve=curve)
    print(arm, json.dumps(res[arm]), flush=True)
json.dump(res, open('k2curve_%s.json' % '_'.join(sys.argv[1:] or ['all']), 'w'), indent=1)
