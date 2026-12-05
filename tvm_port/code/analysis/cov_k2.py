"""Per-run line/branch coverage and K2 curves by program count (main_eval_v1).

Inputs: a campaign dir with results/*.jsonl (records incl. observed.k2) and
cov/*.jsonl (per-record coverage deltas from tfk.livecov). Programs are ordered
by task id; the curve point at N is the union over records with id-rank <= N.
Branch = arc (a, b) whose source line a > 0 has more than one exit in the
static coverage.py parse of the installed file (same definition as cov_v1).
Branch denominators are computed from the torch actually installed (--torch-root).

Usage: python -I cov_k2.py --run DIR [--run DIR2 ...] --torch-root SITE/torch --out OUT.json
"""
import argparse
import json
import os
from pathlib import Path

from coverage.parser import PythonParser

_br = {}


def branch_lines(root, f):
    if f not in _br:
        try:
            p = PythonParser(filename=os.path.join(root, f))
            p.parse_source()
            ec = p.exit_counts()
            _br[f] = ({l for l, c in ec.items() if c > 1}, sum(c for c in ec.values() if c > 1), len(p.statements))
        except Exception:
            _br[f] = (set(), 0, 0)
    return _br[f][0]


def load(run):
    run = Path(run)
    recs = {}
    for f in sorted((run / 'results').glob('*.jsonl')):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            tid = (r.get('task') or {}).get('id')
            if tid is not None:
                recs[tid] = r
    cov = {}
    for f in sorted((run / 'cov').glob('*.jsonl')) if (run / 'cov').exists() else []:
        for line in open(f):
            try:
                c = json.loads(line)
            except ValueError:
                continue
            cov.setdefault(c['id'], []).append(c)
    return recs, cov


def analyze(run, root, points):
    recs, cov = load(run)
    ids = sorted(recs)
    L, B, K2 = set(), set(), set()
    curve, status = [], {}
    pts = set(points)
    for n, tid in enumerate(ids, 1):
        r = recs[tid]
        status[r.get('status')] = status.get(r.get('status'), 0) + 1
        K2.update((r.get('observed') or {}).get('k2') or [])
        for c in cov.get(tid, []):
            for f, xs in c['l'].items():
                L.update((f, x) for x in xs)
            for f, flat in c['a'].items():
                bl = branch_lines(root, f)
                for i in range(0, len(flat), 2):
                    a, b = flat[i], flat[i + 1]
                    if a > 0 and a in bl:
                        B.add((f, a, b))
        if n in pts or n == len(ids):
            curve.append({'n': n, 'lines': len(L), 'branches': len(B), 'k2': len(K2)})
    files = {f for f, _ in L}
    den = {'files_touched': len(files),
           'statements_in_touched_files': sum(_br.get(f, (0, 0, 0))[2] for f in files if branch_lines(root, f) is not None),
           'branches_in_touched_files': sum(_br[f][1] for f in files)}
    return {'run': str(run), 'programs': len(ids), 'with_cov': sum(1 for t in ids if t in cov),
            'status': status, 'curve': curve, 'final': curve[-1] if curve else None, 'denominators': den,
            'k2_names': sorted(K2)}, L, B, K2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--torch-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--points', default='100,250,500,1000,2000,5000,10000,20000,50000,100000')
    a = ap.parse_args()
    pts = [int(x) for x in a.points.split(',')]
    res, sets = {}, {}
    for r in a.run:
        s, L, B, K = analyze(r, a.torch_root, pts)
        res[r] = s
        sets[r] = (L, B, K)
    if len(sets) > 1:
        for r, (L, B, K) in sets.items():
            oL = set().union(*[v[0] for k, v in sets.items() if k != r])
            oB = set().union(*[v[1] for k, v in sets.items() if k != r])
            oK = set().union(*[v[2] for k, v in sets.items() if k != r])
            res[r]['unique'] = {'lines': len(L - oL), 'branches': len(B - oB), 'k2': len(K - oK)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r, s in res.items():
        print(r, s['programs'], s['with_cov'], s['final'], s.get('unique'))


if __name__ == '__main__':
    main()
