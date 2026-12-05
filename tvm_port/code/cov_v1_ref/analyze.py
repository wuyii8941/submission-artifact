"""Cumulative line/branch coverage per arm, components, overlaps, plots."""
import csv, gzip, json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, '/data1/tzh/new_experiments/tfk_v1/cov_v1/pydeps')
from coverage.parser import PythonParser
BASE = Path('/data1/tzh/new_experiments/tfk_v1/cov_v1')
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / 'full'
OUTD = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE
TP = '/data1/tzh/conda-envs/forkcert/lib/python3.11/site-packages/torch'
ARMS = 'ABCD'
NAMES = {'A': 'A: TorchFuzz', 'B': 'B: LLM+TorchFuzz', 'C': 'C: TFK', 'D': 'D: LLM+TFK'}
COMP = [('inductor', ('_inductor/',)), ('dynamo', ('_dynamo/',)), ('functorch_aot', ('_functorch/',)),
        ('decomp_refs_prims', ('_decomp/', '_refs/', '_prims/')), ('fx', ('fx/',))]

def comp_of(f):
    for n, ps in COMP:
        if f.startswith(ps): return n
    return 'other'

recs = {}
for arm in ARMS:
    d = {}
    with gzip.open(RUN / 'raw' / f'{arm}.jsonl.gz', 'rt') as fh:
        for l in fh:
            try: r = json.loads(l)
            except Exception: continue
            d[r['rank']] = r
    recs[arm] = d
N = min(len(v) for v in recs.values())
# equal-N: use ranks 0..N-1 only if all present; else common prefix of complete ranks
common = sorted(set.intersection(*[set(v) for v in recs.values()]))
ranks = [r for r in common if r < max(common) + 1]
N = len(ranks)
print('N per arm', N)

_br = {}
def branch_lines(f):
    if f not in _br:
        try:
            p = PythonParser(filename=os.path.join(TP, f)); p.parse_source()
            _br[f] = {l for l, c in p.exit_counts().items() if c > 1}
            _br[f + '#n'] = sum(c for c in p.exit_counts().values() if c > 1)
            _br[f + '#s'] = len(p.statements)
        except Exception:
            _br[f] = set(); _br[f + '#n'] = 0; _br[f + '#s'] = 0
    return _br[f]

lid, aid = {}, {}
lcomp, acomp = [], []
def L(f, x):
    k = (f, x)
    if k not in lid: lid[k] = len(lid); lcomp.append(comp_of(f))
    return lid[k]
def A(f, a, b):
    k = (f, a, b)
    if k not in aid: aid[k] = len(aid); acomp.append(comp_of(f))
    return aid[k]

per = {arm: [] for arm in ARMS}
status = {arm: defaultdict(int) for arm in ARMS}
for arm in ARMS:
    for rk in ranks:
        r = recs[arm][rk]; status[arm][r['status']] += 1
        ls = {L(f, x) for f, xs in r['lines'].items() for x in xs}
        bs = set()
        for f, arcs in r['arcs'].items():
            bl = branch_lines(f)
            for a, b in arcs:
                if a > 0 and a in bl: bs.add(A(f, a, b))
        per[arm].append((ls, bs))
sample = {arm: {json.loads(l)['rank']: json.loads(l) for l in open(BASE / 'sample' / f'{arm}.jsonl')} for arm in ARMS}

comps = [c for c, _ in COMP]
curves = {}; final = {}
for arm in ARMS:
    U, B = set(), set()
    cl, cb = [], []
    for ls, bs in per[arm]:
        U |= ls; B |= bs; cl.append(len(U)); cb.append(len(B))
    curves[arm] = {'lines': cl, 'branches': cb}
    final[arm] = {'U': U, 'B': B}
OUTD.mkdir(exist_ok=True, parents=True)
with open(OUTD / 'curves.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['n'] + [f'{a}_{k}' for a in ARMS for k in ('lines', 'branches')])
    for i in range(N): w.writerow([i + 1] + [curves[a][k][i] for a in ARMS for k in ('lines', 'branches')])

def bycomp(ids, cm):
    d = {c: 0 for c in comps}
    for i in ids:
        if cm[i] in d: d[cm[i]] += 1
    return d

# totals (static) per component over files touched by anyone
files = {f for (f, _) in lid}
tot = {c: {'statements_in_touched_files': 0, 'branches_in_touched_files': 0, 'files_touched': 0} for c in comps}
for f in files:
    branch_lines(f); c = comp_of(f)
    if c in tot:
        tot[c]['statements_in_touched_files'] += _br[f + '#s']; tot[c]['branches_in_touched_files'] += _br[f + '#n']; tot[c]['files_touched'] += 1

summ = {'N_per_arm': N, 'run_dir': str(RUN), 'status_counts': {a: dict(status[a]) for a in ARMS},
        'final': {}, 'unique_to_arm': {}, 'pairwise': {}, 'static_totals_touched_files': tot}
for a in ARMS:
    summ['final'][a] = {'lines': len(final[a]['U']), 'branches': len(final[a]['B']),
                        'lines_by_comp': bycomp(final[a]['U'], lcomp), 'branches_by_comp': bycomp(final[a]['B'], acomp),
                        'at_n': {str(n): {'lines': curves[a]['lines'][n - 1], 'branches': curves[a]['branches'][n - 1]}
                                 for n in (100, 250, 500, 1000, 1500, 2000) if n <= N}}
    oU = set().union(*[final[b]['U'] for b in ARMS if b != a]); oB = set().union(*[final[b]['B'] for b in ARMS if b != a])
    uu, ub = final[a]['U'] - oU, final[a]['B'] - oB
    summ['unique_to_arm'][a] = {'lines': len(uu), 'branches': len(ub), 'branches_by_comp': bycomp(ub, acomp)}
for a, b in [('C', 'D'), ('B', 'D'), ('A', 'C'), ('A', 'B'), ('A', 'D'), ('B', 'C')]:
    d = {}
    for k, key in (('lines', 'U'), ('branches', 'B')):
        X, Y = final[a][key], final[b][key]
        d[k] = {'both': len(X & Y), f'only_{a}': len(X - Y), f'only_{b}': len(Y - X), 'jaccard': round(len(X & Y) / max(1, len(X | Y)), 4)}
    d['inductor_branches'] = {f'only_{a}': bycomp(final[a]['B'] - final[b]['B'], acomp)['inductor'],
                              f'only_{b}': bycomp(final[b]['B'] - final[a]['B'], acomp)['inductor']}
    summ['pairwise'][f'{a}_vs_{b}'] = d
summ['union_all'] = {'lines': len(set().union(*[final[a]['U'] for a in ARMS])), 'branches': len(set().union(*[final[a]['B'] for a in ARMS]))}
# per-origin split for B, D
summ['origin_split'] = {}
for arm in 'BD':
    g = defaultdict(lambda: [set(), set(), 0])
    for rk, (ls, bs) in zip(ranks, per[arm]):
        o = 'model' if sample[arm][rk]['via'] == 'model' else 'tool'
        g[o][0] |= ls; g[o][1] |= bs; g[o][2] += 1
    tool_b, model_b = g['tool'][1], g['model'][1]
    summ['origin_split'][arm] = {o: {'programs': v[2], 'lines': len(v[0]), 'branches': len(v[1])} for o, v in g.items()}
    summ['origin_split'][arm]['model_only_branches'] = len(model_b - tool_b)
    summ['origin_split'][arm]['model_only_branches_not_in_any_other_arm'] = len(model_b - tool_b - set().union(*[final[x]['B'] for x in ARMS if x != arm]))
json.dump(summ, open(OUTD / 'summary.json', 'w'), indent=1)

sys.path.insert(0, '/data1/tzh/new_experiments/tfk_v1/cov_v1/pydeps_plot'); os.environ['MPLCONFIGDIR'] = str(BASE / 'cache' / 'mpl')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL = {'A': '#4C72B0', 'B': '#8FB3E0', 'C': '#C44E52', 'D': '#E8A0A2'}
LS = {'A': '-', 'B': '--', 'C': '-', 'D': '--'}
for k, lab in (('branches', 'branch arcs'), ('lines', 'lines')):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = list(range(1, N + 1))
    for a in ARMS:
        ax.plot(x, curves[a][k], color=COL[a], ls=LS[a], lw=2, label=f'{NAMES[a]} ({curves[a][k][-1]:,})')
    ax.set_xlabel('programs executed (sampled, every 10th of 20k)'); ax.set_ylabel(f'cumulative covered {lab}')
    ax.set_title(f'{lab.capitalize()} coverage of torch compiler stack (N={N}/arm)', fontsize=10)
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower right'); fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(OUTD / f'curves_{"branch" if k=="branches" else "line"}.{ext}', dpi=160)
    plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
import numpy as np
xi = np.arange(len(comps)); w = 0.2
for j, (k, lab) in enumerate((('branches_by_comp', 'branch arcs'), ('lines_by_comp', 'lines'))):
    ax = axs[j]
    for i, a in enumerate(ARMS):
        ax.bar(xi + (i - 1.5) * w, [summ['final'][a][k][c] for c in comps], w, color=COL[a], label=NAMES[a],
               hatch='//' if a in 'BD' else None, edgecolor='white')
    ax.set_xticks(xi); ax.set_xticklabels(['inductor', 'dynamo', 'functorch/aot', 'decomp/refs/prims', 'fx'], fontsize=8)
    ax.set_title(f'covered {lab} by component (N={N}/arm)', fontsize=10); ax.grid(axis='y', alpha=.3)
axs[0].legend(fontsize=7); fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(OUTD / f'components.{ext}', dpi=160)
print(json.dumps({a: summ['final'][a]['branches'] for a in ARMS}), json.dumps(summ['unique_to_arm']))
