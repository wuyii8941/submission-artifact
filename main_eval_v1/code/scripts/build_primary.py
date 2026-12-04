"""Build run24h_20261123/primary20k/{A,B,C,D}: first 20,000 programs per arm (deviation R-2).
A,C: first 20,000 records by t_rel. B,D: non-fill records of turns 1-127 from the original run
+ all records of the resumed run (turns >=128). Originals are only read."""
import json, shutil, sys
from pathlib import Path
R = Path(sys.argv[1]); O = R / 'primary20k'; N = 20000
def recs(d):
    out = []
    for f in sorted((d / 'results').glob('*.jsonl')):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out
summary = {}
for arm in 'ABCD':
    o = O / arm; (o / 'results').mkdir(parents=True, exist_ok=True)
    src = R / arm
    for f in ('manifest.json',):
        shutil.copy(src / f, o / f)
    if arm in 'AC':
        rs = sorted(recs(src), key=lambda r: r.get('t_rel') or 0)[:N]
        t_end = rs[-1].get('t_rel')
    else:
        old = [r for r in recs(src) if (r.get('task') or {}).get('via') != 'fill' and (r['task'].get('turn') or 0) < 128]
        new = recs(R / f'{arm}_resume')
        rs = old + new
        t_end = None
        for name in ('model_calls.jsonl', 'turns.jsonl'):
            a = [l for l in open(src / name) if l.strip() and json.loads(l).get('turn', 0) < 128]
            b = [l for l in open(R / f'{arm}_resume' / name) if l.strip()]
            (o / name).write_text(''.join(a + b))
        shutil.copy(R / f'{arm}_resume' / 'controller_final.json', o / 'controller_final.json')
    with open(o / 'results' / 'all.jsonl', 'w') as f:
        for r in rs:
            f.write(json.dumps(r) + '\n')
    summary[arm] = {'programs': len(rs), 't_rel_end': t_end}
(O / 'BUILD.json').write_text(json.dumps(summary, indent=1))
print(summary)
