"""Pick every 10th record (t_rel order) per arm; write tasks with the executed source."""
import ast, json, sys
from pathlib import Path
R = Path('/data1/tzh/new_experiments/tfk_v1/run24h_20261123/primary20k')
OUT = Path('/data1/tzh/new_experiments/tfk_v1/cov_v1/sample'); OUT.mkdir(parents=True, exist_ok=True)
for arm in 'ABCD':
    man = json.load(open(R / arm / 'manifest.json'))
    pool = man['arm'].get('op_pool', 'full')
    recs = [json.loads(l) for l in open(R / arm / 'results' / 'all.jsonl')]
    recs.sort(key=lambda r: r['t_rel'])
    rows, nosrc = [], 0
    for rank, r in enumerate(recs[::10]):
        t = r['task'] if isinstance(r['task'], dict) else ast.literal_eval(r['task'])
        src = r.get('source')
        vk = (t.get('params') or {}).get('value_kind', 'native')
        if src is not None and vk != 'native':
            suf = (f"\nfrom tfk.values import apply as _tfk_values\n"
                   f"args = _tfk_values(args, {vk!r}, {t['seed']})\n")
            assert src.endswith(suf), (arm, r['id'])
            src = src[:-len(suf)]
        if src is None: nosrc += 1
        rows.append({'arm': arm, 'rank': rank, 'id': t['id'], 'seed': t['seed'], 'mode': t['mode'],
                     'params': t.get('params', {}), 'origin': t.get('origin'), 'via': t.get('via'),
                     'orig_status': r['status'], 't_rel': r['t_rel'], 'op_pool': pool, 'source': src})
    with open(OUT / f'{arm}.jsonl', 'w') as f:
        for x in rows: f.write(json.dumps(x) + '\n')
    json.dump([x['id'] for x in rows], open(OUT / f'{arm}_ids.json', 'w'))
    import collections
    print(arm, len(rows), 'no_source', nosrc, collections.Counter(x['orig_status'] for x in rows).most_common(), collections.Counter((x['origin'],x['via']) for x in rows))
