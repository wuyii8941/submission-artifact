"""PyTorch seed-repeat counts in the main-evaluation units.

crash  : catalogue M roots + study-local crash clusters (tiny, all listed)
numeric: catalogue M roots + op-level mechanisms (N ids collapsed over dtype),
         with the main evaluation's rejection filters applied to the local
         clusters (tie-sensitive ops, low precision, nonfinite-dominated).
"""
import collections
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

TIE_OPS = re.compile(r'(^|\b)(sort|argsort|topk|kthvalue|median|mode|msort)(\b|$)')
LOWP_OK = re.compile(r'(amax|amin|aminmax|ceil_mode|hardswish|remainder|avg_pool)')
DT = re.compile(r'(float16|float32|float64|bfloat16|complex64|complex128|unknown)')
NID = re.compile(r'^N\d+_(backward\+forward|forward\+backward|backward|forward)_'
                 r'(?:float16|float32|float64|bfloat16|complex64|complex128|unknown)_(.+)$')


def op_mech(rid):
    m = NID.match(rid)
    return (m.group(1), m.group(2)) if m else None


def main():
    out = []
    for f in sorted(glob.glob(str(HERE / 'pt_*' / 'case_adjudication.json'))):
        g = Path(f).parent.name
        d = json.loads(Path(f).read_text())
        crash_m, crash_l = collections.Counter(), collections.Counter()
        num_m, num_l = collections.Counter(), collections.Counter()
        for x in d['groups']:
            n = x['verdicts'].get('confirmed', 0)
            if not n:
                continue
            rid = x['root_id']
            cat = crash_m if x.get('family') == 'crash' else num_m
            loc = crash_l if x.get('family') == 'crash' else num_l
            (cat if (rid.startswith('M') or rid.startswith('OA')) else loc)[rid] += n
        merged = collections.defaultdict(lambda: {'cases': 0, 'dtype': set()})
        rej = collections.Counter()
        for x in d['groups']:
            n = x['verdicts'].get('confirmed', 0)
            if not n or x.get('family') != 'numeric':
                continue
            rid = x['root_id']
            if rid.startswith('M') or rid.startswith('OA'):
                continue
            if 'nonfinite' in (x.get('why') or ''):
                rej['nan'] += n
                continue
            mo = op_mech(rid)
            key = mo if mo else rid
            m = merged[key]
            m['cases'] += n
            m['dtype'].add(DT.search(rid).group(1) if DT.search(rid) else '?')
        # filters on the local numeric clusters
        kept = {}
        for key, m in merged.items():
            op = key[1] if isinstance(key, tuple) else key
            dt = next(iter(m['dtype']))
            if TIE_OPS.search(op):
                rej['tie'] += m['cases']
            elif dt in ('float16', 'bfloat16') and not LOWP_OK.search(op):
                rej['lowp'] += m['cases']
            else:
                kept[key] = m['cases']
        out.append(dict(group=g, crash_m=len(crash_m), crash_l=len(crash_l),
                        num_m=len(num_m), num_l_raw=len(num_l),
                        num_op=len(merged), num_kept=len(kept),
                        rej=dict(rej),
                        cases=sum(crash_m.values()) + sum(crash_l.values())
                              + sum(num_m.values()) + sum(num_l.values())))
    print('| group | crash M | crash local | numeric M | numeric clusters | op-mechs | after filters | rejected |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for r in out:
        print(f"| {r['group']} | {r['crash_m']} | {r['crash_l']} | {r['num_m']} | {r['num_l_raw']} "
              f"| {r['num_op']} | {r['num_kept']} | {r['rej']} |")
    tot = dict(
        groups=len(out),
        crash_known=sum(r['crash_m'] for r in out),
        crash_local=sum(r['crash_l'] for r in out),
        num_known=sum(r['num_m'] for r in out),
        num_kept=sum(r['num_kept'] for r in out))
    print('\nsummed over groups (over-counts shared mechanisms):', tot)


if __name__ == '__main__':
    main()
