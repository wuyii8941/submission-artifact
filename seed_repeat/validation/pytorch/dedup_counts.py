"""Deduplicated root-cause counts in the seed-2026 paper's units.

TVM: collapse crash records to mechanisms with tvm_port/rootcause/mechanisms.py
     (the exact rules used for the 2026 table), then split known/related/new by
     mech_classes.json.
PyTorch: catalogue M roots (rootcatalog.py attributions in case_decisions.json)
     vs study-local signature clusters, which are candidate new mechanisms and
     are NOT counted as roots until triaged.
"""
import json, glob, sys, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = '/data1/tzh/new_experiments'
sys.path.insert(0, REPO + '/tvm_port/rootcause')
from mechanisms import mech  # noqa: E402

CLS = json.load(open(REPO + '/tvm_port/rootcause/mech_classes.json'))


def confirmed(group):
    p = HERE / group / 'case_decisions.json'
    if not p.exists():
        return None
    return {int(k) for k, v in json.loads(p.read_text())['cases'].items()
            if v.get('verdict') == 'confirmed'}


def tvm(group):
    conf = confirmed(group)
    if conf is None:
        return None
    rows = []
    for f in sorted(glob.glob(str(ROOT / 'runs' / group / 'results' / '*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            if r.get('status') == 'candidate_crash':
                rows.append(r)
    m = collections.Counter()
    for r in rows:
        if r['id'] in conf:
            m[mech(r)] += 1
    cc = collections.Counter(CLS.get(k, {}).get('class', 'local') for k in m)
    return dict(crashes=sum(m.values()), mechs=len(m), known=cc['known'],
                related=cc['related'], new=cc['new'], local=cc['local'],
                design=cc['design'], drop=cc['drop'])


def pt(group):
    conf = confirmed(group)
    p = HERE / group / 'case_adjudication.json'
    if conf is None or not p.exists():
        return None
    d = json.loads(p.read_text())
    fam = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
    for x in d['groups']:
        n = x['verdicts'].get('confirmed', 0)
        if not n:
            continue
        cat, loc = fam[x.get('family')]
        rid = x['root_id']
        (cat if (rid.startswith('M') or rid.startswith('OA')) else loc)[rid] += n
    out = {}
    for f in ('crash', 'numeric'):
        cat, loc = fam[f]
        out[f] = dict(cases=sum(cat.values()) + sum(loc.values()), roots=len(cat),
                      local=len(loc), local_cases=sum(loc.values()))
    return out


def main():
    out = ['### TVM (mechanism rules of the 2026 table)', '',
           '| group | confirmed crash cases | mechanisms | known | related | new | local | design | countable |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in sorted(x.split('/')[-2] for x in glob.glob(str(HERE / 'tvm_*/case_decisions.json'))):
        r = tvm(g)
        if not r:
            continue
        cnt = r['known'] + r['related'] + r['new'] + r['local']
        out.append(f"| {g} | {r['crashes']} | {r['mechs']} | {r['known']} | {r['related']} "
                   f"| {r['new']} | {r['local']} | {r['design']} | {cnt} |")
    out += ['', '### PyTorch (catalogue M roots vs local clusters)', '',
            '| group | crash: cases | crash: M roots | crash: local | crash: local cases '
            '| numeric: cases | numeric: M roots | numeric: local |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in sorted(x.split('/')[-2] for x in glob.glob(str(HERE / 'pt_*/case_adjudication.json'))):
        r = pt(g)
        if not r:
            continue
        c, n = r['crash'], r['numeric']
        out.append(f"| {g} | {c['cases']} | {c['roots']} | {c['local']} | {c['local_cases']} "
                   f"| {n['cases']} | {n['roots']} | {n['local']} |")
    txt = '\n'.join(out) + '\n'
    (HERE / 'DEDUP_COUNTS.md').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
