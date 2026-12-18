"""Split the `S335` bucket by its real error text.

S335 groups every TVM case whose *recorded* message is "nvcc compilation log tail
(no diagnostic line survived truncation)".  The truncation happened when the crash
signature was extracted; the raw `results/hour*.jsonl` records still carry the full
`error`, so the bucket can be re-split without re-running anything.

For each S335 case this pulls the raw error, reduces it to a stable mechanism key
(the first diagnostic line, with digits and paths masked) and counts.
"""
import json
import glob
import re
import collections
from pathlib import Path

ROOT = Path('/data1/tzh/new_experiments/seed_repeat_20261206')
HERE = ROOT / 'analysis'

MASK = re.compile(r'\b\d+\b')


def key_of(err):
    e = err or ''
    # A TVM check failure names its condition; an nvcc/NVRTC failure names the
    # offending construct.  Both are more specific than the truncated tail.
    for pat in (r'(Check failed:[^\n]{0,80})', r'(error:[^\n]{0,80})',
                r'(InternalError:[^\n]{0,80})', r'(TVMError:[^\n]{0,80})',
                r'([A-Za-z]+Error:[^\n]{0,80})'):
        m = re.search(pat, e)
        if m:
            return MASK.sub('<n>', m.group(1).strip())[:90]
    if 'errors detected' in e or 'error detected' in e:
        return 'nvcc/NVRTC failed, diagnostic truncated out of the saved tail'
    head = e.strip().splitlines()[0] if e.strip() else 'empty'
    return MASK.sub('<n>', head)[:90]


def main():
    raw = collections.defaultdict(dict)
    for g in sorted(p.name for p in (ROOT / 'runs').glob('tvm_*') if p.is_dir()):
        for f in sorted(glob.glob(str(ROOT / 'runs' / g / 'results' / 'hour*.jsonl'))):
            for line in open(f):
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                raw[g][str(d.get('id'))] = ((d.get('error') or '') + '\n'
                                            + (d.get('traceback') or ''))

    conf = collections.Counter()
    rows = []
    for f in sorted(glob.glob(str(HERE / 'tvm_*' / 'case_decisions.json'))):
        g = Path(f).parent.name
        for k, v in json.loads(Path(f).read_text())['cases'].items():
            if v.get('verdict') != 'confirmed':
                continue
            if not (v.get('root_id') or '').startswith('S335'):
                continue
            err = raw.get(g, {}).get(k, '')
            kk = key_of(err)
            conf[kk] += 1
            rows.append({'group': g, 'case': k, 'key': kk, 'error': err[:300]})

    (HERE / 's335_split.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    L = ['# S335 按原始错误重新切分', '',
         f'共 {len(rows)} 例，{len(conf)} 个机制键。', '',
         '| 机制键 | 案例 |', '|---|---:|']
    for k, n in conf.most_common(25):
        L.append(f'| `{k}` | {n} |')
    (HERE / 'S335_SPLIT.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
