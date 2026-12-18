"""Validate the seed-2026-consistent rule cascade against seed-2026's own decisions (B, D).

Ablation-confirmed roots (M28/M27/M36/M07) are taken from the gold notes (oracle); everything
else goes through classify.numeric_rules + rules.crash_decision (same code as the repeat redo).
"""
import json, sys, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules
import classify as C

ARM_DIR = rules.AN_MAIN
W = rules.WORK_MAIN
ABL_ROOTS = ('M28', 'M27', 'M36', 'M07')


def cascade(t, v, R, src, ub):
    body = rules.btxt_of(src)
    if v.startswith('reject:precision(1ulp-sens)'):
        return 'rej:prec_sens'
    if v.startswith('reject:not-reproduced') or v.startswith('reject:not-2/2'):
        return 'rej:not22'
    rec = C.ind_record(R, int(t))
    if 'crash' in v:
        return rules.crash_decision((rec or {}).get('error') or '', body)
    d, _ = C.numeric_rules(body, v, C.det_of(rec), ub.get(t), rules.op_of(src))
    return d


def main():
    for arm in ('B', 'D'):
        V = json.load(open(W / f'{arm}_verdict.json'))
        D = json.load(open(W / f'{arm}_decisions.json'))
        R = rules.load_ablation(W, arm)
        ubp = HERE / f'main_ubcheck_{arm}.json'
        ub = json.load(open(ubp)) if ubp.exists() else {}
        ub = {k: v for k, v in ub.items() if v and not any(str(x).startswith('ERR') for x in v)}
        ct = collections.Counter(); un = collections.Counter()
        for t, (d, note) in D.items():
            v = V[t]
            if v.startswith('reject:'):
                continue
            if d in ABL_ROOTS:
                continue
            src = (ARM_DIR / arm / 'minimized' / f'{t}.py').read_text()
            r = cascade(t, v, R, src, ub)
            if r is None:
                un[d] += 1
            else:
                ct[(d if not d.startswith('M') else 'M', r if not r.startswith('M') else 'M',
                    d if d.startswith('M') else '', r if r.startswith('M') else '')] += 1
        agree = sum(n for k, n in ct.items() if k[0] == k[1] and (not k[2] or k[2] == k[3]))
        tot = sum(ct.values()) + sum(un.values())
        print('=====', arm, 'agree', agree, '/', tot, 'unmatched', sum(un.values()))
        mism = [(k, n) for k, n in ct.items() if not (k[0] == k[1] and (not k[2] or k[2] == k[3]))]
        print(' mismatch', sorted(mism, key=lambda x: -x[1])[:12])
        print(' unmatched gold', un.most_common(15))


if __name__ == '__main__':
    main()
