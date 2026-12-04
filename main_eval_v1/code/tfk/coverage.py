"""Offline coverage over campaign logs (identical for every arm, incl. model arms).

Measured from the kernels Inductor itself emitted for each executed program:
  K1  kernel decision          (heuristic kind, reduction hint)
  K2  fused kernel             K1 + fused-op token string
  K3  kernel x condition       K2 + Inductor's power-of-2 size_hints
  EXT extern kernels / ATen fallbacks called from the wrapper
  SW  switch-point two-sidedness: for a frozen catalog of (axis, lo, hi) kernel-kind
      switch points (built from a separate calibration run, never from the runs
      being evaluated), the number whose BOTH sides were executed (some kernel on
      that axis with numel == lo and some with numel == hi)
Curves are reported per --bin seconds. Coverage is diagnostic; bugs are primary.
"""
import argparse
import json
from pathlib import Path


def kernel_keys(k):
    k1 = f"{k['kind']}|{k['rhint']}"
    k2 = k1 + '|' + k['ops']
    k3 = k2 + '|' + str(k['size_hints'])
    return k1, k2, k3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--bin', type=float, default=900)
    ap.add_argument('--switch-catalog', default=None, help='JSON list of [axis, lo, hi]')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    camp = Path(a.campaign)
    recs = []
    for f in sorted((camp / 'results').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            recs.append((r.get('t_rel', 0), r))
    recs.sort(key=lambda x: x[0])
    cat = [tuple(x) for x in json.load(open(a.switch_catalog))] if a.switch_catalog else []
    seen = {'K1': set(), 'K2': set(), 'K3': set(), 'EXT': set()}
    axis_vals = set()
    curve, nxt = [], a.bin
    executed = 0

    def point(t):
        sw = sum(1 for ax, lo, hi in cat if (ax, lo) in axis_vals and (ax, hi) in axis_vals)
        return {'t': t, 'executed': executed, **{k: len(v) for k, v in seen.items()},
                'SW': sw, 'SW_total': len(cat)}

    for t, r in recs:
        while t > nxt:
            curve.append(point(nxt))
            nxt += a.bin
        obs = r.get('observed')
        if not obs:
            continue
        executed += 1
        for k in obs.get('kernels', []):
            k1, k2, k3 = kernel_keys(k)
            seen['K1'].add(k1)
            seen['K2'].add(k2)
            seen['K3'].add(k3)
            for ax, n in (k.get('numels') or {}).items():
                axis_vals.add((ax, n))
        for e in obs.get('externs', []):
            seen['EXT'].add('extern:' + e)
        for e in obs.get('fallbacks', []):
            seen['EXT'].add('fallback:' + e)
    curve.append(point(recs[-1][0] if recs else 0))
    res = {'final': curve[-1], 'curve': curve}
    Path(a.out or camp / 'coverage.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['final']))


if __name__ == '__main__':
    main()
