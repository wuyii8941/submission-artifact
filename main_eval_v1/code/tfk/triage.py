"""Triage: cluster fresh-process-reproduced alarms into normalized signatures and
label clusters that match registered known mechanisms / controls.

A signature is a triage key, never a root-cause verdict.  Labels:
  known:<id>        matches a registered known mechanism (message regex + op predicate)
  benign:<class>    registered benign class (integer wrap-around of an out-of-range
                    value, tie-sensitive index outputs)
  unresolved        everything else (needs minimization + review)
"""
import argparse
import collections
import json
import re
from pathlib import Path

# Registered known mechanisms.  'ops' is a predicate on the program's op list.
KNOWN = [
    # --- PyTorch 2.11 positive controls (submission-artifact/data/confirmed_bugs/pytorch)
    {'id': 'ctrl_004_splitscan_none_index', 're': r'list indices must be integers or slices, not NoneType',
     'ops': lambda ops: any(k in o for o in ops for k in ('cumsum', 'cumprod', 'logcumsumexp', 'cummax', 'cummin'))},
    {'id': 'ctrl_019_flip_0d', 're': r'IndexError: list index out of range',
     'ops': lambda ops: any('flip' in o for o in ops)},
    {'id': 'ctrl_009_inference_mode_weakref', 're': r"<weakref at 0x[0-9a-f]+; to '(torch\.storage\.)?UntypedStorage'",
     'ops': lambda ops: True},
    {'id': 'ctrl_017_randperm_pattern', 're': r'Not all inputs to pattern found in match\.kwargs', 'ops': lambda ops: True},
    {'id': 'ctrl_007_assoc_scan_lifted', 're': r'Unable to generate code for associative_scan op', 'ops': lambda ops: True},
    {'id': 'ctrl_020_complex_get_name', 're': r"'complex' object has no attribute 'get_name'", 'ops': lambda ops: True},
    {'id': 'ctrl_012_while_loop_stride', 're': r'Expected carried_inputs and body_output to have same metadata',
     'ops': lambda ops: True},
    {'id': 'ctrl_027_cat_axis', 're': r"unexpected keyword argument 'axis'", 'ops': lambda ops: True},
    {'id': 'ctrl_012_while_loop_stride?', 're': r"Expected (body_fn_output and carried_inputs|carried_inputs and body_output) to have same metadata but found:\s*pair\[\d+\] differ in 'stride",
     'ops': lambda ops: any('while_loop' in o for o in ops)},
    {'id': 'ctrl_021_complex_abs_angle_transpose_bwd?', 're': r'expected size \d+==\d+, stride \d+==\d+ at dim',
     'ops': lambda ops: any(o in ('abs', 'angle', 'torch.abs', 'torch.angle', 'torch.absolute') for o in ops)},
    {'id': 'ctrl_029_fft_bwd_stride?', 're': r'expected size \d+==\d+, stride \d+==\d+ at dim',
     'ops': lambda ops: any(o.startswith('fft.') for o in ops)},
    {'id': 'ctrl_013_cumprod_splitdim_bwd?', 're': r'TritonSplitDimKernel|SplitScan|split_scan|unsupported reduction',
     'ops': lambda ops: any('cumprod' in o for o in ops)},
    # --- previously confirmed mechanisms from the 2026-11 runs
    {'id': 'prior_pow_symint_exponent', 're': r"aten::pow\(\) Expected a value of type 'Tensor' for argument '(exponent|self)' but instead found type 'Sym",
     'ops': lambda ops: True},
    {'id': 'prior_nan_not_comparable', 're': r"The argument 'nan' is not comparable", 'ops': lambda ops: True},
    {'id': 'prior_backward_unbound_symbol', 're': r"name 'zuf\d+' is not defined", 'ops': lambda ops: True},
]

NORM = [
    (re.compile(r'0x[0-9a-f]+'), '0xADDR'),
    (re.compile(r'\b(s|u|zuf|buf|arg|primals_|tangents_|tmp|var_node_|x|y|r0_)\d+(_\d+)?\b'), r'\1N'),
    (re.compile(r'\d+'), 'N'),
    (re.compile(r'\s+'), ' '),
]


ERR_LINE = re.compile(r'^\s*([\w.]*(?:Error|Exception|Exhausted|Failed)\b:?.*)$', re.M)


def norm_msg(msg):
    msg = (msg or '').split('\n\nSet TORCHDYNAMO_VERBOSE')[0].strip()
    errs = [m.group(1) for m in ERR_LINE.finditer(msg)]
    # innermost "SomethingError: message" line; fall back to the first line
    core = errs[-1] if errs else (msg.splitlines() or [''])[0]
    for pat, rep in NORM:
        core = pat.sub(rep, core)
    return core[:240]


def last_frame(tb):
    frames = re.findall(r'File "([^"]+)", line \d+, in (\w+)', tb or '')
    inner = [f for f in frames if '/torch/' in f[0]]
    if not inner:
        return None
    path, fn = inner[-1]
    return path.split('/torch/', 1)[1] + ':' + fn


def program_ops(r):
    return sorted({o for o in (r.get('meta') or {}).get('ops', []) if o not in ('constant',)})


def int_program(src):
    return bool(re.search(r'dtype=(torch\.)?(u?int\d+|bool)', src or ''))


def wrap_multiple(m):
    d = m.get('max_abs_diff')
    if not d:
        return None
    for p in (8, 16, 32, 64):
        q = d / (2 ** p)
        if q >= 1 and abs(q - round(q)) < 1e-6:
            return p
    return None


def signature(r):
    st = r['status']
    if st == 'candidate_crash':
        return ('crash', r.get('stage'), (r.get('error') or '').split(':', 1)[0], norm_msg(r.get('error')),
                last_frame(r.get('traceback')))
    ms = [(ph, m) for ph in ('forward', 'backward', 'double') for m in r.get(ph, [])]
    kinds = tuple(sorted({(ph, m.get('kind')) for ph, m in ms}))
    dtypes = tuple(sorted({m.get('dtype') for _, m in ms if m.get('dtype')}))
    return ('numeric', kinds, dtypes, tuple(program_ops(r)))


# Numeric controls: (id, op predicate, phases) -> lead only; needs minimization + review.
NUMERIC_LEADS = [
    ('ctrl_002_adaptive_pool_flatten_sum', lambda ops: any('adaptive_avg_pool' in o for o in ops), {'forward'}),
    ('ctrl_003_005_slice_scatter_bwd', lambda ops: any('slice_scatter' in o for o in ops), {'backward'}),
    ('ctrl_010_diagonal_scatter_bwd', lambda ops: any('diagonal_scatter' in o for o in ops), {'backward'}),
    ('ctrl_015_index_family_expanded', lambda ops: any(o in ('index_add', 'index_copy', 'index_fill', 'index_put')
                                                       for o in ops), {'forward', 'backward'}),
    ('ctrl_023_div_trunc', lambda ops: any(o in ('div', 'torch.div', 'torch.divide', 'torch.true_divide') or
                                           o.startswith('div') for o in ops), {'forward'}),
    ('ctrl_024_foreach_sub_alpha', lambda ops: any('_foreach_sub' in o for o in ops), {'forward'}),
]


ENV_CLASSES = [
    # Higher-order-op user contract: the loop body changes dtype/shape of a carried
    # value. Eager does not check it; compile rejects it. Not a compiler defect.
    ('benign:hop_body_contract',
     r"Expected (body_fn_output and carried_inputs|carried_inputs and body_output) to have same metadata but found:\s*pair\[\d+\] differ in '(dtype|shape|size)"),
    # PT 2.11 Dynamo ignores set_default_device for factories traced inside the
    # function: a CPU FakeTensor (no device field) meets a CUDA tensor.
    ('env:pt211_default_device_ignored',
     r"Dynamo failed to run FX node with fake tensors.*FakeTensor\(\.\.\., size=\([^)]*\)(, dtype=torch\.\w+)?(, requires_grad=True)?\)"),
]


def label(r, sig):
    text = (r.get('error') or '') + '\n' + (r.get('traceback') or '')
    ops = program_ops(r)
    if r.get('status') == 'candidate_crash':
        for lab, rx in ENV_CLASSES:
            if re.search(rx, r.get('error') or '', re.S):
                return lab
    for k in KNOWN:
        if re.search(k['re'], text) and k['ops'](ops):
            return 'known:' + k['id']
    if sig[0] == 'numeric':
        phases = {ph for ph in ('forward', 'backward', 'double') if r.get(ph)}
        for cid, pred, need in NUMERIC_LEADS:
            if pred(ops) and phases & need:
                return 'lead:' + cid
        ms = [m for ph in ('forward', 'backward', 'double') for m in r.get(ph, [])]
        if ms and all(m.get('kind') == 'exact' and m.get('tie_sensitive') for m in ms):
            return 'benign:tie_sensitive_index'
        if ms and int_program(r.get('source')) and all(wrap_multiple(m) for m in ms if 'max_abs_diff' in m) \
                and any('max_abs_diff' in m for m in ms):
            return 'benign?:integer_wraparound'
    return 'unresolved'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    camp = Path(a.campaign)
    recs = {}
    for f in sorted((camp / 'results').glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            recs[r['task']['id']] = r
    rep = {}
    rp = camp / 'replay' / 'replay.jsonl'
    if rp.exists():
        for line in open(rp):
            x = json.loads(line)
            rep[x['task']['id']] = x['reproduced']
    clusters = collections.OrderedDict()
    for tid in sorted(recs):
        r = recs[tid]
        if r['status'] not in ('candidate_crash', 'candidate_numeric'):
            continue
        sig = signature(r)
        key = json.dumps(sig, default=str)
        c = clusters.setdefault(key, {'signature': sig, 'members': [], 'reproduced': 0, 'not_reproduced': 0,
                                      'unreplayed': 0, 'labels': collections.Counter(), 'first_t': r['t_rel']})
        c['members'].append(tid)
        if tid in rep:
            c['reproduced' if rep[tid] else 'not_reproduced'] += 1
        else:
            c['unreplayed'] += 1
        c['labels'][label(r, sig)] += 1
    out = []
    for c in clusters.values():
        c['label'] = c['labels'].most_common(1)[0][0]
        c['labels'] = dict(c['labels'])
        c['representative'] = next((m for m in c['members'] if rep.get(m)), c['members'][0])
        c['n'] = len(c['members'])
        c['members'] = c['members'][:50]
        out.append(c)
    out.sort(key=lambda c: (-c['reproduced'], -c['n']))
    summary = {
        'alarms': sum(c['n'] for c in out),
        'clusters': len(out),
        'reproduced_clusters': sum(1 for c in out if c['reproduced']),
        'by_label_reproduced': dict(collections.Counter(c['label'] for c in out if c['reproduced'])),
        'known_hit': sorted({c['label'] for c in out if c['label'].startswith('known:') and c['reproduced']}),
        'leads_reproduced': sorted({c['label'] for c in out if c['label'].startswith('lead:') and c['reproduced']}),
    }
    dest = Path(a.out or camp / 'triage.json')
    dest.write_text(json.dumps({'summary': summary, 'clusters': out}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
