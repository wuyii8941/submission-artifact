"""Seed-2026-consistent candidate adjudication for seed-repeat groups.

Inputs per group (all under seed_repeat_20261206/analysis):
  <group>/minimized/<tid>.py|json
  rootcause_redo/ablation/<group>_s1.jsonl, _s2.jsonl
  rootcause_redo/ubcheck_<group>.json   {tid: [events]}          (optional)
  rootcause_redo/abl_<group>.json       {tid: {kind, decision, note}}  (targeted ablations)

Decisions: 'Mxx' (root cause in the main-eval M catalogue) or 'rej:<key>' or None (unmatched).
Rejection keys / labels are the seed-2026 ones (dec.REASONS + sync.py LBL).
"""
import json, re
from collections import defaultdict
from pathlib import Path

from rules import compute_verdict, load_ablation, body_of, btxt_of, op_of, crash_decision

AN = Path('/data1/tzh/new_experiments/seed_repeat_20261206/analysis')

REASONS = {
    'prec': 'precision noise (within eager 1-ulp spread, or passes under emulate_precision_casts)',
    'lowp': 'low-precision accumulation/rounding difference (compiled closer to true value or fp16 range overflow)',
    'cancel': 'precision: cancellation on identical/constant values amplified (rsqrt(eps), near-zero divisor)',
    'tie': 'ties in sort/argsort/topk/argmax/cummax/median/mode',
    'intub': 'integer UB (div/mod by zero, shift out of range)',
    'intovf': 'integer overflow / out-of-range float->int cast',
    'nan': 'NaN/inf comparison artifact',
    'rng': 'RNG difference (passes with fallback_random)',
    'tf32': 'TF32 / cuDNN algorithm noise',
    'invalid': 'invalid input',
    'not22': 'not reproduced 2/2 in fresh processes',
    'eagerfail': 'eager backend also fails (uninitialized memory etc.)',
    'harness': 'harness artifact',
    'oom': 'OOM / resource',
    'nyi': 'explicitly unsupported feature (NotImplementedError NYI)',
    'unconf': 'unconfirmed: could not be reduced to a standalone torch-only repro (not counted, listed in caveats)',
}
LBL = {'prec_sens': 'precision noise: compiled-vs-eager within 4x eager 1-ulp input-perturbation spread', **REASONS}
LBL['triage_wrap'] = 'integer overflow (triage label benign?:integer_wraparound; not minimized)'
LBL['triage_tie'] = 'ties in sort/topk/argmax (triage label benign:tie_sensitive_index; not minimized)'

SORT_RE = re.compile(r'torch\.(argsort|sort|topk|kthvalue|median|mode)\(|torch\.(max_pool|adaptive_max_pool)\w*\([^)]*return_indices=True')
SORT_OPN_RE = re.compile(r'^(argsort|sort|topk|kthvalue|median|mode)$')
NORM_FULL_RE = re.compile(r'(group_norm|layer_norm|rms_norm|var_mean|torch\.var\(|torch\.std\()')
ADAPT_INT_RE = re.compile(r'adapt\(out, [^\n]*torch\.(u?int\d+|uint\d+)\)')
HALF_RE = re.compile(r'half\(\)|float16|bfloat16')


def load_group(group):
    d = AN / group
    ids = sorted(int(p.stem) for p in (d / 'minimized').glob('*.py'))
    return d, ids


def ind_record(R, t):
    for x in R.get(t, {}).get('inductor', []):
        if x.get('status') in ('candidate_numeric', 'candidate_crash'):
            return x
    recs = R.get(t, {}).get('inductor', [])
    return recs[0] if recs else None


def det_of(rec):
    if not rec:
        return []
    return (rec.get('forward') or []) + (rec.get('backward') or [])


def nan_rule(det):
    return bool(det) and all(
        d.get('kind') in ('nonfinite_pattern', 'nonfinite_vs_fp64') and d.get('eager_nonfinite', 0) > 0
        for d in det)


def numeric_rules(body, v, det, ub_events, opn=''):
    """Ordered seed-2026 rejection / mechanism rules for a numeric review candidate.
    Order mirrors main_eval_v1/analysis/rootcause/work/auto_rules.py:
      ubcheck -> emulate_precision_casts -> sort/tie -> full+norm cancel -> eagerfail ->
      nan -> adapt-int -> lowp -> float prod.
    dtype/shape mechanism rules (M18/M19/M09/M14) come from seed-2026's manual/auto decisions.
    Returns (decision, note) or (None, None).  Targeted ablations are applied by the caller first."""
    evs = ub_events or []
    if any('zero-divisor' in e or 'shift-out-of-range' in e for e in evs):
        return 'rej:intub', 'ubcheck: ' + ', '.join(sorted(set(evs)))
    if any('int-overflow' in e for e in evs):
        return 'rej:intovf', 'ubcheck: ' + ', '.join(sorted(set(evs)))
    kinds = {d.get('kind') for d in det}
    if 'emul-pass' in v:
        return 'rej:prec', 'passes with emulate_precision_casts (stage-2)'
    if 'dtype' in kinds:
        if 'huber_loss' in body:
            return 'M19', 'huber_loss mixed-dtype output'
        if 'soft_margin_loss' in body:
            return 'M18', 'soft_margin_loss mixed-dtype output'
    if 'shape' in kinds:
        if ('masked_select' in body or 'unique(' in body) and 'squeeze' in body:
            return 'M14', 'unbacked size-1 masked_select/unique + squeeze output shape'
        if 'multilabel_margin_loss' in body:
            return 'M09', 'multilabel_margin_loss decomposition output shape'
    if SORT_RE.search(body) or (opn and (SORT_OPN_RE.match(opn) or (re.search(r'max_pool', opn) and 'return_indices=True' in body))):
        return 'rej:tie', 'pattern: sort/argsort/topk/max_pool indices in compiled program'
    if 'torch.full(' in body and NORM_FULL_RE.search(body):
        return 'rej:cancel', 'pattern: normalisation/variance of a torch.full constant'
    if 'eager-backend-fails' in v:
        return 'rej:eagerfail', 'difference also with backend=eager'
    if 'empty_like' in body:
        return 'rej:eagerfail', 'pattern: empty_like (uninitialized memory) read into outputs'
    if nan_rule(det):
        return 'rej:nan', 'auto: eager output itself non-finite; nonfinite pattern differs'
    if ADAPT_INT_RE.search(body):
        return 'rej:intovf', 'auto: result cast to an integer dtype via adapt'
    if HALF_RE.search(body) and not re.search(r'amax|amin|aminmax|ceil_mode|hardswish|remainder', body):
        return 'rej:lowp', 'auto: low-precision (fp16/bf16) computation, no known-RC trigger (pattern)'
    if re.search(r'prod[.(]', body) and any(d.get('kind') in ('nonfinite_vs_fp64', 'nonfinite_pattern') for d in det):
        return 'rej:lowp', 'auto: prod overflow to non-finite (compiled non-finite, eager finite)'
    if re.search(r'torch\.prod\([^\n]*dtype=torch\.float', body) and body.count('torch.') <= 3:
        return 'rej:lowp', 'auto: float prod overflow (pattern)'
    return None, None


def classify(group, abl_dir=None, ub=None, ablres=None):
    """Return (decisions dict tid_str -> [decision, note], verdict, ablation records)."""
    abl_dir = Path(abl_dir or (Path(__file__).resolve().parent / 'ablation'))
    R = load_ablation(abl_dir, group)
    V = compute_verdict(R)
    ub = ub or {}
    ablres = ablres or {}
    out = {}
    for t, v in sorted(V.items()):
        ts = str(t)
        src = (AN / group / 'minimized' / f'{ts}.py').read_text()
        body = btxt_of(src)
        opn = op_of(src)
        if v.startswith('reject:precision(1ulp-sens)'):
            out[ts] = ['rej:prec_sens', 'stage1 sens: |compiled-eager| within 4x eager 1-ulp spread']; continue
        if v.startswith('reject:not-reproduced') or v.startswith('reject:not-2/2'):
            out[ts] = ['rej:not22', v]; continue
        rec = ind_record(R, t)
        if 'crash' in v:
            err = (rec.get('error') or '') if rec else ''
            d = crash_decision(err, body)
            if d is None:
                out[ts] = [None, 'crash: no catalogue rule matched']
            else:
                out[ts] = [d, 'crash signature']
            continue
        # numeric review candidate
        if ts in ablres and ablres[ts].get('decision'):
            out[ts] = [ablres[ts]['decision'], ablres[ts].get('note') or 'targeted ablation']
            continue
        det = det_of(rec)
        d, note = numeric_rules(body, v, det, ub.get(ts), opn)
        if d is None:
            out[ts] = [None, 'numeric: no catalogue rule matched']
        else:
            out[ts] = [d, note]
    return out, V, R
