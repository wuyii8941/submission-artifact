"""Seed-2026-consistent candidate adjudication helpers for the seed-repeat pt_B/pt_D groups.

Mirrors main_eval_v1/analysis/rootcause/work/{verdict.py, orch_noise.py, auto_rules.py}.
"""
import json, re
from collections import defaultdict
from pathlib import Path

AN_MAIN = Path('/data1/tzh/new_experiments/main_eval_v1/analysis')
WORK_MAIN = AN_MAIN / 'rootcause' / 'work'


def _iter_sens(s):
    for k in ('fwd', 'bwd'):
        for o in s.get(k, []):
            yield o


def noise(s):
    """Same criterion as main_eval_v1/analysis/rootcause/work/orch_noise.py."""
    if 'error' in s:
        return False
    for o in _iter_sens(s):
        ce = o['ce']
        if 'shape' in ce:
            return False
        if 'none' in ce:
            if ce['none'][0] != ce['none'][1]:
                return False
            continue
        if 'im' in ce:
            if ce['im'] > 0:
                return False
            continue
        pe = max((p.get('d', 0) for p in o['pe'] if 'd' in p), default=0)
        pnf = max((p.get('nf', 0) for p in o['pe'] if 'nf' in p), default=0)
        if ce.get('nf', 0) > pnf:
            return False
        if ce.get('d', 0) > 0 and (pe == 0 or ce['d'] / pe > 4):
            return False
    return True


def load_ablation(abl_dir, group):
    R = defaultdict(lambda: defaultdict(list))
    for stage in ('s1', 's2'):
        p = Path(abl_dir) / f'{group}_{stage}.jsonl'
        if p.exists():
            for l in open(p):
                d = json.loads(l)
                R[d['tid']][d['variant']].append(d)
    return R


def compute_verdict(R):
    """verdict.py semantics (stage2 of the repeat redo carries only inductor_emul)."""
    out = {}
    for t, r in sorted(R.items()):
        if 'sens' not in r or 'inductor' not in r:
            continue
        st = lambda v: [x.get('status') for x in r.get(v, [])]
        ind = st('inductor')
        kind = ind[0]
        s = r['sens'][0]['sens']
        if kind == 'candidate_numeric' and noise(s):
            v = 'reject:precision(1ulp-sens)'
        elif kind not in ('candidate_numeric', 'candidate_crash'):
            v = 'reject:not-reproduced(fresh %s)' % kind
        else:
            flags = []
            if 'eager' in r and any(x != 'pass' for x in st('eager')):
                flags.append('eager-backend-fails')
            if kind == 'candidate_numeric':
                if 'inductor_emul' in r and all(x == 'pass' for x in st('inductor_emul')):
                    flags.append('emul-pass')
                if 'inductor_fbr' in r and all(x == 'pass' for x in st('inductor_fbr')):
                    flags.append('fbr-pass')
                if 'inductor_notf32' in r and all(x == 'pass' for x in st('inductor_notf32')):
                    flags.append('notf32-pass')
            v = 'review:' + kind + ((':' + ','.join(flags)) if flags else '')
        out[t] = v
    return out


def body_of(src):
    if 'def fuzzed_program' in src:
        return src.split('def fuzzed_program', 1)[1].split('\n\n', 1)[0]
    return src


def op_of(src):
    m = re.search(r"load_sample\('op:([^:']*)", src)
    return m.group(1) if m else ''


def btxt_of(src):
    """body_of with the _S.op( placeholder replaced by the sampled op name (seed-2026 auto_abl btxt)."""
    b = body_of(src)
    opn = op_of(src)
    return b.replace('_S.op(', opn + '(') if opn else b


# ---------------------------------------------------------------------------
# crash rules (error text from the stage1 inductor record; body from the minimized program)
# ---------------------------------------------------------------------------
CRASH_RULES = [
    (r"Cannot set version_counter for inference tensor", None, 'M01'),
    (r"view Float as ComplexFloat|viewComplex", None, 'M05'),
    (r"NYI SymInt equality|Scalar\.h.*NYI SymInt", None, 'M08'),
    (r"Cannot view a tensor with shape", None, 'M10'),
    (r"PendingUnbackedSymbolNotFound", None, 'M12'),
    (r"built-in method cov|call_function.*cov", None, 'M13'),
    (r"Error in op: torch\.ops\.aten\.masked_select\.default", None, 'M14'),
    (r"RuntimeError: u\d+ (?:<=|>=) \d+", None, 'M14'),
    (r"call_method expand\(", r'masked_select|unique|expand', 'M14'),
    (r"CUDA driver error: invalid argument", None, 'M15'),
    (r"not implemented for 'UInt64'|Bool.*UInt64|UInt64.*Bool", None, 'M17'),
    (r"'tuple' object has no attribute 'realize'", None, 'M21'),
    (r"Scalar \d+ is out of range for type int32|out of range for type int32", None, 'M22'),
    (r"IndexError: list index out of range", r'softmax', 'M23'),
    (r"aten::pow\(\) Expected a value of type 'Tensor'.*SymInt", None, 'M25'),
    (r"expected: len\(padding\) == \d+", None, 'M26'),
    (r"(?:query|key|value): last dimension must be contiguous", None, 'M30'),
    (r"Unexpected tiling", None, 'M32'),
    (r"atomic_add does not support", None, 'M35'),
    (r"KeyError: 'complex\d+'", None, 'M37'),
    (r"NameError: name '(?:zuf|u)\d+' is not defined", None, 'M40'),
    (r"Error in op: torch\.ops\.aten\.constant_pad_nd", None, 'M41'),
    (r"isIntList\(\) INTERNAL ASSERT", None, 'M42'),
    (r"wrong number of dimensions\d+ for op: torch\.ops\.aten\.unique_consecutive", None, 'M44'),
    (r"n=copy__\d+.*repeat_", None, 'M46'),
    (r"ZeroDivisionError: float division by zero", r'var', 'M47'),
    (r"InductorError: AssertionError: -\d+", r'roll|unfold', 'M50'),
    (r"TypeError: Cannot convert expression to float", r'group_norm', 'M52'),
    (r"'>=' not supported between instances of 'complex' and 'float'", None, 'M53'),
    (r"NotImplementedError: View", r'select\.int|\.take', 'M54'),
    (r"FakeTensorDeviceMismatchError|Tensor on device cpu is not on the expected device", None, 'M56'),
    (r"AttributeError: 'int' object has no attribute 'meta'", None, 'M57'),
    (r"topological sort did not consume all nodes", None, 'M61'),
    (r"Error in op: torch\.ops\.aten\.index\.Tensor", None, 'M65'),
    (r"Error in op: torch\.ops\.aten\.pow\.Scalar", None, 'M68'),
    (r"illegal memory access|unspecified launch failure", r'searchsorted', 'M16'),
    # OATest crash root causes M29/M31/M34/M59/M60 (seed-2026 OAT adjudicated these by hand;
    # same error signatures + catalogue mechanisms, see main_eval_v1 rootcauses_main.md)
    (r"expected rnumel1 == 1 and rnumel2 != 1", None, 'M29'),
    (r"expected inside_reduction", r'cat[.(]', 'M29'),
    (r"RecursionError: maximum recursion depth exceeded", r'cat[.(]', 'M31'),
    (r"ModularIndexing is not defined", None, 'M34'),
    (r"Cycle detected in memory planning", None, 'M59'),
    (r"not enough values to unpack \(expected 2, got 1\)", r'foreach', 'M60'),
    # rejection reasons from crash signatures
    (r"integer modulo by zero|ZeroDivisionError: division by zero", None, 'rej:intub'),
    (r"illegal memory access|unspecified launch failure|device-side assert triggered", None, 'rej:intub'),
    (r"tensors used as indices must be long, int, byte or bool", None, 'rej:invalid'),
    (r"Could not run .*SparseCUDA", None, 'rej:invalid'),
    (r"NotImplementedError: NYI:", None, 'rej:nyi'),
    (r"view_as_real doesn't work on unresolved conjugated", None, 'rej:harness'),
    (r"_LinAlgError: linalg\.svd", None, 'rej:prec'),
]


def crash_decision(err, body, op_name=None):
    e = err or ''
    o = body or ''
    for rx, opq, d in CRASH_RULES:
        if re.search(rx, e) and (opq is None or re.search(opq, o) or (op_name and re.search(opq, op_name))):
            return d
    return None
