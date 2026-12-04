"""WhiteFox optimization-trigger instrumentation, re-implemented for torch 2.16.0.dev20261125.

Original WhiteFox (OOPSLA'24 sec. 4 "Instrumentation"; torch-exec/template_exec.py MATCH_COV_FILE,
eval/match.py): a patched torch logs, during torch.compile, the name of every optimization whose
replacement fires (pattern-matcher replacement functions; for function passes the "trigger"
target line, e.g. `graph.erase_node(node)`). match.py maps log entries to the 61 optimization keys
(match_mapping.txt for mkldnn pattern reprs; `_sfdp_replacement_{k+1}` -> `sfdp=k`), and a test
file `<opt>_<i>.py` counts as triggering iff its own `<opt>` appears in its log; CPU and CUDA
logs are unioned.

Nightly equivalent (no torch patch; monkeypatching at import, before any compile):
  * pattern-matcher opts: wrap {Lowering,Graph,Replacement}PatternEntry.apply (called exactly when a
    match is accepted and the replacement fires) and log
      - handler.__name__ (Lowering/Graph entries; e.g. mm_plus_mm, cat_slice_cat, addmm,
        pointless_cumsum_replacement, splitwithsizes_cat_replace),
      - search_fn/replace_fn names of Replacement entries (tagged at register_replacement time),
      - str(entry.pattern) (used for the mkldnn unary/binary/binary_unary keys of match_mapping.txt).
  * function-pass opts (fuse_conv_bn, linear_permute_fusion, permute_linear_fusion,
    permute_matmul_fusion, sink_cat_after_pointwise): wrap the pass in fx_passes.pre_grad and log
    its name iff the graph was rewritten (node set changed) == the target line was reached.
  * Removed on the nightly (never trigger, not generated): replace_fx, cat_mm, cat_addmm.
"""
import contextvars
import functools
import json
import re
from pathlib import Path

WF = Path('/data1/tzh/WhiteFox')
HITS = []  # filled during compile; caller clears per program
_cur = contextvars.ContextVar('wf_reg', default=None)

FUNC_PASSES = ['fuse_conv_bn', 'linear_permute_fusion', 'permute_linear_fusion',
               'permute_matmul_fusion', 'sink_cat_after_pointwise']
HANDLER_OPTS = {'mm_plus_mm': 'mm_plus_mm', 'cat_slice_cat': 'cat_slice_cat', 'addmm': 'addmm',
                'pointless_cumsum_replacement': 'pointless_cumsum_replacement',
                'splitwithsizes_cat_replace': 'splitwithsizes_cat_replace'}
REMOVED = ['replace_fx', 'cat_mm', 'cat_addmm']


def _norm(s):
    """Pattern-repr normalisation nightly -> WhiteFox era: drop whitespace, the `mkldnn.` op
    namespace prefix and `_users=N` annotations; silu, now matched in its decomposed form
    x / (1 + exp(-x)), is rewritten to the WhiteFox-era form x * sigmoid(x)."""
    s = re.sub(r',_users=\d+', '', ''.join(s.split())).replace('mkldnn.', '')
    m = re.fullmatch(r'CallFunction\(\[div,\.\.\.\],(CallFunction\(\w+\.default(?:,Arg\(\))+\)),'
                     r'CallFunction\(\[add,\.\.\.\],CallFunction\(\[exp,\.\.\.\],CallFunction\(\[neg,\.\.\.\],\1\)\),1\)\)', s)
    if m:
        s = 'CallFunction([mul,...],%s,CallFunction([sigmoid,...],%s))' % (m.group(1), m.group(1))
    return s


def _load_match_mapping():
    """match.py: pattern repr -> opt key (lines with 'inner'/'inplace' skipped as in match.py)."""
    m = {}
    for line in (WF / 'torch-exec/eval/match_mapping.txt').read_text().splitlines():
        if 'inner' in line or 'inplace' in line:
            continue
        k, v = line.split(': ', 1)
        m[_norm(v)] = k
    return m


MATCH_MAPPING = _load_match_mapping()


def opt_of(name):
    """Map one logged name to a WhiteFox optimization key (or None)."""
    if name.startswith('_sfdp_replacement_'):
        return 'sfdp=%d' % (int(name.rsplit('_', 1)[1]) - 1)
    if name in HANDLER_OPTS:
        return HANDLER_OPTS[name]
    if name in FUNC_PASSES:
        return name
    return MATCH_MAPPING.get(_norm(name))


def install():
    import torch
    from torch._inductor import pattern_matcher as pm
    from torch._inductor.fx_passes import pre_grad

    # tag Replacement entries with their search/replace fn names
    orig_reg = pm.register_replacement

    @functools.wraps(orig_reg)
    def register_replacement(search_fn, replace_fn, *a, **k):
        tok = _cur.set((getattr(search_fn, '__name__', '?'), getattr(replace_fn, '__name__', '?')))
        try:
            return orig_reg(search_fn, replace_fn, *a, **k)
        finally:
            _cur.reset(tok)
    pm.register_replacement = register_replacement

    orig_register = pm.PatternEntry.register

    def register(self, *a, **k):
        names = _cur.get()
        if names is not None and not hasattr(self, '_wf_names'):
            try:
                object.__setattr__(self, '_wf_names', names)
            except Exception:
                pass
        return orig_register(self, *a, **k)
    pm.PatternEntry.register = register

    def wrap_apply(cls):
        orig = cls.apply

        def apply(self, match, graph, node):
            names = list(getattr(self, '_wf_names', ()))
            h = getattr(self, 'handler', None)
            if h is not None:
                names.append(getattr(h, '__name__', repr(h)))
            try:
                names.append(str(self.pattern))
            except Exception:
                pass
            HITS.append(names)
            return orig(self, match, graph, node)
        cls.apply = apply
    for cls in (pm.LoweringPatternEntry, pm.GraphPatternEntry, pm.ReplacementPatternEntry):
        wrap_apply(cls)

    def wrap_pass(name):
        orig = getattr(pre_grad, name)

        @functools.wraps(orig)
        def f(gm, *a, **k):
            before = [(n.op, str(n.target)) for n in gm.graph.nodes]
            out = orig(gm, *a, **k)
            g = out if out is not None else gm
            after = [(n.op, str(n.target)) for n in g.graph.nodes]
            if before != after:
                HITS.append([name])
            return out
        setattr(pre_grad, name, f)
    for name in FUNC_PASSES:
        if hasattr(pre_grad, name):
            wrap_pass(name)
    return torch


def triggered_opts(hits):
    s = set()
    for names in hits:
        for n in names:
            o = opt_of(n)
            if o is not None:
                s.add(o)
    return s


if __name__ == '__main__':
    print(json.dumps({'n_match_mapping': len(MATCH_MAPPING)}))
