"""WhiteFox step 1 (requirement summarisation) input rebuild on the target nightly.

Re-extracts, from the installed torch of the target env, the optimization source snippets that
WhiteFox feeds to the analysis LLM, in WhiteFox's own format (source-code-data/ + optim/*.json
hints), then renders the src2req prompts with WhiteFox's unchanged prompt_gen.Src2NLTorch and
templates (template-torch/starcoder-src2nl{,-pattern}.txt, as scripts/whitefox-torch-prompt-gen-src2req.sh).

Extraction follows how the released snippets were made (source-code-data/pytorch/...):
  * pre-grad function passes (hint `trigger`): source of the pass function (+ check_permute for the
    three permute fusions), same target line and helpers as WhiteFox's optim/inductor-inductor.json;
  * post-grad pattern-matcher opts (hint `pattern`): the pattern argument of the registering
    decorator (module-level helper patterns it references, e.g. `_cat_1`, are prepended);
    splitwithsizes_cat_replace additionally gets the `is_valid_splitwithsizes_cat` trigger hint;
  * mkldnn unary/binary/binary_unary (hint `pattern`): the registered pattern object whose repr maps
    to the key via WhiteFox's torch-exec/eval/match_mapping.txt (same normalisation as
    wf_trigger.py), written as an expanded CallFunction expression with `*_conv_args`/`*_linear_args`
    (as in the released snippets), black-formatted;
  * sfdp=k (hint `pattern`): body of fuse_attention._sfdp_pattern_{k+1} without `return`
    (k <-> k+1 as in match.py `_sfdp_replacement_{k+1}`).
Usage (target env python): extract_nightly.py <out_dir> <opts.json>
"""
import ast, json, re, sys, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
WF = Path('/data1/tzh/WhiteFox')
OUT = Path(sys.argv[1])
OPTS = json.loads(Path(sys.argv[2]).read_text())  # list of opt keys

import torch  # noqa: E402
import black  # noqa: E402
import wf_trigger as wt  # noqa: E402

TI = Path(torch.__file__).parent / '_inductor'
PRE = (TI / 'fx_passes/pre_grad.py').read_text()
POST = (TI / 'fx_passes/post_grad.py').read_text()
ATT = (TI / 'fx_passes/fuse_attention.py').read_text()

TRIGGER = {  # WhiteFox optim/inductor-inductor.json (target lines / helpers unchanged)
    'permute_linear_fusion': ('module.graph.erase_node(node)', ['permute_linear_fusion', 'check_permute']),
    'permute_matmul_fusion': ('module.graph.erase_node(node)', ['permute_matmul_fusion', 'check_permute']),
    'linear_permute_fusion': ('module.graph.erase_node(node)', ['linear_permute_fusion', 'check_permute']),
    # WhiteFox: `gm.graph.erase_node(node)`; on the nightly the erased variable is `bn_node`
    'fuse_conv_bn': ('gm.graph.erase_node(bn_node)', ['fuse_conv_bn']),
    'sink_cat_after_pointwise': ('g.erase_node(node)', ['sink_cat_after_pointwise']),
}
POSTGRAD = {'mm_plus_mm', 'cat_slice_cat', 'addmm', 'pointless_cumsum_replacement', 'splitwithsizes_cat_replace'}


def funcs(src, name):
    return [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == name]


def seg(src, node):
    """Source of node, dedented (col offset of the first line restored first)."""
    lines = src.splitlines()
    first = lines[node.lineno - 1][:node.col_offset]
    return textwrap.dedent(first + ast.get_source_segment(src, node)) if first.strip() == '' else ast.get_source_segment(src, node)


def func_src(src, name):
    fs = funcs(src, name)
    assert len(fs) == 1, (name, len(fs))
    return seg(src, fs[0])


def decorator_patterns(src, name):
    out = []
    for f in funcs(src, name):
        for d in f.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, 'id', '') in ('register_lowering_pattern', 'register_graph_pattern'):
                out.append(seg(src, d.args[0]))
    assert out, name
    return out


def module_assign(src, var):
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == var for t in n.targets):
            return seg(src, n)
    raise KeyError(var)


def sfdp_body(k):
    f = funcs(ATT, '_sfdp_pattern_%d' % (k + 1))
    assert len(f) == 1, k
    f = f[0]
    body = list(f.body)
    if isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant):
        body = body[1:]  # docstring
    lines = ATT.splitlines()
    parts = []
    for st in body:
        s = textwrap.dedent('\n'.join(lines[st.lineno - 1:st.end_lineno]))
        if isinstance(st, ast.Return):
            s = re.sub(r'^return\s+', '', s, count=1)
            s = re.sub(r'^\(\s*\n', '(\n', s)
        parts.append(s)
    return '\n'.join(parts)


# ---- mkldnn: registered patterns -> WhiteFox keys via match_mapping
def mkldnn_patterns():
    from torch._inductor import pattern_matcher as pm
    caps = []
    orig = pm.PatternEntry.register

    def reg(self, *a, **k):
        caps.append(self)
        return orig(self, *a, **k)
    pm.PatternEntry.register = reg
    from torch._inductor.fx_passes import mkldnn_fusion as mf
    mf._mkldnn_fusion_init()
    pm.PatternEntry.register = orig
    first = {}
    for e in caps:
        k = wt.MATCH_MAPPING.get(wt._norm(str(e.pattern)))
        if k is not None and k not in first:
            first[k] = e.pattern
    return first


def render(p):
    from torch._inductor import pattern_matcher as pm

    def fn_name(fns):
        f = fns[0]
        if isinstance(f, torch._ops.OpOverloadPacket):
            return 'aten.%s' % f.__name__ if f._qualified_op_name.startswith('aten::') else str(f)
        if isinstance(f, torch._ops.OpOverload):
            ns, rest = f.name().split('::')
            name = rest.replace('.', '.') if '.' in rest else rest + '.default'
            return '%s.%s' % (ns, name)
        return getattr(f, '__name__', repr(f))

    def r(x):
        if isinstance(x, pm.CallFunction):
            fn = fn_name(x.fns)
            args = list(x.args)
            items = []
            if all(type(a) is pm.Arg for a in args) and len(args) in (10, 6, 11) and ('pointwise' in fn):
                items.append({10: '*_conv_args', 6: '*_linear_args', 11: '*_conv_transpose_args'}[len(args)])
            else:
                items += [r(a) for a in args]
            items += ['%s=%s' % (k, r(v)) for k, v in x.kwargs.items()]
            if x.users is pm.MULTIPLE:
                items.append('_users=MULTIPLE')
            elif x.users != 1 or 'pointwise' in fn:  # released snippets spell _users=1 on the mkldnn call
                items.append('_users=%d' % x.users)
            return 'CallFunction(%s)' % ', '.join([fn] + items)
        if isinstance(x, pm.KeywordArg):
            return 'KeywordArg(%s)' % json.dumps(x.name)
        if type(x) is pm.Arg:
            return 'Arg()'
        if isinstance(x, pm.Ignored):
            return 'Ignored()'
        if isinstance(x, (list, tuple)):
            return '[%s]' % ', '.join(r(a) for a in x)
        return repr(x)
    return black.format_str(r(p), mode=black.Mode()).rstrip('\n')


def main():
    src_dir = OUT / 'source-code-data'
    optim = {}
    mk = None
    meta = {}
    for opt in OPTS:
        hints = []
        if opt in TRIGGER:
            line, names = TRIGGER[opt]
            codes = []
            for nm in names:
                p = src_dir / 'inductor-full' / f'{nm}.py'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(func_src(PRE, nm))
                codes.append(str(p))
            assert line in (src_dir / 'inductor-full' / f'{names[0]}.py').read_text(), (opt, line)
            hints.append({'type': 'trigger', 'target_line': line, 'func': opt, 'codes': codes})
            group = 'inductor'
            meta[opt] = {'from': 'fx_passes/pre_grad.py', 'symbols': names}
        elif opt in POSTGRAD:
            pats = decorator_patterns(POST, opt)
            if opt == 'cat_slice_cat':
                pats = [module_assign(POST, '_cat_1') + '\n' + pats[0]]
            p = src_dir / 'inductor-post-grad' / f'{opt}.py'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('\n'.join(pats))
            hints.append({'type': 'pattern', 'codes': [str(p)]})
            meta[opt] = {'from': 'fx_passes/post_grad.py', 'symbols': [opt], 'n_patterns': len(pats)}
            if opt == 'splitwithsizes_cat_replace':
                q = src_dir / 'inductor-post-grad' / 'is_valid_splitwithsizes_cat.py'
                q.write_text(func_src(POST, 'is_valid_splitwithsizes_cat'))
                # WhiteFox target line `return True` (the accepting return); on the nightly the
                # accepting return is the last line of the function
                tl = q.read_text().rstrip().splitlines()[-1].strip()
                assert tl.startswith('return ') and tl != 'return False', tl
                hints.append({'type': 'trigger', 'target_line': tl,
                              'func': 'is_valid_splitwithsizes_cat', 'codes': [str(q)]})
                meta[opt]['symbols'].append('is_valid_splitwithsizes_cat')
            group = 'postgrad'
        elif opt.startswith(('unary=', 'binary=', 'binary_unary=')):
            if mk is None:
                mk = mkldnn_patterns()
            p = src_dir / 'inductor-mkldnn' / f'{opt}.py'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(render(mk[opt]))
            hints.append({'type': 'pattern', 'codes': [str(p)]})
            group = 'mkldnn'
            meta[opt] = {'from': 'fx_passes/mkldnn_fusion.py (registered pattern, match_mapping key)'}
        elif opt.startswith('sfdp='):
            k = int(opt.split('=')[1])
            p = src_dir / 'inductor-sfdp' / f'{opt}.py'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(sfdp_body(k))
            hints.append({'type': 'pattern', 'codes': [str(p)]})
            group = 'sfdp'
            meta[opt] = {'from': 'fx_passes/fuse_attention.py', 'symbols': ['_sfdp_pattern_%d' % (k + 1)]}
        else:
            raise KeyError(opt)
        optim.setdefault(group, {})[opt] = {'hints': hints}

    (OUT / 'optim').mkdir(parents=True, exist_ok=True)
    for g, d in optim.items():
        (OUT / 'optim' / f'inductor-{g}.json').write_text(json.dumps(d, indent=4))

    # src2req prompts: WhiteFox prompt_gen.Src2NLTorch + templates, as whitefox-torch-prompt-gen-src2req.sh
    sys.path.insert(0, str(WF))
    sys.argv = ['prompt_gen']
    import prompt_gen
    sdir = OUT / 'src2req'
    sdir.mkdir(parents=True, exist_ok=True)
    for g in optim:
        tpl = (WF / 'template-torch' / ('starcoder-src2nl.txt' if g == 'inductor' else 'starcoder-src2nl-pattern.txt')).read_text()
        o = prompt_gen.Src2NLTorch(str(OUT / 'optim' / f'inductor-{g}.json'))
        for opt in o.get_opts():
            (sdir / f'{opt}.txt').write_text(o.get_prompt(tpl, opt))
    (OUT / 'extract_meta.json').write_text(json.dumps({
        'torch': torch.__version__, 'torch_git': torch.version.git_version, 'torch_dir': str(TI.parent),
        'n_opts': len(OPTS), 'opts': meta}, indent=1))
    print(json.dumps({'n': len(OPTS), 'groups': {g: len(d) for g, d in optim.items()}}))


if __name__ == '__main__':
    main()
