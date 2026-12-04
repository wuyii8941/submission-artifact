"""K2 sanity check: re-derive op sets from kernel names and recount under coarser normalizations."""
import pickle, re, collections, json, sys, itertools
import torch
ARMS = ['A', 'B', 'C', 'D', 'OAT', 'WF']
K = {a: pickle.load(open(f'../cov/merged/{a}.pkl', 'rb'))[2] for a in ARMS}
V = {n.split('::')[1].split('.')[0] for n in torch._C._dispatch_get_all_op_names() if n.startswith(('aten::', 'prims::'))}
V |= {n.split('::')[1].split('.')[0] for n in torch._C._dispatch_get_all_op_names() if '::' in n}
V |= {'prepare_softmax_online', '__lshift__', '__rshift__', '__and__', '__or__', '__xor__', '__ilshift__', '__irshift__', '__iand__', '__ior__', '__ixor__', 'triton_kernel_wrapper_functional', 'triton_kernel_wrapper_mutation', 'flex_attention', 'flex_attention_backward', 'wrap_with_autocast', 'invoke_subgraph', 'while_loop', 'cond', 'scan', 'associative_scan', 'map_impl', 'auto_functionalized', 'with_effects'}
from functools import lru_cache
@lru_cache(None)
def seg(s):
    """segment s into known op names (longest-first); returns tuple or None"""
    if not s: return ()
    best = None
    for i in range(len(s), 0, -1):
        h = s[:i]
        if h in V and (i == len(s) or s[i] == '_'):
            r = seg(s[i + 1:])
            if r is not None:
                cand = (h,) + r
                if best is None or len(cand) < len(best): best = cand
    return best
def parse(n):
    m = re.match(r'^(triton_[a-z]+|cpp)_fused_?(.*)$', n)
    if not m: return None, None
    return m.group(1), seg(m.group(2))
VIEW = {'view', 'reshape', '_unsafe_view', 'squeeze', 'unsqueeze', 't', 'transpose', 'permute', 'expand', 'clone', 'alias', 'lift_fresh', 'lift_fresh_copy',
        'slice', 'select', 'as_strided', 'contiguous', 'detach', 'expand_as', 'view_as', 'flatten', 'unflatten', 'movedim', 'unbind', 'split', 'split_with_sizes', 'chunk', 'narrow', 'diagonal', 'numpy_T', 'mT', 'swapaxes', 'swapdims', 'squeeze_copy', 'view_copy', 'unsqueeze_copy', 'permute_copy', 'transpose_copy', 'expand_copy', 'slice_copy', 'select_copy', 'alias_copy', '_reshape_alias', 'unfold', '_to_copy', 'copy', 'copy_', 'to'}
CONST = {'full', 'scalar_tensor', 'new_zeros', 'new_ones', 'new_full', 'new_empty', 'zeros', 'ones', 'empty', 'zeros_like', 'ones_like', 'full_like', 'empty_like', 'fill', 'arange', 'iota', 'empty_strided', 'new_empty_strided', 'empty_permuted', 'fill_', 'zero_', 'zero'}
KIND = {'triton_poi': 'poi', 'triton_per': 'red', 'triton_red': 'red', 'triton_spl': 'red', 'triton_for': 'red', 'triton_tem': 'tem', 'triton_flex': 'tem', 'cpp': 'cpp'}
out = {}
unparsed = collections.Counter()
for a in ARMS:
    n0 = len(K[a]); s1, s2, s3, pairs, ops, nops = set(), set(), set(), set(), set(), []
    bad = 0
    for n in K[a]:
        kind, o = parse(n)
        if o is None:
            bad += 1; unparsed[a] += 1; s1.add(n); s2.add(n); s3.add(n); continue
        kk = KIND.get(kind, kind)
        s1.add((kk, o))
        o2 = tuple(x for x in o if x not in VIEW)
        s2.add((kk, o2))
        o3 = tuple(x for x in o2 if x not in CONST)
        s3.add((kk, o3))
        ops.update(o3); nops.append(len(o3))
        pairs.update(itertools.combinations(sorted(set(o3)), 2))
    c = collections.Counter(min(k, 6) for k in nops)
    out[a] = dict(K2=n0, unparsed=bad, merge_per_red=len(s1), drop_views=len(s2), drop_views_consts=len(s3), op_pairs=len(pairs), ops=len(ops),
                  share_ge6ops=round(sum(1 for k in nops if k >= 6) / max(1, len(nops)), 3), ops_hist={k: c[k] for k in sorted(c)})
hdr = ['K2', 'merge_per_red', 'drop_views', 'drop_views_consts', 'op_pairs', 'ops', 'share_ge6ops', 'unparsed']
print('| arm | ' + ' | '.join(hdr) + ' |')
for a in ARMS: print(f'| {a} | ' + ' | '.join(str(out[a][h]) for h in hdr) + ' |')
for a in ARMS: print(a, 'ops-per-kernel histogram (6 = 6+):', out[a]['ops_hist'])
json.dump(out, open('k2norm.json', 'w'), indent=1)
bads = [n for n in K['B'] if parse(n)[1] is None][:8]; print('unparsed sample B:', bads)
