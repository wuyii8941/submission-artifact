"""OATest-Inductor (our port): FX/aten re-implementation of OATest ORT/splice_graph.py
(`combine_models_random`, dataflow level) and ORT/add_auxiliary_layer.py.

Graph representation (port of an ONNX ModelProto), a dict:
  inputs : list of {name, k:'t', shape, dtype, role: 'input'|'param'}  ('param' = ONNX initializer analogue)
  nodes  : list of {name, target (str, e.g. 'aten.add.Tensor' or 'getitem'), args, kwargs, outs:[{name,shape,dtype}|None]}
           args/kwargs are JSON trees where a var reference is {'$v': name}
  outputs: list of var names
Value info (shape/dtype of every var) is obtained by running the graph on meta tensors,
the analogue of onnx.shape_inference.infer_shapes.  Validation (analogue of
onnx.checker.check_model(full_check=True)) re-runs meta propagation on the combined graph.
"""
import copy, operator, random, string
import torch
from torch.fx import symbolic_trace  # noqa

random.seed(2024)  # as in the artifact's splice_graph.py

DT = {str(d).replace('torch.', ''): d for d in [torch.float32, torch.float16, torch.bfloat16, torch.float64,
      torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool,
      torch.complex64, torch.complex128, torch.complex32]}


def _get_random_id():
    return ''.join(random.choices(string.ascii_letters + string.digits, k=3))


# ---------------------------------------------------------------- graph <-> JSON
def _enc(a, names):
    if isinstance(a, torch.fx.Node):
        return {'$v': names[a]}
    if isinstance(a, (list, tuple)):
        return {'$l' if isinstance(a, list) else '$t': [_enc(x, names) for x in a]}
    if isinstance(a, dict):
        return {'$d': {k: _enc(v, names) for k, v in a.items()}}
    if isinstance(a, torch.dtype):
        return {'$dtype': str(a).replace('torch.', '')}
    if isinstance(a, torch.device):
        return {'$dev': 'cuda'}
    if isinstance(a, torch.layout):
        return {'$layout': str(a)}
    if isinstance(a, torch.memory_format):
        return {'$mf': str(a).replace('torch.', '')}
    if isinstance(a, float) and (a != a or a in (float('inf'), float('-inf'))):
        return {'$f': repr(a)}
    if isinstance(a, complex):
        return {'$c': [a.real, a.imag]}
    if a is None or isinstance(a, (bool, int, float, str)):
        return a
    raise TypeError(f'unsupported arg {type(a).__name__}')


def _dec(a, env):
    if isinstance(a, list):
        return [_dec(x, env) for x in a]
    if isinstance(a, dict):
        if '$v' in a:
            return env[a['$v']]
        if '$l' in a:
            return [_dec(x, env) for x in a['$l']]
        if '$t' in a:
            return tuple(_dec(x, env) for x in a['$t'])
        if '$d' in a:
            return {k: _dec(v, env) for k, v in a['$d'].items()}
        if '$dtype' in a:
            return DT[a['$dtype']]
        if '$dev' in a:
            return env.get('__device__', torch.device('cuda'))
        if '$layout' in a:
            return getattr(torch, a['$layout'].replace('torch.', ''))
        if '$mf' in a:
            return getattr(torch, a['$mf'])
        if '$f' in a:
            return float(a['$f'])
        if '$c' in a:
            return complex(*a['$c'])
    return a


def _vars_in(a):
    if isinstance(a, dict):
        if '$v' in a:
            return [a['$v']]
        out = []
        for v in a.values():
            out += _vars_in(v)
        return out
    if isinstance(a, list):
        out = []
        for v in a:
            out += _vars_in(v)
        return out
    return []


def _subst(a, m):
    if isinstance(a, dict):
        if '$v' in a:
            return {'$v': m.get(a['$v'], a['$v'])}
        return {k: _subst(v, m) for k, v in a.items()}
    if isinstance(a, list):
        return [_subst(v, m) for v in a]
    return a


def target_of(s):
    if s == 'getitem':
        return operator.getitem
    if s.startswith('aten.'):
        _, op, ov = s.split('.')
        return getattr(getattr(torch.ops.aten, op), ov)
    raise ValueError(s)


def from_code(code, inputs, prefix):
    """aten FX python code (gm.code) + input specs -> graph dict. Rejects graphs with get_attr constants
    that cannot be represented (handled by caller: such donors carry module constants)."""
    ns = {'torch': torch, 'inf': float('inf'), 'nan': float('nan'), 'device': torch.device}
    exec(code, ns)
    fwd = ns['forward']
    import inspect
    params = list(inspect.signature(fwd).parameters)[1:]
    M = type('M', (torch.nn.Module,), {'forward': fwd})
    m = M()
    gm = torch.fx.symbolic_trace(m, concrete_args=None)
    names = {}
    out = {'inputs': [], 'nodes': [], 'outputs': []}
    phs = [n for n in gm.graph.nodes if n.op == 'placeholder']
    assert len(phs) == len(inputs), (len(phs), len(inputs))
    for n, s in zip(phs, inputs):
        names[n] = f'{prefix}{n.name}'
        out['inputs'].append({'name': names[n], 'k': 't', 'shape': list(s['shape']), 'dtype': s['dtype'],
                              'role': s.get('role', 'input')})
    for n in gm.graph.nodes:
        if n.op == 'call_function':
            t = 'getitem' if n.target is operator.getitem else 'aten.' + str(n.target).split('aten.')[-1] \
                if str(n.target).startswith('aten.') else str(n.target)
            if not (t == 'getitem' or t.startswith('aten.')):
                raise ValueError(f'non-aten target {n.target}')
            names[n] = f'{prefix}{n.name}'
            out['nodes'].append({'name': names[n], 'target': t, 'args': _enc(n.args, names),
                                 'kwargs': _enc(n.kwargs, names)})
        elif n.op == 'output':
            res = n.args[0]
            res = res if isinstance(res, (list, tuple)) else [res]
            out['outputs'] = [names[r] for r in res if isinstance(r, torch.fx.Node)]
        elif n.op == 'get_attr':
            raise ValueError('get_attr constant')
    for nd in out['nodes']:
        nd['args'] = nd['args']['$t'] if isinstance(nd['args'], dict) and '$t' in nd['args'] else nd['args']
        nd['kwargs'] = nd['kwargs']['$d'] if isinstance(nd['kwargs'], dict) and '$d' in nd['kwargs'] else nd['kwargs']
    return out


# ---------------------------------------------------------------- execution / shape inference
def run(g, tensors, device=None):
    """Evaluate the graph. tensors: dict input name -> tensor. Returns (env, outputs)."""
    env = dict(tensors)
    if device is not None:
        env['__device__'] = device
    for nd in g['nodes']:
        fn = target_of(nd['target'])
        a = [_dec(x, env) for x in nd['args']]
        kw = {k: _dec(v, env) for k, v in nd['kwargs'].items()}
        env[nd['name']] = fn(*a, **kw)
    return env, [env[o] for o in g['outputs']]


def infer(g):
    """meta-tensor shape inference; returns {var: (shape, dtype)} for tensor-valued vars. Raises if invalid."""
    meta = torch.device('meta')
    t = {i['name']: torch.empty(i['shape'], dtype=DT[i['dtype']], device=meta) for i in g['inputs']}
    env, outs = run(g, t, device=meta)
    vi = {}
    for k, v in env.items():
        if isinstance(v, torch.Tensor):
            vi[k] = (list(v.shape), str(v.dtype).replace('torch.', ''))
    for o in g['outputs']:
        if o not in vi:
            raise ValueError(f'output {o} is not a tensor')
    return vi


# ---------------------------------------------------------------- preprocess.rename_onnx_variables
def rename_vars(seed, donor):
    seed_names = {i['name'] for i in seed['inputs']} | {n['name'] for n in seed['nodes']}
    m = {}

    def uniq(name):
        if name not in seed_names:
            return name
        idx = 1
        while f'{name}_{idx}' in seed_names:
            idx += 1
        return f'{name}_{idx}'
    d = copy.deepcopy(donor)
    for i in d['inputs']:
        i['name'] = m.setdefault(i['name'], uniq(i['name']))
    for n in d['nodes']:
        n['args'] = _subst(n['args'], m)
        n['kwargs'] = _subst(n['kwargs'], m)
        n['name'] = m.setdefault(n['name'], uniq(n['name']))
    d['outputs'] = [m.get(o, o) for o in d['outputs']]
    return d


# ---------------------------------------------------------------- add_auxiliary_layer
def create_retype_layer(var, target_dtype):
    out = f'{var}_{_get_random_id()}'
    return {'name': out, 'target': 'aten._to_copy.default', 'args': [{'$v': var}],
            'kwargs': {'dtype': {'$dtype': target_dtype}}}, out


def _numel(s):
    n = 1
    for x in s:
        n *= x
    return n


def create_reshape_layer(var, in_shape, out_shape, dtype):
    # artifact: size 0 for rank-0 tensors. ONNX reductions keep dims so rank-0 vars are rare there; aten reductions
    # return 0-d tensors, and Flatten of a 0-d tensor has 1 element, so the port uses numel([]) = 1 (logged deviation).
    # FAITHFUL variant: artifact rule restored verbatim (ORT/add_auxiliary_layer.py:30-31): rank-0 -> size 0.
    in_size = 0 if (not len(in_shape)) or 0 in in_shape else _numel(in_shape)
    out_size = 0 if (not len(out_shape)) or 0 in in_shape else _numel(out_shape)  # sic (artifact checks in_shape)
    rid = _get_random_id()
    nodes = []
    flat = f'{var}_flattened_{rid}'
    flatten = {'name': flat, 'target': 'aten.reshape.default', 'args': [{'$v': var}, [1, -1]], 'kwargs': {}}  # Flatten(axis=0)
    if in_size == out_size:
        src = var
        flatten = None
    elif in_size < out_size:
        pad = f'const_pad_val_{rid}'
        nodes_pad = {'name': pad, 'target': 'aten.zeros.default', 'args': [[1, int(out_size - in_size)]],
                     'kwargs': {'dtype': {'$dtype': dtype}, 'device': {'$dev': 'cuda'}}}
        src = f'{var}_{rid}'
        padn = [nodes_pad, {'name': src, 'target': 'aten.cat.default',
                            'args': [[{'$v': flat}, {'$v': pad}], 1], 'kwargs': {}}]
    else:
        src = f'{var}_{rid}'
        padn = [{'name': src, 'target': 'aten.slice.Tensor', 'args': [{'$v': flat}, 1, 0, int(out_size)], 'kwargs': {}}]
    out = f'{src}_reshaped{rid}'
    reshape = {'name': out, 'target': 'aten.reshape.default', 'args': [{'$v': src}, list(out_shape)], 'kwargs': {}}
    if flatten is not None:
        nodes = [flatten] + padn + [reshape]
    else:
        nodes = [reshape]
    return nodes, out


# ---------------------------------------------------------------- splice_graph
def random_insert_position(seed):
    return random.randint(0, len(seed['nodes']))


def collect_contexts_vars(seed, vi, insert_point):
    pre, fol = [], []
    for i in seed['inputs']:
        if i.get('role') == 'input' and vi.get(i['name'], ([],))[0]:
            pre.append(i['name'])
    for idx, n in enumerate(seed['nodes']):
        if idx < insert_point:
            if n['name'] in vi and vi[n['name']][0]:
                pre.append(n['name'])
        elif idx == insert_point:
            continue
        else:
            for v in _vars_in(n['args']) + _vars_in(n['kwargs']):
                if v in vi and vi[v][0]:
                    fol.append(v)
    for o in seed['outputs']:
        if o in vi and vi[o][0]:
            fol.append(o)
    return [pre, fol]


def choose_var_from_context(ctx, vi, target):
    shape, dtype = target
    for v in ctx:
        if vi[v][0] == shape and vi[v][1] == dtype:
            return v
    if len(ctx):
        return random.choice(ctx)
    return None


def insert_donor_into_seed(seed, donor, insert_position):
    svi, dvi = infer(seed), infer(donor)
    ctx = collect_contexts_vars(seed, svi, insert_position)
    seed = copy.deepcopy(seed)
    new_nodes = []
    undefined = {i['name']: i for i in donor['inputs'] if i.get('role', 'input') == 'input'}
    params = [i for i in donor['inputs'] if i.get('role') == 'param']
    all_pre_undef = 0
    bound = {}  # donor input -> connected seed var (ONNX version rewires per node; inputs are shared here)
    for node in donor['nodes']:
        used = [v for v in _vars_in(node['args']) + _vars_in(node['kwargs']) if v in undefined]
        all_pre_undef += len(set(used))
        m = {}
        for old in dict.fromkeys(used):
            if len(ctx[0]) == 0:  # no preceding context: donor input becomes a graph input
                if old not in [i['name'] for i in seed['inputs']]:
                    seed['inputs'].append(dict(undefined[old]))
                continue
            if old in bound:
                m[old] = bound[old]
                continue
            dshape, ddt = list(undefined[old]['shape']), undefined[old]['dtype']
            cv = choose_var_from_context(ctx[0], svi, (dshape, ddt))
            if cv is None:
                return None
            name, (cshape, cdt) = cv, svi[cv]
            if cdt != ddt:
                aux, name = create_retype_layer(name, ddt)
                new_nodes.append(aux)
            if cshape != dshape:
                aux_nodes, name = create_reshape_layer(name, cshape, dshape, ddt)
                new_nodes.extend(aux_nodes)
            m[old] = bound[old] = name
        nn = copy.deepcopy(node)
        nn['args'] = _subst(nn['args'], m)
        nn['kwargs'] = _subst(nn['kwargs'], m)
        new_nodes.append(nn)
    for p in params:
        seed['inputs'].append(dict(p))  # initializers are merged into the seed
    # following context
    following = {}
    extra_outputs = []
    tail_aux = []
    for dout in donor['outputs']:
        if dout not in dvi:
            continue
        dshape, ddt = dvi[dout]
        if len(ctx[1]) == 0:
            extra_outputs.append(dout)
        fv = choose_var_from_context(ctx[1], svi, (dshape, ddt))
        if fv is None:
            return None
        if fv in seed['outputs']:
            extra_outputs.append(dout)
            if all_pre_undef == 0:
                return 'BARE_DONOR'  # FAITHFUL: artifact returns (and tests) the bare donor model here
        else:
            name = dout
            cshape, cdt = svi[fv]
            if ddt != cdt:
                aux, name = create_retype_layer(name, cdt)
                tail_aux.append(aux)
            if dshape != cshape:
                aux_nodes, name = create_reshape_layer(name, dshape, cshape, cdt)
                tail_aux.extend(aux_nodes)
            following.setdefault(fv, []).append(name)
    pos = insert_position
    seed['nodes'][pos:pos] = new_nodes + tail_aux
    after = pos + len(new_nodes) + len(tail_aux)
    for idx in range(after, len(seed['nodes'])):
        nd = seed['nodes'][idx]
        hit = [v for v in _vars_in(nd['args']) + _vars_in(nd['kwargs']) if v in following]
        if hit:
            m = {v: random.choice(following[v]) for v in dict.fromkeys(hit)}
            nd['args'] = _subst(nd['args'], m)
            nd['kwargs'] = _subst(nd['kwargs'], m)
    for o in extra_outputs:
        if o not in seed['outputs']:
            seed['outputs'].append(o)
    return seed


def prune(g):
    """drop dead nodes/inputs (ONNX graphs keep them; FX/Inductor would DCE anyway, this keeps programs small)"""
    live = set(g['outputs'])
    keep = []
    for nd in reversed(g['nodes']):
        if nd['name'] in live:
            keep.append(nd)
            live |= set(_vars_in(nd['args']) + _vars_in(nd['kwargs']))
    g['nodes'] = keep[::-1]
    g['inputs'] = [i for i in g['inputs'] if i['name'] in live]
    return g


def combine_models_random(seed, donor):
    donor = rename_vars(seed, donor)
    pos = random_insert_position(seed)
    g = insert_donor_into_seed(seed, donor, pos)
    if g is None:
        return None
    if isinstance(g, str):
        g = copy.deepcopy(donor)
    g = prune(g)
    try:
        infer(g)  # analogue of check_model(full_check=True)
    except Exception as e:
        raise AssertionError(f'[Invalid Model]: {type(e).__name__}: {str(e)[:200]}')
    return g


def synthesize(seed, donor):
    """synthesis_mode.synthesize: None = splice impossible, False = invalid test, else graph"""
    try:
        return combine_models_random(seed, donor)
    except Exception as e:
        synthesize.last_error = f'{type(e).__name__}: {str(e)[:240]}'
        return False
