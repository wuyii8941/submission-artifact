"""Program generation: unmodified TorchFuzz composition + tfk condition layer."""
import hashlib
import os
import random
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / 'vendor'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
os.environ.setdefault('TORCHFUZZ_DEVICE_MODULE', 'torchfuzz.cuda')

import torch  # noqa: E402
from torchfuzz import codegen  # noqa: E402
from torchfuzz.checks import Check  # noqa: E402
from torchfuzz.ops_fuzzer import fuzz_operation_graph, fuzz_spec  # noqa: E402
from torchfuzz.operators import list_operators  # noqa: E402
from torchfuzz.tensor_fuzzer import TensorSpec  # noqa: E402

from . import conditions  # noqa: E402

TEMPLATE = 'tfk'
# Operators whose eager and compiled results legitimately differ (RNG).
EXCLUDED_OPS = {'torch.nn.functional.dropout'}


def vendor_digest():
    h = hashlib.sha256()
    for p in sorted((VENDOR / 'torchfuzz').rglob('*.py')):
        h.update(str(p.relative_to(VENDOR)).encode() + b'\0' + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def full_op_pool():
    names = {op.torch_op_name for op in list_operators().values() if op.torch_op_name}
    return sorted(names - EXCLUDED_OPS)


class ArgsOnlyCheck(Check):
    def codegen(self, args_tuple):
        return [f'args = {args_tuple}']


class TfkTemplate(codegen.FuzzTemplate):
    OPS = None
    DTYPES = None

    def __init__(self):
        super().__init__(supported_ops=list(TfkTemplate.OPS), check=ArgsOnlyCheck())

    def supported_dtypes(self):
        # TorchFuzz draws uniformly from this list; repeating entries encodes the same
        # declared float-weighted prior used for OpInfo programs.
        weight = {torch.float32: 4, torch.float16: 2, torch.float64: 2, torch.bfloat16: 1}
        return [d for d in TfkTemplate.DTYPES for _ in range(weight.get(d, 1))]

    def spec_distribution(self):
        return {'tensor_prob': 1.0, 'scalar_prob': 0.0, 'allow_tensors': True, 'allow_scalars': False}

    def imports_codegen(self):
        return ['import torch']

    def flags_codegen(self):
        return ["torch.set_default_device('cuda')",
                'torch._dynamo.config.capture_scalar_outputs = True']


class ProducerTemplate(TfkTemplate):
    def return_codegen(self, final_var_name):
        return [f'    return {final_var_name}', '']


_READY = False


def torchfuzz_default_pool():
    from torchfuzz.cuda._codegen import DefaultFuzzTemplate
    return sorted(set(DefaultFuzzTemplate().supported_ops) - EXCLUDED_OPS)


def setup(op_pool=None):
    global _READY
    if _READY:
        return
    codegen.initialize_codegen()
    conditions.install()
    pool = op_pool or os.environ.get('TFK_OP_POOL', 'full')
    if pool.startswith('list:'):
        TfkTemplate.OPS = sorted(set(pool[5:].split(',')))
    else:
        TfkTemplate.OPS = {'full': full_op_pool, 'torchfuzz_default': torchfuzz_default_pool}[pool]()
    TfkTemplate.DTYPES = conditions.hardware_dtypes(torch)
    codegen._TEMPLATE_REGISTRY[TEMPLATE] = TfkTemplate
    codegen._TEMPLATE_REGISTRY['tfk_producer'] = ProducerTemplate
    _READY = True


def _program_parts(graph, seed, template, prefix):
    import re
    text = codegen.convert_graph_to_python_code(graph, seed=seed, template=template)
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('def fuzzed_program('))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('    return '))
    sig = lines[start][len('def fuzzed_program('):-2]
    params_ = [p.strip() for p in sig.split(',') if p.strip() and p.strip() != 'sentinel']
    out_var = lines[end].split('return', 1)[1].strip()
    body = lines[start + 1:end]
    arg_lines = [l for l in lines[end + 1:] if re.match(r'^arg_\d+ = ', l)]

    def ren(t):
        t = re.sub(r'\barg_(\d+)\b', prefix + r'arg_\1', t)
        return re.sub(r'\bvar_node_(\w+)', prefix + r'var_node_\1', t)
    specs = {}
    for l in arg_lines:
        m = re.match(r'^(arg_\d+) = torch\.as_strided\(.*?\.to\((torch\.\w+)\), (\([^)]*\)), ', l) or \
            re.match(r'^(arg_\d+) = torch\.as_strided\(torch\.randint\(.*?\)\.to\((torch\.\w+)\), (\([^)]*\)), ', l)
        if m:
            specs[ren(m.group(1))] = (m.group(3), m.group(2))
    return ([ren(l) for l in body], [f'torch.manual_seed({seed})'] + [ren(l) for l in arg_lines],
            [ren(p) for p in params_], ren(out_var), specs)


def consumer(seed, params):
    """TorchFuzz program (random root spec) whose tensor argument will be fed by
    an adapted upstream value; returns parts plus the argument chosen."""
    state = conditions.ConditionState(seed, params)
    with conditions.active(state):
        random.seed(seed + 999)
        depth = random.randint(1, 4)
        random.seed(seed)
        torch.manual_seed(seed)
        target = fuzz_spec('tfk_producer')
        graph = fuzz_operation_graph(target, max_depth=depth, seed=seed, template='tfk_producer')
    ops, numel, storage = _graph_facts(graph)
    compute = [o for o in ops if o != 'constant']
    if not compute or max(numel, storage) > params.get('max_numel', 1 << 22):
        return None
    body, arg_lines, params_, out_var, specs = _program_parts(graph, seed, 'tfk_producer', 'c_')
    tensor_params = [p for p in params_ if p in specs]
    if not tensor_params:
        return None
    rng = random.Random(seed ^ 0xC0C0)
    fed = rng.choice(tensor_params)
    return body, arg_lines, params_, out_var, sorted(set(compute)), state.draws, specs, fed


def producer(size, dtype, seed, params):
    """TorchFuzz subgraph computing a tensor of exactly (size, contiguous, dtype)."""
    import re
    from torchfuzz.tensor_fuzzer import _compute_contiguous_strides
    spec = TensorSpec(size=tuple(size), stride=tuple(_compute_contiguous_strides(tuple(size))), dtype=dtype)
    state = conditions.ConditionState(seed, params)
    with conditions.active(state):
        random.seed(seed + 999)
        depth = random.randint(1, 3)
        random.seed(seed)
        torch.manual_seed(seed)
        graph = fuzz_operation_graph(spec, max_depth=depth, seed=seed, template='tfk_producer')
    ops, numel, storage = _graph_facts(graph)
    compute = [o for o in ops if o != 'constant']
    if not compute or max(numel, storage) > params.get('max_numel', 1 << 22):
        return None
    text = codegen.convert_graph_to_python_code(graph, seed=seed, template='tfk_producer')
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('def fuzzed_program('))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('    return '))
    sig = lines[start][len('def fuzzed_program('):-2]
    params_ = [p.strip() for p in sig.split(',') if p.strip() and p.strip() != 'sentinel']
    out_var = lines[end].split('return', 1)[1].strip()
    body = lines[start + 1:end]
    arg_lines = [l for l in lines[end + 1:] if re.match(r'^arg_\d+ = ', l)]
    if not params_:
        return None

    def ren(t):
        t = re.sub(r'\barg_(\d+)\b', r'p_arg_\1', t)
        return re.sub(r'\bvar_node_(\w+)', r'p_var_node_\1', t)
    return ([ren(l) for l in body], [f'torch.manual_seed({seed})'] + [ren(l) for l in arg_lines],
            [ren(p) for p in params_], ren(out_var), sorted(set(compute)), state.draws)


def _graph_facts(graph):
    ops, max_numel, max_storage = [], 0, 0
    for node in graph.nodes.values():
        if not (node.op_name == 'arg' or node.op_name.startswith('arg_')):
            ops.append(node.op_name)
        for spec in [node.output_spec, *node.input_specs]:
            if isinstance(spec, TensorSpec):
                max_numel = max(max_numel, conditions.spec_numel(spec))
                max_storage = max(max_storage, conditions.spec_storage(spec))
    return ops, max_numel, max_storage


def generate(seed, params):
    """Return (source, meta). Raises on generation failure.

    params['supported_ops'] (optional list) restricts the TorchFuzz operator set for
    this one program (intersected with the worker's pool); used by model-requested
    TorchFuzz batches."""
    setup()
    want = params.get('supported_ops')
    if want:
        keep = [o for o in TfkTemplate.OPS if o in set(want)]
        if not keep:
            raise RuntimeError('supported_ops matches nothing in pool')
        saved, TfkTemplate.OPS = TfkTemplate.OPS, keep
        try:
            return _generate(seed, params)
        finally:
            TfkTemplate.OPS = saved
    return _generate(seed, params)


def _generate(seed, params):
    src_rng = random.Random(seed ^ 0xA5A5)
    if src_rng.random() < params.get('p_opinfo', 0.0):
        from . import opinfo_src
        source, meta = opinfo_src.generate(
            seed, params, TfkTemplate.DTYPES,
            lambda size, dtype, s: producer(size, dtype, s, params),
            lambda s: next((c for c in (consumer(s + k, params) for k in range(4)) if c is not None), None))
        return source, meta
    meta = {'seed': seed, 'tries': []}
    for attempt in range(12):
        sub = seed if attempt == 0 else int.from_bytes(
            hashlib.sha256(f'{seed}/{attempt}'.encode()).digest()[:4], 'big')
        state = conditions.ConditionState(sub, params)
        with conditions.active(state):
            random.seed(sub + 999)
            max_depth = params.get('max_depth') or random.randint(2, 5)
            random.seed(sub)
            torch.manual_seed(sub)
            target = fuzz_spec(TEMPLATE)
            graph = fuzz_operation_graph(target, max_depth=max_depth, seed=sub, template=TEMPLATE)
        ops, numel, storage = _graph_facts(graph)
        meta['tries'].append({'sub_seed': sub, 'max_numel': numel, 'max_storage': storage})
        has_arg = any(n.op_name == 'arg' or n.op_name.startswith('arg_') for n in graph.nodes.values())
        compute = [o for o in ops if o != 'constant']
        meta['tries'][-1].update(has_arg=has_arg, compute_ops=len(compute))
        if max(numel, storage) > params.get('max_numel', 1 << 22):
            meta['tries'][-1]['reject'] = 'memory'
            continue  # over memory budget; redraw conditions
        if not has_arg or len(compute) < params.get('min_compute_ops', 2):
            meta['tries'][-1]['reject'] = 'trivial'
            continue  # input-independent or single-op program
        source = codegen.convert_graph_to_python_code(graph, seed=sub, template=TEMPLATE)
        meta.update(sub_seed=sub, max_depth=max_depth, ops=sorted(ops), n_nodes=len(graph.nodes),
                    root=str(target), max_numel=numel, max_storage=storage,
                    condition_draws=state.draws,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
        return source, meta
    raise RuntimeError('no admissible program after 12 redraws: '
                       + ','.join(t.get('reject', '?') for t in meta['tries']))
