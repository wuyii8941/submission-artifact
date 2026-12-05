"""Condition layer over unmodified upstream TorchFuzz.

TorchFuzz decides which operators are composed and keeps the program legal.
This module decides the *concrete conditions* those operators run under:
dimension sizes (including sizes far outside TorchFuzz's 1..30 range), rank,
hardware-legal dtypes and the execution context.  Nothing here names an Inductor
threshold: sizes come from (a) TorchFuzz's own draw, (b) a generic log-scale
draw with 2^k +/- 1 jitter, or (c) a pool of switch points that the scheduler
learned online from observed kernel decisions.

Hook points (no TorchFuzz source edits):
  * tensor_fuzzer.fuzz_tensor_size / ops_fuzzer.fuzz_tensor_size: root shapes.
  * the module-level ``random`` of operator modules that draw hidden
    dimensions (reduction, matmul, linear): calls ``randint(a, b)`` whose
    (a, b) is one of the hidden-size draw signatures are routed to
    ``draw_dim``; every other call goes to the real ``random`` module.
"""
import math
import random as _random

# (lo, hi) signatures of TorchFuzz randint calls that draw a dimension size.
# Verified by grep over operators/*.py of the vendored snapshot:
# reduction.py:79,91,94,289,298,544,552 ; matrix_multiply.py:89,165,248,327,350,362 ;
# nn_functional.py:143 (linear in_features).
HIDDEN_SIZE_CALLS = {(1, 6), (2, 6), (1, 16), (8, 256)}
HIDDEN_SIZE_MODULES = ('torchfuzz.operators.reduction',
                       'torchfuzz.operators.matrix_multiply',
                       'torchfuzz.operators.nn_functional')


class ConditionState:
    """Per-program condition sampler; deterministic given (seed, params)."""

    def __init__(self, seed, params):
        self.rng = _random.Random((seed ^ 0x5EED5EED) + 1000003 * int(params.get('cond_salt', 0)))
        self.p_native = params.get('p_native', 0.45)
        self.p_log = params.get('p_log', 0.35)
        self.pool = list(params.get('pool', ()))
        self.max_rank = params.get('max_rank', 4)
        self.max_log2 = params.get('max_log2', 14)
        self.max_numel = params.get('max_numel', 1 << 22)
        self.large_product = 1
        self.draws = []  # (origin, kind, value) for provenance
        # {draw index: value}: replace one draw while consuming the identical
        # random stream, so every other condition of the program is unchanged.
        self.overrides = {int(k): int(v) for k, v in (params.get('overrides') or {}).items()}

    def draw_dim(self, native, origin):
        u = self.rng.random()
        value = None
        if u < self.p_native or (u >= self.p_native + self.p_log and not self.pool):
            value, kind = native(), 'native'
        elif u < self.p_native + self.p_log:
            k = self.rng.uniform(1.0, self.max_log2)
            if self.rng.random() < 0.5:
                value = (1 << int(round(k))) + self.rng.choice((-1, 0, 1))
            else:
                value = int(2 ** k)
            kind = 'log'
        else:
            value = self.rng.choice(self.pool) + self.rng.choice((-1, 0, 0, 1))
            kind = 'pool'
        value = max(1, int(value))
        idx = len(self.draws)
        if idx in self.overrides:
            value, kind = self.overrides[idx], 'override'
        if value > 32:
            # Keep the product of large draws in one program bounded so the
            # whole graph stays within the memory budget.
            if self.large_product * value > self.max_numel and kind != 'override':
                value, kind = native(), 'native_capped'
            else:
                self.large_product *= value
        self.draws.append((origin, kind, value))
        return value


_STATE = None


def current():
    return _STATE


class _SizeRandom:
    """Stand-in for the ``random`` module inside hidden-size operator modules."""

    def randint(self, a, b):
        if _STATE is not None and (a, b) in HIDDEN_SIZE_CALLS:
            return max(a, _STATE.draw_dim(lambda: _random.randint(a, b), f'hidden{a}_{b}'))
        return _random.randint(a, b)

    def __getattr__(self, name):
        return getattr(_random, name)


def _fuzz_tensor_size(max_dims=3, max_size_per_dim=30):
    if _STATE is None:
        return _ORIG_FUZZ_TENSOR_SIZE(max_dims, max_size_per_dim)
    ndims = _random.randint(0, max(max_dims, _STATE.max_rank))
    if ndims == 0:
        return ()

    def native():
        r = _random.random()
        if r < 0.05:
            return 0
        if r < 0.2:
            return 1
        return _random.randint(2, max_size_per_dim)

    sizes = []
    for _ in range(ndims):
        v = _STATE.draw_dim(native, 'root')
        sizes.append(0 if v == 0 else v)
    return tuple(sizes)


_ORIG_FUZZ_TENSOR_SIZE = None
_INSTALLED = False


def install():
    global _ORIG_FUZZ_TENSOR_SIZE, _INSTALLED
    if _INSTALLED:
        return
    import importlib
    from torchfuzz import tensor_fuzzer, ops_fuzzer
    _ORIG_FUZZ_TENSOR_SIZE = tensor_fuzzer.fuzz_tensor_size
    tensor_fuzzer.fuzz_tensor_size = _fuzz_tensor_size
    ops_fuzzer.fuzz_tensor_size = _fuzz_tensor_size
    proxy = _SizeRandom()
    for name in HIDDEN_SIZE_MODULES:
        mod = importlib.import_module(name)
        assert getattr(mod, 'random') is _random, name
        mod.random = proxy
    _INSTALLED = True


class active:
    """Context manager binding a ConditionState for one generation."""

    def __init__(self, state):
        self.state = state

    def __enter__(self):
        global _STATE
        _STATE = self.state
        return self.state

    def __exit__(self, *exc):
        global _STATE
        _STATE = None
        return False


def hardware_dtypes(torch):
    """TorchFuzz's dtype set minus dtypes the current GPU cannot compile."""
    dtypes = [torch.float32, torch.float64, torch.float16, torch.bfloat16,
              torch.int8, torch.int16, torch.int32, torch.int64, torch.bool]
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 0):
        dtypes.remove(torch.bfloat16)  # Inductor refuses BF16 below sm80
    return dtypes


def spec_numel(spec):
    size = getattr(spec, 'size', None)
    if size is None:
        return 1
    return math.prod(size) if size else 1


def spec_storage(spec):
    size, stride = getattr(spec, 'size', None), getattr(spec, 'stride', None)
    if not size:
        return 1
    return 1 + sum((s - 1) * abs(t) for s, t in zip(size, stride) if s > 1)
