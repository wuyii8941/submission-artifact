"""CPU controls for the two generated OATest inputs, 5835 and 7206."""
import json
import sys
from pathlib import Path

root = Path('/data1/tzh/tvm_latest')
sys.path[:0] = [str(root/'python'), str(root/'3rdparty/tvm-tirx/python')]
sys.path.append('/data1/tzh/conda-envs/forkcert/lib/python3.11/site-packages')
from tvm import relax
from tvm.relax import script as R
from tvm_tirx.script import tirx as T


@T.ir_module
class Identity:
    @R.function
    def main(x: R.Tensor((2, 4), dtype="float32")) -> R.Tensor((2, 4), dtype="float32"):
        return x


def upper_bound(value):
    mod = Identity.clone()
    mod.update_func(mod.get_global_var('main'), mod['main'].with_attr('tir_var_upper_bound', {'n': value}))
    relax.transform.StaticPlanBlockMemory()(mod)
    return 'passed'


def matmul(rhs_k):
    bb = relax.BlockBuilder()
    z = relax.Var('z', R.Tensor((4, 2, 9, 8), 'float32'))
    x_1 = relax.Var('x_1', R.Tensor((4, 1, rhs_k, 8), 'float32'))
    return str(bb.normalize(relax.op.matmul(z, x_1)).ty)


def outcome(fn, v):
    try:
        return {'outcome': 'ok', 'result': fn(v)}
    except Exception as e:
        return {'outcome': 'error', 'diagnostic': f'{type(e).__name__}: {e}'}


out = {k: outcome(fn, val) for k, fn, val in (
    ('5835_original', upper_bound, [4]), ('5835_control', upper_bound, 4),
    ('7206_original', matmul, 9), ('7206_control', matmul, 8))}
print(json.dumps(out, indent=2), flush=True)

assert out['5835_original']['diagnostic'].startswith('TypeError: Cannot convert from type `Map[K, some value is ffi.Array]`')
assert out['7206_original']['diagnostic'].startswith('ValueError: Matmul requires the reduction length of the operands to be equal.')
assert out['5835_control']['outcome'] == out['7206_control']['outcome'] == 'ok'
