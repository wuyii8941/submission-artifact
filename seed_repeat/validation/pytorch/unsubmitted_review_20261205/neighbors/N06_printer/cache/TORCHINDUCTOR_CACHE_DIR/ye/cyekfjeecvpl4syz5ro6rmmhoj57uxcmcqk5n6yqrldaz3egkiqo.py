# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/unsubmitted_review_20261205/neighbors/N06_printer/cache/TORCHINDUCTOR_CACHE_DIR/jk/cjknjb7tjgq5hasfk5cskai5bq6lpapxwug6obgnh2q2sejquprm.py
# Topologically Sorted Source Nodes: [d, div, fmod], Original ATen: [aten.new_full, aten.div, aten.fmod]
# Source node to ATen node mapping:
#   d => full_default
#   div => div
#   fmod => fmod
# Graph fragment:
#   %full_default : Tensor "i8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -16), kwargs = {dtype: torch.int8, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div : Tensor "i8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor_mode](args = (%arg2_1, %full_default), kwargs = {rounding_mode: floor})
#   %fmod : Tensor "i8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%div, 6), kwargs = {})
#   return %fmod
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=os.path.join(cache_dir(), 'jk', 'cjknjb7tjgq5hasfk5cskai5bq6lpapxwug6obgnh2q2sejquprm.py'),
    triton_meta={'signature': {'out_ptr0': '*i8', 'ks0': 'i64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_div_fmod_new_full_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_fmod_new_full_0(out_ptr0, ks0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = (((ks0 // (-16)) % 6)).to(tl.int8)
    tmp1 = (tmp0).to(tl.int8)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32)), tmp1, None)


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        s28 = arg0_1
        s71 = arg2_1
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((), (), torch.int8)
            # Topologically Sorted Source Nodes: [d, div, fmod], Original ATen: [aten.new_full, aten.div, aten.fmod]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_fmod_new_full_0.run(buf0, s71, 1, stream=raw_stream0)
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = 3
    arg1_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.int8)
    arg2_1 = 9
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
