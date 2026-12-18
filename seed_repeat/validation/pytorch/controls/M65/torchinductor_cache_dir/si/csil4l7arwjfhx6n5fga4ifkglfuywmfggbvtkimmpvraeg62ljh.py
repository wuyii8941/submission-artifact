# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M65/torchinductor_cache_dir/y2/cy2znhhyufo2kdz5sfmt7732rcvg7ctosf24zsq7btk37lwfjykt.py
# Topologically Sorted Source Nodes: [combinations], Original ATen: [aten.arange, aten.view, aten.expand, aten.mul]
# Source node to ATen node mapping:
#   combinations => expand, expand_1, iota, le, view, view_1
# Graph fragment:
#   %iota : Tensor "i64[2][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %view : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%iota, [-1, 1]), kwargs = {})
#   %expand : Tensor "i64[2, 2][1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view, [2, 2]), kwargs = {})
#   %view_1 : Tensor "i64[1, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%iota, [1, -1]), kwargs = {})
#   %expand_1 : Tensor "i64[2, 2][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [2, 2]), kwargs = {})
#   %le : Tensor "b8[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%expand, %expand_1), kwargs = {})
#   return %le
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=os.path.join(cache_dir(), 'y2', 'cy2znhhyufo2kdz5sfmt7732rcvg7ctosf24zsq7btk37lwfjykt.py'),
    triton_meta={'signature': {'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_arange_expand_mul_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_expand_mul_view_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x0 = (xindex % 2)
    x2 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = (x0).to(tl.int64)
    tmp3 = (tmp2).to(tl.int64)
    tmp4 = tmp1 <= tmp3
    tl.store(out_ptr0 + (x2), tmp4, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M65/torchinductor_cache_dir/7h/c7hpnwxitb3wpi73sql7z33fsesm76ww4jyw4jox7srqfwdekdvm.py
# Topologically Sorted Source Nodes: [combinations], Original ATen: [aten.index]
# Source node to ATen node mapping:
#   combinations => index
# Graph fragment:
#   %nonzero_static : Tensor "i64[3, 2][1, 3]cuda:0" = PlaceHolder[target=nonzero_static]
#   %arg0_1 : Tensor "f32[2][1]cuda:0" = PlaceHolder[target=arg0_1]
#   %index : Tensor "f32[3, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg0_1, [%nonzero_static]), kwargs = {})
#   return %index
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=os.path.join(cache_dir(), '7h', 'c7hpnwxitb3wpi73sql7z33fsesm76ww4jyw4jox7srqfwdekdvm.py'),
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_index_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'asserts_need_real_inputs': True, 'tiling_scores': {'x': 36}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = (tl.full([XBLOCK], 2, tl.int32)).to(tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 2)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 2")
    tmp6 = tl.load(in_ptr1 + (tmp4), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x2), tmp6, xmask)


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
        arg0_1, = args
        args.clear()
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((2, 2), (2, 1), torch.bool)
            # Topologically Sorted Source Nodes: [combinations], Original ATen: [aten.arange, aten.view, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_arange_expand_mul_view_0.run(buf0, 4, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [combinations], Original ATen: [aten.arange, aten.view, aten.expand, aten.mul, aten.nonzero_static]
            buf1 = torch.ops.aten.nonzero_static.default(buf0, size=3)
            assert_tensor_metadata(buf1, (3, 2), (1, 3), torch.int64, 'torch.ops.aten.nonzero_static.default')
            assert_alignment(buf1, 16, 'torch.ops.aten.nonzero_static.default')
            del buf0
            assert_size_stride(arg0_1, (2, ), (1, ), 'input')
            arg0_1 = copy_if_misaligned(arg0_1)
            buf2 = empty_strided_cuda((3, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [combinations], Original ATen: [aten.index]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_index_1.run(buf1, arg0_1, buf2, 6, stream=raw_stream0)
            del arg0_1
            del buf1
        return (buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
