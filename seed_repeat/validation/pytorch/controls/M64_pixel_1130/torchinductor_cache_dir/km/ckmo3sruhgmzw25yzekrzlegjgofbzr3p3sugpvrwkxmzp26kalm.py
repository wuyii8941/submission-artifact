# AOT ID: ['1_inference']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M64_pixel_1130/torchinductor_cache_dir/ig/cigs7pz2ka7zo3dohrnesvaqqn2c255chtgwewsds3m2mzgr7f7r.py
# Topologically Sorted Source Nodes: [interpolate], Original ATen: [aten.arange, aten._to_copy, aten.add, aten.mul, aten.sub, aten.clamp, aten._unsafe_index]
# Source node to ATen node mapping:
#   interpolate => _unsafe_index, _unsafe_index_1, add, add_1, add_2, clamp_max, clamp_max_1, clamp_min, clamp_min_1, convert_element_type, convert_element_type_1, iota, mul, mul_1, sub, sub_2, sub_3
# Graph fragment:
#   %arg1_1 : Tensor "f64[1, 1, s53][s53, s53, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %iota : Tensor "i64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (67,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %convert_element_type : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota, torch.float64), kwargs = {})
#   %add : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, 0.5), kwargs = {})
#   %mul : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add, %truediv), kwargs = {})
#   %sub : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul, 0.5), kwargs = {})
#   %clamp_min : Tensor "f64[67][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub, 0.0), kwargs = {})
#   %convert_element_type_1 : Tensor "i64[67][1]cuda:0"[num_users=3] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_min, torch.int64), kwargs = {})
#   %add_1 : Tensor "i64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_1, 1), kwargs = {})
#   %clamp_max : Tensor "i64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_1, %sub_1), kwargs = {})
#   %_unsafe_index_1 : Tensor "f64[1, 1, 67][67, 67, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%arg1_1, [None, None, %clamp_max]), kwargs = {})
#   %_unsafe_index : Tensor "f64[1, 1, 67][67, 67, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%arg1_1, [None, None, %convert_element_type_1]), kwargs = {})
#   %sub_3 : Tensor "f64[1, 1, 67][67, 67, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%_unsafe_index_1, %_unsafe_index), kwargs = {})
#   %sub_2 : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_min, %convert_element_type_1), kwargs = {})
#   %clamp_min_1 : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_2, 0.0), kwargs = {})
#   %clamp_max_1 : Tensor "f64[67][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 1.0), kwargs = {})
#   %mul_1 : Tensor "f64[1, 1, 67][67, 67, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %clamp_max_1), kwargs = {})
#   %add_2 : Tensor "f64[1, 1, 67][67, 67, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%_unsafe_index, %mul_1), kwargs = {})
#   return %add_2
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=os.path.join(cache_dir(), 'ig', 'cigs7pz2ka7zo3dohrnesvaqqn2c255chtgwewsds3m2mzgr7f7r.py'),
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'ks0': 'i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_mul_sub_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1072}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_mul_sub_0(in_ptr0, out_ptr0, ks0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 67
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (x0).to(tl.float64)
    tmp1 = tl.full([1], 0.5, tl.float64)
    tmp2 = tmp0 + tmp1
    tmp3 = (ks0 / 67).to(tl.float64)
    tmp4 = tmp2 * tmp3
    tmp5 = tmp4 - tmp1
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.maximum(tmp5, tmp6, tl.PropagateNan.ALL)
    tmp8 = tmp7.to(tl.int32)
    tmp9 = tl.load(in_ptr0 + (tmp8), xmask, eviction_policy='evict_last')
    tmp10 = tl.full([1], 1, tl.int64)
    tmp11 = tmp8 + tmp10
    tmp12 = ((-1) + ks0).to(tl.int32)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp14 = tl.load(in_ptr0 + (tmp13), xmask, eviction_policy='evict_last')
    tmp15 = tmp14 - tmp9
    tmp16 = (tmp0).to(tl.float64)
    tmp17 = tmp16 + tmp1
    tmp18 = (tmp3).to(tl.float64)
    tmp19 = tmp17 * tmp18
    tmp20 = tmp19 - tmp1
    tmp21 = tl.maximum(tmp20, tmp6, tl.PropagateNan.ALL)
    tmp22 = tmp21.to(tl.int32)
    tmp23 = tmp22.to(tl.float64)
    tmp24 = tmp21 - tmp23
    tmp25 = tl.maximum(tmp24, tmp6, tl.PropagateNan.ALL)
    tmp26 = tl.full([1], 1.0, tl.float64)
    tmp27 = tl.minimum(tmp25, tmp26, tl.PropagateNan.ALL)
    tmp28 = tmp15 * tmp27
    tmp29 = tmp9 + tmp28
    tl.store(out_ptr0 + (x0), tmp29, xmask)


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
        arg0_1, arg1_1 = args
        args.clear()
        s53 = arg0_1
        assert_size_stride(arg1_1, (1, 1, s53), (s53, s53, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((1, 1, 67), (67, 67, 1), torch.float64)
            # Topologically Sorted Source Nodes: [interpolate], Original ATen: [aten.arange, aten._to_copy, aten.add, aten.mul, aten.sub, aten.clamp, aten._unsafe_index]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_mul_sub_0.run(arg1_1, buf0, s53, 67, stream=raw_stream0)
            del arg1_1
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = 101
    arg1_1 = rand_strided((1, 1, 101), (101, 101, 1), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
