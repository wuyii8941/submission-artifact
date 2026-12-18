# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M59/torchinductor_cache_dir/gi/cgi7yl3vnfeq5je5tjvhq3gmph3fju57aslgwy7xr5ryeszmrnvn.py
# Topologically Sorted Source Nodes: [mean, s, reshape, zeros, cat], Original ATen: [aten.mean, aten.sub, aten.view, aten.zeros, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   mean => mean
#   reshape => view
#   s => sub
#   zeros => full_default
# Graph fragment:
#   %arg0_1 : Tensor "f32[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %buf0 : Tensor "f32[2, 1][1, 2]cuda:0" = PlaceHolder[target=buf0]
#   %mean : Tensor "f32[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg0_1, [-1], True), kwargs = {})
#   %sub : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %mean), kwargs = {})
#   %view : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sub, [1, -1]), kwargs = {})
#   %full_default : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 64], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view, %full_default], 1), kwargs = {})
#   return %buf0,%buf2
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=os.path.join(cache_dir(), 'gi', 'cgi7yl3vnfeq5je5tjvhq3gmph3fju57aslgwy7xr5ryeszmrnvn.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_per_fused_cat_mean_sub_view_zeros_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 4, 'r0_': 768}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cat_mean_sub_view_zeros_0(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2
    r0_numel = 32
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 32.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tmp7 = tmp0 - tmp6
    tl.store(out_ptr1 + (r0_1 + 32*x0), tmp7, xmask)
    tl.store(out_ptr0 + (x0), tmp4, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M59/torchinductor_cache_dir/n2/cn2iwxmodmjux77hzs5nouecnk3puvx2bn2difk6stni6jr7mwla.py
# Topologically Sorted Source Nodes: [zeros], Original ATen: [aten.zeros]
# Source node to ATen node mapping:
#   zeros => full_default
# Graph fragment:
#   %full_default : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 64], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %full_default
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=os.path.join(cache_dir(), 'n2', 'cn2iwxmodmjux77hzs5nouecnk3puvx2bn2difk6stni6jr7mwla.py'),
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_zeros_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 512}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_zeros_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M59/torchinductor_cache_dir/f5/cf52l7utsf5kkm63gtq6m4zlognbgfryb5g6qyv2ab5pthjhxtvq.py
# Topologically Sorted Source Nodes: [mean, s, view_1, abs_1, a2, s2, getitem, view, a1, mul, reshape_2, cat_1], Original ATen: [aten.mean, aten.sub, aten.view, aten.abs, aten.amax, aten.slice, aten.sum, aten.mul, aten.cat]
# Source node to ATen node mapping:
#   a1 => sum_1
#   a2 => amax
#   abs_1 => abs_1
#   cat_1 => cat_1
#   getitem => slice_1
#   mean => mean
#   mul => mul
#   reshape_2 => view_4
#   s => sub
#   s2 => view_1
#   view => view_2
#   view_1 => view_3
# Graph fragment:
#   %arg0_1 : Tensor "f32[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %buf0 : Tensor "f32[2, 1][1, 2]cuda:0" = PlaceHolder[target=buf0]
#   %cat : Tensor "f32[1, 128][128, 1]cuda:0" = PlaceHolder[target=cat]
#   %amax : Tensor "f32[2, 2][2, 1]cuda:0" = PlaceHolder[target=amax]
#   %sum_1 : Tensor "f32[2, 2][2, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %mean : Tensor "f32[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%arg0_1, [-1], True), kwargs = {})
#   %sub : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %mean), kwargs = {})
#   %view_3 : Tensor "f32[2, 2, 16][32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sub, [2, 2, 16]), kwargs = {})
#   %abs_1 : Tensor "f32[2, 2, 16][32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_3,), kwargs = {})
#   %amax : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%abs_1, [-1]), kwargs = {})
#   %view_1 : Tensor "f32[4, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [4, 32]), kwargs = {})
#   %slice_1 : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_1, 0, 0, 2), kwargs = {})
#   %view_2 : Tensor "f32[2, 2, 16][32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [2, 2, 16]), kwargs = {})
#   %sum_1 : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_2, [-1]), kwargs = {})
#   %mul : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, %sum_1), kwargs = {})
#   %view_4 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul, [1, -1]), kwargs = {})
#   %cat_1 : Tensor "f32[1, 11][11, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_4, %arg1_1], 1), kwargs = {})
#   return %amax,%sum_1,%buf6
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=os.path.join(cache_dir(), 'f5', 'cf52l7utsf5kkm63gtq6m4zlognbgfryb5g6qyv2ab5pthjhxtvq.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_per_fused_abs_amax_cat_mean_mul_slice_sub_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 16, 'r0_': 512}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_abs_amax_cat_mean_mul_slice_sub_sum_view_2(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
    r0_numel = 16
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x3 = xindex
    x1 = xindex // 2
    tmp0 = tl.load(in_ptr0 + (r0_2 + 16*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (r0_2 + 16*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.full([1, 1], 32.0, tl.float32)
    tmp3 = (tmp1 / tmp2)
    tmp4 = tmp0 - tmp3
    tmp5 = tl_math.abs(tmp4)
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, float("-inf"))
    tmp9 = triton_helpers.max2(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, 0)
    tmp14 = tl.sum(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp9 * tmp14
    tl.store(out_ptr2 + (x3), tmp15, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M59/torchinductor_cache_dir/gt/cgtmczxp4dqnx4ibc3o64tdvt46hdwxe5krrsd4azlklti24iggs.py
# Topologically Sorted Source Nodes: [mul, reshape_2, cat_1], Original ATen: [aten.mul, aten.view, aten.cat]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   mul => mul
#   reshape_2 => view_4
# Graph fragment:
#   %arg1_1 : Tensor "f32[1, 7][7, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %mul : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%amax, %sum_1), kwargs = {})
#   %view_4 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul, [1, -1]), kwargs = {})
#   %cat_1 : Tensor "f32[1, 11][11, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_4, %arg1_1], 1), kwargs = {})
#   return %buf7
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
    filename=os.path.join(cache_dir(), 'gt', 'cgtmczxp4dqnx4ibc3o64tdvt46hdwxe5krrsd4azlklti24iggs.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_cat_mul_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 73}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.store(out_ptr0 + (x0), tmp0, xmask)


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
        assert_size_stride(arg0_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((2, 1), (1, 2), torch.float32)
            buf4 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            buf2 = reinterpret_tensor(buf4, (1, 64), (128, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [mean, s, reshape, zeros, cat], Original ATen: [aten.mean, aten.sub, aten.view, aten.zeros, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cat_mean_sub_view_zeros_0.run(arg0_1, buf0, buf2, 2, 32, stream=raw_stream0)
            buf3 = reinterpret_tensor(buf4, (1, 64), (128, 1), 64)  # alias
            # Topologically Sorted Source Nodes: [zeros], Original ATen: [aten.zeros]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_zeros_1.run(buf3, 64, stream=raw_stream0)
            buf8 = empty_strided_cuda((1, 11), (11, 1), torch.float32)
            buf6 = reinterpret_tensor(buf8, (1, 4), (11, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [mean, s, view_1, abs_1, a2, s2, getitem, view, a1, mul, reshape_2, cat_1], Original ATen: [aten.mean, aten.sub, aten.view, aten.abs, aten.amax, aten.slice, aten.sum, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_abs_amax_cat_mean_mul_slice_sub_sum_view_2.run(arg0_1, buf0, buf4, buf6, 4, 16, stream=raw_stream0)
            del arg0_1
            del buf0
            del buf2
            del buf3
            del buf4
            assert_size_stride(arg1_1, (1, 7), (7, 1), 'input')
            arg1_1 = copy_if_misaligned(arg1_1)
            buf7 = reinterpret_tensor(buf8, (1, 7), (11, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [mul, reshape_2, cat_1], Original ATen: [aten.mul, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_view_3.run(arg1_1, buf7, 7, stream=raw_stream0)
            del arg1_1
        return (buf8, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 7), (7, 1), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
