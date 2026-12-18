# AOT ID: ['0_backward']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/xm/cxmzswomxncimsz2f5omrxgz5eweuoz3ne22mgaitpd46ezpbwdu.py
# Topologically Sorted Source Nodes: [select_6, neg, select_7, neg_1, add_4, add_5, sum_1, convolution_backward_1, sum_2], Original ATen: [aten.select, aten.neg, aten.add, aten.convolution_backward]
# Source node to ATen node mapping:
#   add_4 => add_4
#   add_5 => add_5
#   convolution_backward_1 => convolution_backward_1
#   neg => neg
#   neg_1 => neg_1
#   select_6 => select_6
#   select_7 => select_7
#   sum_1 => sum_1
#   sum_2 => sum_2
# Graph fragment:
#   %view_as_real_3 : Tensor "f32[1, 2, 2, 12, 2][96, 48, 24, 2, 1]cuda:0" = PlaceHolder[target=view_as_real_3]
#   %view_as_real_4 : Tensor "f32[1, 2, 2, 12, 2][96, 48, 24, 2, 1]cuda:0" = PlaceHolder[target=view_as_real_4]
#   %add_5 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0" = PlaceHolder[target=add_5]
#   %select_6 : Tensor "f32[1, 2, 2, 12][96, 48, 24, 2]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_3, 4, 0), kwargs = {})
#   %neg : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_6,), kwargs = {})
#   %select_7 : Tensor "f32[1, 2, 2, 12][96, 48, 24, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_4, 4, 0), kwargs = {})
#   %neg_1 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%select_7,), kwargs = {})
#   %add_4 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%neg, %neg_1), kwargs = {})
#   %add_5 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_6, %neg_1), kwargs = {})
#   %sum_1 : Tensor "f32[2][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%select_7, [0, 2, 3]), kwargs = {})
#   %convolution_backward_1 : [num_users=2] = call_function[target=torch.ops.aten.convolution_backward.default](args = (%add_4, %select_1, %select_3, [0], [3, 2], [2, 1], [4, 4], False, [0, 0], 2, [True, True, False]), kwargs = {})
#   %sum_2 : Tensor "f32[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_5, [0, 2, 3]), kwargs = {})
#   return %add_5,%buf9,%sum_1,%sum_2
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
    filename=os.path.join(cache_dir(), 'xm', 'cxmzswomxncimsz2f5omrxgz5eweuoz3ne22mgaitpd46ezpbwdu.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_per_fused_add_convolution_backward_neg_select_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 8, 'r0_': 768}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_backward_neg_select_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2
    r0_numel = 24
    R0_BLOCK: tl.constexpr = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (2*r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = -tmp1
    tmp3 = tmp0 + tmp2
    tmp4 = -tmp0
    tmp5 = tmp4 + tmp2
    tmp6 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (r0_1 + 24*x0), tmp3, r0_mask & xmask)
    tl.store(out_ptr1 + (r0_1 + 24*x0), tmp5, r0_mask & xmask)
    tl.store(out_ptr2 + (x0), tmp9, xmask)
    tl.store(out_ptr3 + (x0), tmp13, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/xk/cxkpkhy3l7lmyukhtfupiqcfgbwclym26ge3pplpavgber4byfhv.py
# Topologically Sorted Source Nodes: [add_10, full_default, add_11, view_as_complex], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
# Source node to ATen node mapping:
#   add_10 => add_10
#   add_11 => add_11
#   full_default => full_default
#   view_as_complex => view_as_complex
# Graph fragment:
#   %sum_1 : Tensor "f32[2][1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[2][1]cuda:0" = PlaceHolder[target=sum_2]
#   %add_10 : Tensor "f32[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_1, %sum_2), kwargs = {})
#   %full_default : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([2, 2], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_scatter_default : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default, %sum_1, 1, 1), kwargs = {})
#   %select_scatter_default_1 : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default, %add_10, 1, 0), kwargs = {})
#   %add_11 : Tensor "f32[2, 2][2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_scatter_default, %select_scatter_default_1), kwargs = {})
#   %view_as_complex : Tensor "c64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view_as_complex.default](args = (%add_11,), kwargs = {})
#   return %buf17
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
    filename=os.path.join(cache_dir(), 'xk', 'cxkpkhy3l7lmyukhtfupiqcfgbwclym26ge3pplpavgber4byfhv.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_select_backward_view_as_complex_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_select_backward_view_as_complex_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp3 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp4 = tl.full([1], 0.0, tl.float32)
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tmp6 = tl.full([1], 0, tl.int32)
    tmp7 = tmp0 == tmp6
    tmp9 = tmp3 + tmp8
    tmp10 = tl.where(tmp7, tmp9, tmp4)
    tmp11 = tmp5 + tmp10
    tl.store(out_ptr0 + (x2), tmp11, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/5x/c5xjpv7qd2ooqzgwskfaueesjxx3at6j5ee6m6bbfnt63rm4yfbs.py
# Topologically Sorted Source Nodes: [add_7, add_9, full_default_2, add_12, view_as_complex_1], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
# Source node to ATen node mapping:
#   add_12 => add_12
#   add_7 => add_7
#   add_9 => add_9
#   full_default_2 => full_default_2
#   view_as_complex_1 => view_as_complex_1
# Graph fragment:
#   %getitem_1 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %getitem_4 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0" = PlaceHolder[target=getitem_4]
#   %getitem_7 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0" = PlaceHolder[target=getitem_7]
#   %add_7 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_1, %getitem_4), kwargs = {})
#   %add_9 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_1, %getitem_7), kwargs = {})
#   %full_default_2 : Tensor "f32[2, 2, 3, 3, 2][36, 18, 6, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([2, 2, 3, 3, 2], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_scatter_default_2 : Tensor "f32[2, 2, 3, 3, 2][36, 18, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_2, %add_7, 4, 1), kwargs = {})
#   %select_scatter_default_3 : Tensor "f32[2, 2, 3, 3, 2][36, 18, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_2, %add_9, 4, 0), kwargs = {})
#   %add_12 : Tensor "f32[2, 2, 3, 3, 2][36, 18, 6, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_scatter_default_2, %select_scatter_default_3), kwargs = {})
#   %view_as_complex_1 : Tensor "c64[2, 2, 3, 3][18, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view_as_complex.default](args = (%add_12,), kwargs = {})
#   return %buf19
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
    filename=os.path.join(cache_dir(), '5x', 'c5xjpv7qd2ooqzgwskfaueesjxx3at6j5ee6m6bbfnt63rm4yfbs.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_select_backward_view_as_complex_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1008}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_select_backward_view_as_complex_2(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 72
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp3 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0, tl.float32)
    tmp7 = tl.where(tmp2, tmp5, tmp6)
    tmp8 = tl.full([1], 0, tl.int32)
    tmp9 = tmp0 == tmp8
    tmp11 = tmp3 + tmp10
    tmp12 = tl.where(tmp9, tmp11, tmp6)
    tmp13 = tmp7 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/gd/cgdfeoa7w5q5mz5rku3juvgfn6xpiim2tuofe3fdsm6lm6mwamvu.py
# Topologically Sorted Source Nodes: [add_6, add_8, full_default_4, add_13, view_as_complex_2], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
# Source node to ATen node mapping:
#   add_13 => add_13
#   add_6 => add_6
#   add_8 => add_8
#   full_default_4 => full_default_4
#   view_as_complex_2 => view_as_complex_2
# Graph fragment:
#   %getitem : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0" = PlaceHolder[target=getitem]
#   %getitem_3 : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %getitem_6 : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0" = PlaceHolder[target=getitem_6]
#   %add_6 : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, %getitem_3), kwargs = {})
#   %add_8 : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, %getitem_6), kwargs = {})
#   %full_default_4 : Tensor "f32[1, 4, 8, 30, 2][1920, 480, 60, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 8, 30, 2], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_scatter_default_4 : Tensor "f32[1, 4, 8, 30, 2][1920, 480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_4, %add_6, 4, 1), kwargs = {})
#   %select_scatter_default_5 : Tensor "f32[1, 4, 8, 30, 2][1920, 480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_4, %add_8, 4, 0), kwargs = {})
#   %add_13 : Tensor "f32[1, 4, 8, 30, 2][1920, 480, 60, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_scatter_default_4, %select_scatter_default_5), kwargs = {})
#   %view_as_complex_2 : Tensor "c64[1, 4, 8, 30][960, 240, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view_as_complex.default](args = (%add_13,), kwargs = {})
#   return %buf21
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=os.path.join(cache_dir(), 'gd', 'cgdfeoa7w5q5mz5rku3juvgfn6xpiim2tuofe3fdsm6lm6mwamvu.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_select_backward_view_as_complex_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 26880}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_select_backward_view_as_complex_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1920
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    x2 = xindex
    tmp3 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0, tl.float32)
    tmp7 = tl.where(tmp2, tmp5, tmp6)
    tmp8 = tl.full([1], 0, tl.int32)
    tmp9 = tmp0 == tmp8
    tmp11 = tmp3 + tmp10
    tmp12 = tl.where(tmp9, tmp11, tmp6)
    tmp13 = tmp7 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)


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
        select, select_1, select_2, select_3, add_1, add_2, tangents_1 = args
        args.clear()
        assert_size_stride(tangents_1, (2, 2, 12), (24, 12, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            tangents_1 = copy_if_misaligned(tangents_1)
            # Topologically Sorted Source Nodes: [unsqueeze_1], Original ATen: [aten.unsqueeze]
            buf0 = torch.ops.aten.unsqueeze.default(tangents_1, 0)
            assert_tensor_metadata(buf0, (1, 2, 2, 12), (48, 24, 12, 1), torch.complex64, 'torch.ops.aten.unsqueeze.default')
            assert_alignment(buf0, 16, 'torch.ops.aten.unsqueeze.default')
            # Topologically Sorted Source Nodes: [view_as_real_3], Original ATen: [aten.view_as_real]
            buf1 = torch.ops.aten.view_as_real.default(buf0)
            assert_tensor_metadata(buf1, (1, 2, 2, 12, 2), (96, 48, 24, 2, 1), torch.float32, 'torch.ops.aten.view_as_real.default')
            assert_alignment(buf1, 16, 'torch.ops.aten.view_as_real.default')
            # Topologically Sorted Source Nodes: [mul_1], Original ATen: [aten.mul]
            buf2 = torch.ops.aten.mul.Scalar(buf0, -1j)
            assert_tensor_metadata(buf2, (1, 2, 2, 12), (48, 24, 12, 1), torch.complex64, 'torch.ops.aten.mul.Scalar')
            assert_alignment(buf2, 16, 'torch.ops.aten.mul.Scalar')
            # Topologically Sorted Source Nodes: [view_as_real_4], Original ATen: [aten.view_as_real]
            buf3 = torch.ops.aten.view_as_real.default(buf2)
            assert_tensor_metadata(buf3, (1, 2, 2, 12, 2), (96, 48, 24, 2, 1), torch.float32, 'torch.ops.aten.view_as_real.default')
            assert_alignment(buf3, 16, 'torch.ops.aten.view_as_real.default')
            buf4 = empty_strided_cuda((1, 2, 2, 12), (48, 24, 12, 1), torch.float32)
            buf9 = empty_strided_cuda((1, 2, 2, 12), (48, 24, 12, 1), torch.float32)
            buf5 = empty_strided_cuda((2, ), (1, ), torch.float32)
            buf13 = empty_strided_cuda((2, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [select_6, neg, select_7, neg_1, add_4, add_5, sum_1, convolution_backward_1, sum_2], Original ATen: [aten.select, aten.neg, aten.add, aten.convolution_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_backward_neg_select_0.run(buf1, buf3, buf4, buf9, buf5, buf13, 2, 24, stream=raw_stream0)
            del buf0
            del buf1
            del tangents_1
            assert_size_stride_grouped((add_2, add_1), ((1, 4, 8, 30), (2, 2, 3, 3)), ((960, 240, 30, 1), (18, 9, 3, 1)), 'input')
            # Topologically Sorted Source Nodes: [select_7, convolution_backward], Original ATen: [aten.select, aten.convolution_backward]
            buf6 = torch.ops.aten.convolution_backward.default(reinterpret_tensor(buf3, (1, 2, 2, 12), (96, 48, 24, 2), 0), add_2, add_1, [2], (3, 2), (2, 1), (4, 4), False, (0, 0), 2, [True, True, False])
            del add_1
            del add_2
            del buf2
            del buf3
            buf7 = buf6[0]
            assert_tensor_metadata(buf7, (1, 4, 8, 30), (960, 240, 30, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf7, 16, 'torch.ops.aten.convolution_backward.default')
            buf8 = buf6[1]
            assert_tensor_metadata(buf8, (2, 2, 3, 3), (18, 9, 3, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf8, 16, 'torch.ops.aten.convolution_backward.default')
            del buf6
            assert_size_stride_grouped((select_1, select_3), ((1, 4, 8, 30), (2, 2, 3, 3)), ((1920, 480, 60, 2), (36, 18, 6, 2)), 'input')
            # Topologically Sorted Source Nodes: [select_6, neg, select_7, neg_1, add_4, convolution_backward_1], Original ATen: [aten.select, aten.neg, aten.add, aten.convolution_backward]
            buf10 = torch.ops.aten.convolution_backward.default(buf9, select_1, select_3, [0], (3, 2), (2, 1), (4, 4), False, (0, 0), 2, [True, True, False])
            del buf9
            del select_1
            del select_3
            buf11 = buf10[0]
            assert_tensor_metadata(buf11, (1, 4, 8, 30), (960, 240, 30, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            # buffer buf11 (op: torch.ops.aten.convolution_backward.default) is assumed to be not aligned
            buf12 = buf10[1]
            assert_tensor_metadata(buf12, (2, 2, 3, 3), (18, 9, 3, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            # buffer buf12 (op: torch.ops.aten.convolution_backward.default) is assumed to be not aligned
            del buf10
            assert_size_stride_grouped((select, select_2), ((1, 4, 8, 30), (2, 2, 3, 3)), ((1920, 480, 60, 2), (36, 18, 6, 2)), 'input')
            # Topologically Sorted Source Nodes: [convolution_backward_2], Original ATen: [aten.convolution_backward]
            buf14 = torch.ops.aten.convolution_backward.default(buf4, select, select_2, [2], (3, 2), (2, 1), (4, 4), False, (0, 0), 2, [True, True, False])
            del buf4
            del select
            del select_2
            buf15 = buf14[0]
            assert_tensor_metadata(buf15, (1, 4, 8, 30), (960, 240, 30, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf15, 16, 'torch.ops.aten.convolution_backward.default')
            buf16 = buf14[1]
            assert_tensor_metadata(buf16, (2, 2, 3, 3), (18, 9, 3, 1), torch.float32, 'torch.ops.aten.convolution_backward.default')
            assert_alignment(buf16, 16, 'torch.ops.aten.convolution_backward.default')
            del buf14
            buf17 = empty_strided_cuda((2, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [add_10, full_default, add_11, view_as_complex], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_select_backward_view_as_complex_1.run(buf5, buf13, buf17, 4, stream=raw_stream0)
            del buf13
            del buf5
            # Topologically Sorted Source Nodes: [add_10, full_default, add_11, view_as_complex], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            buf18 = torch.ops.aten.view_as_complex.default(buf17)
            assert_tensor_metadata(buf18, (2, ), (1, ), torch.complex64, 'torch.ops.aten.view_as_complex.default')
            assert_alignment(buf18, 16, 'torch.ops.aten.view_as_complex.default')
            buf19 = empty_strided_cuda((2, 2, 3, 3, 2), (36, 18, 6, 2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [add_7, add_9, full_default_2, add_12, view_as_complex_1], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_select_backward_view_as_complex_2.run(buf8, buf12, buf16, buf19, 72, stream=raw_stream0)
            del buf12
            del buf16
            del buf8
            # Topologically Sorted Source Nodes: [add_7, add_9, full_default_2, add_12, view_as_complex_1], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            buf20 = torch.ops.aten.view_as_complex.default(buf19)
            assert_tensor_metadata(buf20, (2, 2, 3, 3), (18, 9, 3, 1), torch.complex64, 'torch.ops.aten.view_as_complex.default')
            assert_alignment(buf20, 16, 'torch.ops.aten.view_as_complex.default')
            buf21 = empty_strided_cuda((1, 4, 8, 30, 2), (1920, 480, 60, 2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [add_6, add_8, full_default_4, add_13, view_as_complex_2], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_select_backward_view_as_complex_3.run(buf7, buf11, buf15, buf21, 1920, stream=raw_stream0)
            del buf11
            del buf15
            del buf7
            # Topologically Sorted Source Nodes: [add_6, add_8, full_default_4, add_13, view_as_complex_2], Original ATen: [aten.add, aten.select_backward, aten.view_as_complex]
            buf22 = torch.ops.aten.view_as_complex.default(buf21)
            assert_tensor_metadata(buf22, (1, 4, 8, 30), (960, 240, 30, 1), torch.complex64, 'torch.ops.aten.view_as_complex.default')
            assert_alignment(buf22, 16, 'torch.ops.aten.view_as_complex.default')
            # Topologically Sorted Source Nodes: [squeeze_1], Original ATen: [aten.squeeze]
            buf23 = torch.ops.aten.squeeze.dim(buf22, 0)
            assert_tensor_metadata(buf23, (4, 8, 30), (240, 30, 1), torch.complex64, 'torch.ops.aten.squeeze.dim')
            assert_alignment(buf23, 16, 'torch.ops.aten.squeeze.dim')
        return (buf23, buf20, buf18, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    _shared_storage_0 = rand_strided((1920,), (1,), device='cuda:0', dtype=torch.float32)
    _shared_storage_1 = rand_strided((72,), (1,), device='cuda:0', dtype=torch.float32)
    select = torch.as_strided(_shared_storage_0, (1, 4, 8, 30), (1920, 480, 60, 2))
    select_1 = torch.as_strided(_shared_storage_0, (1, 4, 8, 30), (1920, 480, 60, 2))
    select_2 = torch.as_strided(_shared_storage_1, (2, 2, 3, 3), (36, 18, 6, 2))
    select_3 = torch.as_strided(_shared_storage_1, (2, 2, 3, 3), (36, 18, 6, 2))
    add_1 = rand_strided((2, 2, 3, 3), (18, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    add_2 = rand_strided((1, 4, 8, 30), (960, 240, 30, 1), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((2, 2, 12), (24, 12, 1), device='cuda:0', dtype=torch.complex64)
    return [select, select_1, select_2, select_3, add_1, add_2, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
