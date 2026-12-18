# AOT ID: ['0_forward']
import torch
from torch import device, empty_strided
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.async_compile import AsyncCompile
from torch._C._dynamo.guards import copy_if_misaligned
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/ok/cok2luxaeqbu4njssli5phlmxthgnntpz55dxjmh4tzopz5jnnfi.py
# Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add]
# Source node to ATen node mapping:
#   conv2d => add_1, select_2, select_3
# Graph fragment:
#   %view_as_real_1 : Tensor "f32[2, 2, 3, 3, 2][36, 18, 6, 2, 1]cuda:0" = PlaceHolder[target=view_as_real_1]
#   %select_2 : Tensor "f32[2, 2, 3, 3][36, 18, 6, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_1, 4, 0), kwargs = {})
#   %select_3 : Tensor "f32[2, 2, 3, 3][36, 18, 6, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_1, 4, 1), kwargs = {})
#   %add_1 : Tensor "f32[2, 2, 3, 3][18, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_2, %select_3), kwargs = {})
#   return %add_1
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
    filename=os.path.join(cache_dir(), 'ok', 'cok2luxaeqbu4njssli5phlmxthgnntpz55dxjmh4tzopz5jnnfi.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_select_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 288}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_select_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/zh/czh7rpsvsru5vcdkvuyfg6oytitwm6oyea7gmwf5uieso2nmcrzh.py
# Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add]
# Source node to ATen node mapping:
#   conv2d => add_2, select, select_1
# Graph fragment:
#   %view_as_real : Tensor "f32[1, 4, 8, 30, 2][1920, 480, 60, 2, 1]cuda:0" = PlaceHolder[target=view_as_real]
#   %select : Tensor "f32[1, 4, 8, 30][1920, 480, 60, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real, 4, 0), kwargs = {})
#   %select_1 : Tensor "f32[1, 4, 8, 30][1920, 480, 60, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real, 4, 1), kwargs = {})
#   %add_2 : Tensor "f32[1, 4, 8, 30][960, 240, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%select, %select_1), kwargs = {})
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
    size_hints={'x': 1024}, 
    filename=os.path.join(cache_dir(), 'zh', 'czh7rpsvsru5vcdkvuyfg6oytitwm6oyea7gmwf5uieso2nmcrzh.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_select_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7680}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_select_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 960
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/ga/cgalsez5jw6snh67nofajyji3mokorn2ldzk5ii6u7txwowydai6.py
# Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add, aten.convolution]
# Source node to ATen node mapping:
#   conv2d => add, convolution_2, select_4, select_5
# Graph fragment:
#   %view_as_real_2 : Tensor "f32[2, 2][2, 1]cuda:0" = PlaceHolder[target=view_as_real_2]
#   %select_4 : Tensor "f32[2][2]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_2, 1, 0), kwargs = {})
#   %select_5 : Tensor "f32[2][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_2, 1, 1), kwargs = {})
#   %add : Tensor "f32[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_4, %select_5), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_2, %add_1, %add, [3, 2], [2, 1], [4, 4], False, [0, 0], 2), kwargs = {})
#   return %buf8
import os
from torch._inductor.runtime.runtime_utils import cache_dir

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2}, 
    filename=os.path.join(cache_dir(), 'ga', 'cgalsez5jw6snh67nofajyji3mokorn2ldzk5ii6u7txwowydai6.py'),
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_convolution_select_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_select_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 2*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)


# kernel path: /data1/tzh/new_experiments/main_eval_v1/analysis/rootcause/draft_audit_20261204/controls/M62/torchinductor_cache_dir/v7/cv7mxnht7fiugolj4vqfde4yqhlfid2xf7z2jruaxs4r4fcbkmxw.py
# Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution, aten.add, aten.sub]
# Source node to ATen node mapping:
#   conv2d => add, convolution, convolution_2, select, select_2, select_4, select_5, sub, sub_1, sub_2
# Graph fragment:
#   %buf9 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0" = PlaceHolder[target=buf9]
#   %buf8 : Tensor "f32[2][1]cuda:0" = PlaceHolder[target=buf8]
#   %buf4 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0" = PlaceHolder[target=buf4]
#   %view_as_real_2 : Tensor "f32[2, 2][2, 1]cuda:0" = PlaceHolder[target=view_as_real_2]
#   %convolution_1 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0" = PlaceHolder[target=convolution_1]
#   %select : Tensor "f32[1, 4, 8, 30][1920, 480, 60, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real, 4, 0), kwargs = {})
#   %select_2 : Tensor "f32[2, 2, 3, 3][36, 18, 6, 2]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_1, 4, 0), kwargs = {})
#   %select_4 : Tensor "f32[2][2]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_2, 1, 0), kwargs = {})
#   %select_5 : Tensor "f32[2][2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_as_real_2, 1, 1), kwargs = {})
#   %convolution : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%select, %select_2, %select_4, [3, 2], [2, 1], [4, 4], False, [0, 0], 2), kwargs = {})
#   %add : Tensor "f32[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_4, %select_5), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_2, %add_1, %add, [3, 2], [2, 1], [4, 4], False, [0, 0], 2), kwargs = {})
#   %sub : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %convolution), kwargs = {})
#   %sub_1 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub, %convolution_1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 2, 2, 12][48, 24, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %convolution_1), kwargs = {})
#   return %sub_1,%sub_2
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
    filename=os.path.join(cache_dir(), 'v7', 'cv7mxnht7fiugolj4vqfde4yqhlfid2xf7z2jruaxs4r4fcbkmxw.py'),
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused_add_convolution_select_sub_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1352}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_select_sub_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 24
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x2), xmask)
    tmp4 = tl.load(in_ptr2 + (2*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 - tmp5
    tmp8 = tmp6 - tmp7
    tmp9 = tmp5 - tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, xmask)
    tl.store(out_ptr0 + (x2), tmp9, xmask)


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
        primals_1, primals_2, primals_3 = args
        args.clear()
        assert_size_stride(primals_1, (4, 8, 30), (240, 30, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            primals_1 = copy_if_misaligned(primals_1)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.unsqueeze]
            buf0 = torch.ops.aten.unsqueeze.default(primals_1, 0)
            assert_tensor_metadata(buf0, (1, 4, 8, 30), (960, 240, 30, 1), torch.complex64, 'torch.ops.aten.unsqueeze.default')
            assert_alignment(buf0, 16, 'torch.ops.aten.unsqueeze.default')
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.view_as_real]
            buf1 = torch.ops.aten.view_as_real.default(buf0)
            assert_tensor_metadata(buf1, (1, 4, 8, 30, 2), (1920, 480, 60, 2, 1), torch.float32, 'torch.ops.aten.view_as_real.default')
            assert_alignment(buf1, 16, 'torch.ops.aten.view_as_real.default')
            assert_size_stride(primals_2, (2, 2, 3, 3), (18, 9, 3, 1), 'input')
            primals_2 = copy_if_misaligned(primals_2)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.view_as_real]
            buf2 = torch.ops.aten.view_as_real.default(primals_2)
            assert_tensor_metadata(buf2, (2, 2, 3, 3, 2), (36, 18, 6, 2, 1), torch.float32, 'torch.ops.aten.view_as_real.default')
            assert_alignment(buf2, 16, 'torch.ops.aten.view_as_real.default')
            assert_size_stride(primals_3, (2, ), (1, ), 'input')
            primals_3 = copy_if_misaligned(primals_3)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.view_as_real]
            buf3 = torch.ops.aten.view_as_real.default(primals_3)
            assert_tensor_metadata(buf3, (2, 2), (2, 1), torch.float32, 'torch.ops.aten.view_as_real.default')
            assert_alignment(buf3, 16, 'torch.ops.aten.view_as_real.default')
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution]
            buf4 = extern_kernels.convolution(reinterpret_tensor(buf1, (1, 4, 8, 30), (1920, 480, 60, 2), 0), reinterpret_tensor(buf2, (2, 2, 3, 3), (36, 18, 6, 2), 0), stride=(3, 2), padding=(2, 1), dilation=(4, 4), transposed=False, output_padding=(0, 0), groups=2, bias=None)
            assert_tensor_metadata(buf4, (1, 2, 2, 12), (48, 24, 12, 1), torch.float32, 'torch.ops.aten.convolution.default')
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution]
            buf5 = extern_kernels.convolution(reinterpret_tensor(buf1, (1, 4, 8, 30), (1920, 480, 60, 2), 1), reinterpret_tensor(buf2, (2, 2, 3, 3), (36, 18, 6, 2), 1), stride=(3, 2), padding=(2, 1), dilation=(4, 4), transposed=False, output_padding=(0, 0), groups=2, bias=None)
            assert_tensor_metadata(buf5, (1, 2, 2, 12), (48, 24, 12, 1), torch.float32, 'torch.ops.aten.convolution.default')
            buf6 = empty_strided_cuda((2, 2, 3, 3), (18, 9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_select_0.run(buf2, buf6, 36, stream=raw_stream0)
            del primals_2
            buf7 = empty_strided_cuda((1, 4, 8, 30), (960, 240, 30, 1), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_select_1.run(buf1, buf7, 960, stream=raw_stream0)
            del primals_1
            buf8 = empty_strided_cuda((2, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_select_2.run(buf3, buf8, 2, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.add, aten.convolution]
            buf9 = extern_kernels.convolution(buf7, buf6, stride=(3, 2), padding=(2, 1), dilation=(4, 4), transposed=False, output_padding=(0, 0), groups=2, bias=None)
            assert_tensor_metadata(buf9, (1, 2, 2, 12), (48, 24, 12, 1), torch.float32, 'torch.ops.aten.convolution.default')
            buf10 = buf9; del buf9  # reuse
            buf12 = empty_strided_cuda((1, 2, 2, 12), (48, 24, 12, 1), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution, aten.add, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_select_sub_3.run(buf10, buf8, buf4, buf3, buf5, buf12, 48, stream=raw_stream0)
            del buf3
            del buf4
            del buf5
            del buf8
            del primals_3
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution, aten.add, aten.sub, aten.mul]
            buf11 = torch.ops.aten.mul.Scalar(buf10, 1j)
            assert_tensor_metadata(buf11, (1, 2, 2, 12), (48, 24, 12, 1), torch.complex64, 'torch.ops.aten.mul.Scalar')
            assert_alignment(buf11, 16, 'torch.ops.aten.mul.Scalar')
            del buf10
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.select, aten.convolution, aten.sub, aten.add]
            buf13 = torch.ops.aten.add.Tensor(buf12, buf11)
            assert_tensor_metadata(buf13, (1, 2, 2, 12), (48, 24, 12, 1), torch.complex64, 'torch.ops.aten.add.Tensor')
            assert_alignment(buf13, 16, 'torch.ops.aten.add.Tensor')
            del buf11
            del buf12
            # Topologically Sorted Source Nodes: [conv2d], Original ATen: [aten.squeeze]
            buf14 = torch.ops.aten.squeeze.dim(buf13, 0)
            assert_tensor_metadata(buf14, (2, 2, 12), (24, 12, 1), torch.complex64, 'torch.ops.aten.squeeze.dim')
            assert_alignment(buf14, 16, 'torch.ops.aten.squeeze.dim')
        return (buf14, reinterpret_tensor(buf1, (1, 4, 8, 30), (1920, 480, 60, 2), 0), reinterpret_tensor(buf1, (1, 4, 8, 30), (1920, 480, 60, 2), 1), reinterpret_tensor(buf2, (2, 2, 3, 3), (36, 18, 6, 2), 0), reinterpret_tensor(buf2, (2, 2, 3, 3), (36, 18, 6, 2), 1), buf6, buf7, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((4, 8, 30), (240, 30, 1), device='cuda:0', dtype=torch.complex64)
    primals_2 = rand_strided((2, 2, 3, 3), (18, 9, 3, 1), device='cuda:0', dtype=torch.complex64)
    primals_3 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.complex64)
    return [primals_1, primals_2, primals_3]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
