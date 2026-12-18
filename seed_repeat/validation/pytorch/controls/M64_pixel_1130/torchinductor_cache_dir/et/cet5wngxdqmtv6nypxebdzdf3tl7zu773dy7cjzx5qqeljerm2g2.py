
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=40, cc=75, major=7, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1024, max_threads_per_block=1024, warp_size=32, xcc_count=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'rank': 1, 'kernel_name': 'triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_mul_sub_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1072}, 'backend_hash': '05F3675F6E99496E004DBC2BFFE34B12C7C106F8E098680C2B37E936574EB412', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'max_autotune_reduction': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_mul_sub_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 67
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (x0).to(tl.float64)
    tmp1 = tl.full([1], 0.5, tl.float64)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 1.507462686567164, tl.float64)
    tmp4 = tmp2 * tmp3
    tmp5 = tmp4 - tmp1
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.maximum(tmp5, tmp6, tl.PropagateNan.ALL)
    tmp8 = tmp7.to(tl.int32)
    tmp9 = tl.load(in_ptr0 + (tmp8), xmask, eviction_policy='evict_last')
    tmp10 = tl.full([1], 1, tl.int64)
    tmp11 = tmp8 + tmp10
    tmp12 = tl.full([1], 100, tl.int64)
    tmp13 = tl.minimum(tmp11, tmp12, tl.PropagateNan.ALL)
    tmp14 = tl.load(in_ptr0 + (tmp13), xmask, eviction_policy='evict_last')
    tmp15 = tmp14 - tmp9
    tmp16 = (tmp0).to(tl.float64)
    tmp17 = tmp16 + tmp1
    tmp18 = tmp17 * tmp3
    tmp19 = tmp18 - tmp1
    tmp20 = tl.maximum(tmp19, tmp6, tl.PropagateNan.ALL)
    tmp21 = tmp20.to(tl.int32)
    tmp22 = tmp21.to(tl.float64)
    tmp23 = tmp20 - tmp22
    tmp24 = tl.maximum(tmp23, tmp6, tl.PropagateNan.ALL)
    tmp25 = tl.full([1], 1.0, tl.float64)
    tmp26 = tl.minimum(tmp24, tmp25, tl.PropagateNan.ALL)
    tmp27 = tmp15 * tmp26
    tmp28 = tmp9 + tmp27
    tl.store(out_ptr0 + (x0), tmp28, xmask)
