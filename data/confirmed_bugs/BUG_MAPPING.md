# Confirmed-bug catalog mapping

This anonymized artifact contains **102 catalog entries**: the frozen paper86,
the explicitly selected 13 additions, and the subsequent 3 additions. These are
inventory entries, not a claim of 102 independent root causes. One legacy
slice_scatter variant is marked as an upstream duplicate; excluding this known
duplicate leaves **101 reports**. The remaining paper86 roots have not undergone
a new comprehensive deduplication audit in this update.

`catalog.json` is the machine-readable inventory. Run
`python3 tools/check_confirmed_bugs.py` to check paths, hashes and counts.
Only canonical immediate `bug_*` directories listed in the inventory count.
`_uncounted/` contains excluded candidates and archived promoted aliases.

| Stack | Frozen paper | Additions13 | Additions3 | Catalog entries |
|---|---:|---:|---:|---:|
| PyTorch/Inductor | 31 | 7 | 3 | 41 |
| TensorFlow/XLA | 31 | 6 | 0 | 37 |
| IREE | 7 | 0 | 0 | 7 |
| TVM | 17 | 0 | 0 | 17 |
| **Total** | **86** | **13** | **3** | **102** |

The 16 additions comprise **10 fixed** and **6 acknowledged** reports.
The 13-item group alone comprises 8 fixed and 5 acknowledged reports. A
review-approved but unmerged fix is acknowledged. An inactivity closure does
not establish a fix. The dynamic-size bug covering unique, boolean_mask and
dynamic_partition is counted once. Fixed upstream does not mean that the bug
must still reproduce on latest main.

## Status and provenance scope

The paper86 fixed flags retain the 2026-09-24 snapshot, except that the known
duplicate is explicitly annotated. Descriptive mappings to actual directory
names have been corrected, including while_loop, FFT, pad_mm and vmap Hessian.
The original status snapshot is preserved as
`../../rebuttal/bug_fix_status_20260924.json`. Historical experiment denominators
and measurements are unchanged.

The additions' upstream status was checked on 2026-12-15/16. Their READMEs
identify affected versions, expected symptoms and source provenance. Four
promote existing artifact candidates. Other reproducers come from upstream
reports or their standalone followups; two also have matching local reduced
scripts. Locating code does not establish its raw experimental run: campaign
attribution remains explicitly unestablished where no run link was audited.
This update did not execute all 102 cases or remeasure experimental results.
Tracker identifiers remain anonymized for double-blind review.

## PyTorch

| Directory under `pytorch/` | Summary | Cohort | Status (evidence date) |
|---|---|---|---|
| [bug_001_bf16_cast_elided](pytorch/bug_001_bf16_cast_elided/) | bf16 cast elided during fusion | paper86 | fixed (2026-09-24) |
| [bug_002_adaptive_avgpool_flatten_sum](pytorch/bug_002_adaptive_avgpool_flatten_sum/) | adaptive_avgpool fusion stride error | paper86 | fixed (2026-09-24) |
| [bug_003_slice_scatter_backward](pytorch/bug_003_slice_scatter_backward/) | slice_scatter backward gradient corruption | paper86 | fixed (2026-09-24) |
| [bug_004_cumsum_splitscan_crash](pytorch/bug_004_cumsum_splitscan_crash/) | cumsum SplitScan crash at dim=129 | paper86 | fixed (2026-09-24) |
| [bug_005_slice_scatter_backward](pytorch/bug_005_slice_scatter_backward/) | slice_scatter backward variant | paper86 | fixed (2026-09-24) |
| [bug_006_slice_scatter_backward_variant](pytorch/bug_006_slice_scatter_backward_variant/) | slice_scatter backward variant (duplicate of bug_005) | paper86 | duplicate_report; see bug_005_slice_scatter_backward (2026-12-15) |
| [bug_007_associative_scan_dynamic](pytorch/bug_007_associative_scan_dynamic/) | `associative_scan` crashes with `dynamic=True` for ndim >= 2 (lifted arguments) | paper86 | fixed (2026-09-24) |
| [bug_008_create_graph_requires_grad_dropped](pytorch/bug_008_create_graph_requires_grad_dropped/) | AOTAutograd silently drops higher-order grad metadata from `autograd.grad(create_graph=True)` | paper86 | fixed (2026-09-24) |
| [bug_009_inference_mode_batched_matmul](pytorch/bug_009_inference_mode_batched_matmul/) | `torch.compile` crashes on batched matmul inside `torch.inference_mode()` | paper86 | fixed (2026-09-24) |
| [bug_010_diagonal_scatter_backward](pytorch/bug_010_diagonal_scatter_backward/) | `diagonal_scatter` backward silently zeroes `x.grad` — Inductor stride-0 clone | paper86 | fixed (2026-09-24) |
| [bug_011_layer_norm_nestedtensor_guard_crash](pytorch/bug_011_layer_norm_nestedtensor_guard_crash/) | `torch.compile` crashes on `F.layer_norm(NestedTensor)` — guard builder IndexError | paper86 | acknowledged (2026-09-24) |
| [bug_012_while_loop_backward_stride](pytorch/bug_012_while_loop_backward_stride/) | while_loop backward stride mismatch | paper86 | fixed (2026-09-24) |
| [bug_013_cumprod_splitdim_bwd_crash](pytorch/bug_013_cumprod_splitdim_bwd_crash/) | `torch.cumprod` backward crashes at scan dim >= 8193 — TritonSplitDimKernel unsupported reduction | paper86 | fixed (2026-09-24) |
| [bug_014_frac_maxpool_random_compile](pytorch/bug_014_frac_maxpool_random_compile/) | `fractional_max_pool2d` produces wrong results when `_random_samples` not provided — compiled path generates different pooling indices | paper86 | acknowledged (2026-09-24) |
| [bug_015_index_family_expanded_wrong_result](pytorch/bug_015_index_family_expanded_wrong_result/) | `index_add`/`index_copy`/`index_fill`/`index_put` on expanded tensors wrong result | paper86 | fixed (2026-09-24) |
| [bug_016_addcmul_addcdiv_inplace_bwd_crash](pytorch/bug_016_addcmul_addcdiv_inplace_bwd_crash/) | `addcmul_`/`addcdiv_` backward crashes — missing autograd formula for `prims.fma.default` | paper86 | fixed (2026-09-24) |
| [bug_017_randperm_index_pattern_crash](pytorch/bug_017_randperm_index_pattern_crash/) | `torch.compile` crashes on `x[torch.randperm(n)]` — pattern matcher missing `slice_shape` input | paper86 | acknowledged (2026-09-24) |
| [bug_018_expand_backward_aot_crash](pytorch/bug_018_expand_backward_aot_crash/) | `torch.compile` crashes on `expand` backward with AOT autograd | paper86 | fixed (2026-09-24) |
| [bug_019_flip_0d_inductor_crash](pytorch/bug_019_flip_0d_inductor_crash/) | `torch.compile` crashes on `flip()` applied to 0-dimensional tensors — IndexError in lowering | paper86 | fixed (2026-09-24) |
| [bug_020_complex_scalar_backward_crash](pytorch/bug_020_complex_scalar_backward_crash/) | `torch.compile` backward crashes when complex tensor multiplied by Python complex literal — `.get_name()` on raw complex | paper86 | fixed (2026-09-24) |
| [bug_021_complex_abs_transpose_backward](pytorch/bug_021_complex_abs_transpose_backward/) | `torch.compile` backward crashes for `abs()`/`angle()` on transposed complex tensors — stride assertion failure | paper86 | acknowledged (2026-09-24) |
| [bug_022_scheduler_prologue_fusion_typo](pytorch/bug_022_scheduler_prologue_fusion_typo/) | Copy-paste typo in scheduler prologue fusion guard: `node1` checked twice instead of `node1` and `node2` | paper86 | fixed (2026-09-24) |
| [bug_023_div_trunc_approximate_division](pytorch/bug_023_div_trunc_approximate_division/) | `torch.div(rounding_mode='trunc')` produces off-by-one results under `torch.compile` — Triton approximate division instead of `_div_rn` | paper86 | acknowledged (2026-09-24) |
| [bug_024_foreach_sub_alpha_ignored](pytorch/bug_024_foreach_sub_alpha_ignored/) | `torch._foreach_sub` silently ignores `alpha` parameter under `torch.compile` — missing `allow_alpha=True` in lowering | paper86 | fixed (2026-09-24) |
| [bug_025_deterministic_extern_kernel](pytorch/bug_025_deterministic_extern_kernel/) | `pick_deterministic_choice()` checks `ExternKernelChoice` instead of `ExternKernelCaller` — deterministic extern kernel preference is dead code | paper86 | fixed (2026-09-24) |
| [bug_026_float8_cast_arch_crash](pytorch/bug_026_float8_cast_arch_crash/) | `torch.compile` crashes on cast to `float8_e4m3fn` on GPUs without native FP8 support — Triton codegen emits unsupported type | paper86 | fixed (2026-09-24) |
| [bug_027_cat_axis_sink_crash](pytorch/bug_027_cat_axis_sink_crash/) | `torch.compile` crashes when `torch.cat` uses `axis=` keyword — `sink_cat_after_pointwise` pass helper only accepts `dim` | paper86 | fixed (2026-09-24) |
| [bug_028_hardtanh_bf16_boundary_grad](pytorch/bug_028_hardtanh_bf16_boundary_grad/) | `F.hardtanh` compiled backward silently drops gradient at bf16 boundary values — decomposition compares in bf16 precision while eager kernel uses float scalar | paper86 | fixed (2026-09-24) |
| [bug_029_fft_backward_stride_crash](pytorch/bug_029_fft_backward_stride_crash/) | FFT backward fake/meta stride mismatch | paper86 | acknowledged (2026-09-24) |
| [bug_030_pad_mm_getitem_dead_code](pytorch/bug_030_pad_mm_getitem_dead_code/) | pad_mm.get_non_view_def compares node.op string with operator.getitem function | paper86 | fixed (2026-09-24) |
| [bug_031_vmap_hessian_crash](pytorch/bug_031_vmap_hessian_crash/) | vmap Hessian fake-tensor autograd compilation failure | paper86 | acknowledged (2026-09-24) |
| [bug_032_aot_unfold_tangent_overlap](pytorch/bug_032_aot_unfold_tangent_overlap/) | AOTAutograd copies an incoming tangent into a nonzero-stride overlapping unfold layout: gradient [2, 12, 8] instead of [2, 10, 8]. | additions3 | fixed (2026-12-16) |
| [bug_033_masked_select_broadcast_bound](pytorch/bug_033_masked_select_broadcast_bound/) | FakeTensor bounds masked_select output by the unbroadcast input length 10 although the broadcast mask can select 30 elements. | additions3 | fixed (2026-12-16) |
| [bug_034_dynamic_linear_interpolation_float64](pytorch/bug_034_dynamic_linear_interpolation_float64/) | Dynamic 1-D linear interpolation computes the scale in float32 before widening to float64, producing an error about 2.76e-4 in a near-zero output. | additions3 | acknowledged (2026-12-16) |
| [bug_035_sdpa_backward_alignment_crash](pytorch/bug_035_sdpa_backward_alignment_crash/) | Memory-efficient SDPA backward lowering crashes when a stride-zero tangent reaches an attention alignment constraint. | additions13 | fixed (2026-12-16) |
| [bug_036_map_cpp_wrapper_codegen](pytorch/bug_036_map_cpp_wrapper_codegen/) | Higher-order map in forward inference generates invalid C++ wrapper code and fails to compile. | additions13 | fixed (2026-12-16) |
| [bug_037_addcdiv_graphbreak_stale_scalar](pytorch/bug_037_addcdiv_graphbreak_stale_scalar/) | In-place addcdiv_/addcmul_ reuse a stale scalar across loop iterations after an item() graph break. | additions13 | fixed (2026-12-16) |
| [bug_038_multilabel_margin_padding](pytorch/bug_038_multilabel_margin_padding/) | multilabel_margin_loss mishandles the -1 target stop marker, corrupting both forward loss and backward gradients. | additions13 | fixed (2026-12-16) |
| [bug_039_threshold_bf16_scalar_comparison](pytorch/bug_039_threshold_bf16_scalar_comparison/) | threshold compares a bf16 input against a scalar threshold at the wrong precision and returns the wrong forward value. | additions13 | acknowledged (2026-12-16) |
| [bug_040_atan2_amin_backward_recompute](pytorch/bug_040_atan2_amin_backward_recompute/) | atan2 followed by amin loses gradients when forward and backward rematerialization differ in floating-point bits. | additions13 | acknowledged (2026-12-16) |
| [bug_041_empty_complex_tanhshrink](pytorch/bug_041_empty_complex_tanhshrink/) | tanhshrink on an empty complex tensor fails in the fake/meta view dtype stride check. | additions13 | acknowledged (2026-12-16) |

## TF/XLA

| Directory under `tensorflow/` | Summary | Cohort | Status (evidence date) |
|---|---|---|---|
| [bug_001_atan2_subnormal_nan](tensorflow/bug_001_atan2_subnormal_nan/) | `tf.math.atan2` returns NaN on CPU for subnormal float32 inputs — intermediate underflow | paper86 | acknowledged (2026-09-24) |
| [bug_001_erf_shape_dependent_lowering](tensorflow/bug_001_erf_shape_dependent_lowering/) | `erf` scalar-vs-vector lowering divergence in XLA (reproduces in both TF and JAX) | paper86 | fixed (2026-09-24) |
| [bug_002_bessel_i1_gradient_zero](tensorflow/bug_002_bessel_i1_gradient_zero/) | `tf.math.bessel_i1` gradient at x=0 returns 1.0 instead of correct 0.5 — removable singularity I₁(x)/x mishandled in gradient computation; companion `bessel_j1` is correct | paper86 | fixed (2026-09-24) |
| [bug_003_check_numerics_xla_silent](tensorflow/bug_003_check_numerics_xla_silent/) | `tf.debugging.check_numerics` silently passes NaN/Inf under XLA `jit_compile=True` | paper86 | acknowledged (2026-09-24) |
| [bug_004_complex_pow_zero](tensorflow/bug_004_complex_pow_zero/) | Eager `tf.pow(0+0j, 0+0j)` returns NaN+NaNj via `exp(b*log(a))`; NumPy/XLA return 1+0j | paper86 | acknowledged (2026-09-24) |
| [bug_005_complex_sign_eager](tensorflow/bug_005_complex_sign_eager/) | Eager `tf.math.sign` returns 0 for small nonzero complex numbers | paper86 | acknowledged (2026-09-24) |
| [bug_006_cumprod_gradient_zero](tensorflow/bug_006_cumprod_gradient_zero/) | `tf.math.cumprod` gradient incorrect when input contains zeros — `cumprod/x[i]` produces silent `0/0` | paper86 | fixed (2026-09-24) |
| [bug_007_det_gradient_singular_crash](tensorflow/bug_007_det_gradient_singular_crash/) | `tf.linalg.det` gradient crashes on singular matrices — backward calls `matrix_inverse` on non-invertible input | paper86 | acknowledged (2026-09-24) |
| [bug_008_eigvalsh_complex_xla](tensorflow/bug_008_eigvalsh_complex_xla/) | `tf.linalg.eigvalsh`/`eigh` returns wrong results for complex input under XLA — real eigenvalue buffer reinterpreted as complex | paper86 | acknowledged (2026-09-24) |
| [bug_009_eigvalsh_large_xla](tensorflow/bug_009_eigvalsh_large_xla/) | `tf.linalg.eigvalsh` returns wrong eigenvalues under XLA for large-magnitude matrices | paper86 | acknowledged (2026-09-24) |
| [bug_010_erfinv_eager_precision](tensorflow/bug_010_erfinv_eager_precision/) | `tf.math.erfinv` eager fp32 kernel (Eigen, `cwise_op_erfinv.cc`) loses ~4 digits of precision near `x = ±1` while XLA `jit_compile=True` matches fp64 to ~2e-7 — eager kernel never updated to match modernized XLA `math.cc::Erfinv` | paper86 | fixed (2026-09-24) |
| [bug_011_fake_quant_nudge_rounding](tensorflow/bug_011_fake_quant_nudge_rounding/) | `fake_quant_with_min_max_vars` XLA rounding divergence (half-to-even vs half-away-from-zero) | paper86 | fixed (2026-09-24) |
| [bug_012_gpu_reciprocal_ftz](tensorflow/bug_012_gpu_reciprocal_ftz/) | GPU `x * reciprocal(x)` returns 0 for normal float32 `x=1e38` — GPU FTZ flushes subnormal intermediate | paper86 | acknowledged (2026-09-24) |
| [bug_013_grappler_argmin_monotonic](tensorflow/bug_013_grappler_argmin_monotonic/) | Grappler incorrectly strips non-strictly-monotonic ops from ArgMin/ArgMax | paper86 | acknowledged (2026-09-24) |
| [bug_014_grappler_monotonic_saturation](tensorflow/bug_014_grappler_monotonic_saturation/) | Grappler strips strictly-monotonic ops (tanh, exp, sigmoid) from ArgMax/ArgMin — float32 saturation breaks injectivity | paper86 | fixed (2026-09-24) |
| [bug_015_grappler_mul_zero_nan](tensorflow/bug_015_grappler_mul_zero_nan/) | Grappler constant folding suppresses NaN for `x * 0` with Inf/NaN inputs | paper86 | acknowledged (2026-09-24) |
| [bug_016_grappler_reciprocal_involution](tensorflow/bug_016_grappler_reciprocal_involution/) | Grappler ArithmeticOptimizer treats `reciprocal(reciprocal(x))` as an exact involution | paper86 | fixed (2026-09-24) |
| [bug_017_resize_bilinear_nan_xla](tensorflow/bug_017_resize_bilinear_nan_xla/) | `tf.image.resize` bilinear under XLA over-propagates NaN to entire channel | paper86 | fixed (2026-09-24) |
| [bug_018_rsqrt_subnormal_inf](tensorflow/bug_018_rsqrt_subnormal_inf/) | `tf.math.rsqrt` returns inf for subnormal float32 inputs on CPU and GPU | paper86 | acknowledged (2026-09-24) |
| [bug_019_searchsorted_nan_xla](tensorflow/bug_019_searchsorted_nan_xla/) | `tf.searchsorted(side='right')` returns wrong position for NaN under XLA | paper86 | fixed (2026-09-24) |
| [bug_020_segment_min_max_nan_position](tensorflow/bug_020_segment_min_max_nan_position/) | `segment_min`/`segment_max` CPU kernel NaN-position-dependent results | paper86 | acknowledged (2026-09-24) |
| [bug_021_selu_elu_expm1](tensorflow/bug_021_selu_elu_expm1/) | Eigen SELU/ELU eager kernels catastrophic cancellation for small negative fp32 | paper86 | acknowledged (2026-09-24) |
| [bug_022_xla_argmax_nan_nonpow2](tensorflow/bug_022_xla_argmax_nan_nonpow2/) | XLA `argmax`/`argmin` returns wrong index when NaN present for non-power-of-2 sizes | paper86 | acknowledged (2026-09-24) |
| [bug_023_xla_argmin_dead_code_crash](tensorflow/bug_023_xla_argmin_dead_code_crash/) | `tf.argmin`/`tf.argmax` crash XLA on empty-dimension tensor dead code | paper86 | acknowledged (2026-09-24) |
| [bug_024_xla_cpu_nan_minmax](tensorflow/bug_024_xla_cpu_nan_minmax/) | CPU XLA silently drops NaN in `reduce_max`/`reduce_min`/`maximum`/`minimum` | paper86 | acknowledged (2026-09-24) |
| [bug_025_xla_cumsum_cumprod_complex_crash](tensorflow/bug_025_xla_cumsum_cumprod_complex_crash/) | `tf.math.cumsum`/`tf.math.cumprod` crash with `jit_compile=True` on complex dtypes | paper86 | acknowledged (2026-09-24) |
| [bug_026_xla_floordiv_floormod_identity](tensorflow/bug_026_xla_floordiv_floormod_identity/) | XLA `floordiv(x,y)*y + floormod(x,y)` violates division identity for float32 at large magnitudes | paper86 | acknowledged (2026-09-24) |
| [bug_027_xla_fused_batchnorm_negative_variance](tensorflow/bug_027_xla_fused_batchnorm_negative_variance/) | XLA `FusedBatchNormV3` one-pass variance formula produces negative variance and NaN output | paper86 | acknowledged (2026-09-24) |
| [bug_028_xla_reduce_max_grad_nan](tensorflow/bug_028_xla_reduce_max_grad_nan/) | XLA gradient of `reduce_max`/`reduce_min` silently returns 0 instead of NaN for NaN input | paper86 | acknowledged (2026-09-24) |
| [bug_029_xla_where_gradient_dead_branch](tensorflow/bug_029_xla_where_gradient_dead_branch/) | XLA gradient of `tf.where` evaluates dead branch, leaking NaN/inf via `NaN*0=NaN` | paper86 | acknowledged (2026-09-24) |
| [bug_030_xlogy_xlog1py_gradient_zero](tensorflow/bug_030_xlogy_xlog1py_gradient_zero/) | `tf.math.xlogy` and `tf.math.xlog1py` gradient w.r.t. x incorrectly zero when x=0 — zero-mask from forward applied to backward | paper86 | acknowledged (2026-09-24) |
| [bug_032_softmax_singleton_ulp](tensorflow/bug_032_softmax_singleton_ulp/) | softmax on a singleton axis returns one floating-point spacing below exactly one in the vectorized path. | additions13 | fixed (2026-12-16) |
| [bug_033_moments_large_identical_variance](tensorflow/bug_033_moments_large_identical_variance/) | moments returns variance 1048576 rather than zero for three identical float32 values 1e10 under XLA. | additions13 | fixed (2026-12-16) |
| [bug_034_gpu_dynamic_size_16bit](tensorflow/bug_034_gpu_dynamic_size_16bit/) | GPU XLA corrupts dynamic output dimensions for odd-sized 16-bit buffers; unique, boolean_mask and dynamic_partition are ONE report. | additions13 | fixed (2026-12-16) |
| [bug_035_xla_inverse_pair_overflow](tensorflow/bug_035_xla_inverse_pair_overflow/) | XLA inverse-pair algebraic simplification bypasses intermediate overflow in log(exp(x)) and sqrt(x*x). | additions13 | fixed (2026-12-16) |
| [bug_036_complex_log_vectorized_overflow](tensorflow/bug_036_complex_log_vectorized_overflow/) | Vectorized complex log returns NaN for large finite magnitudes while scalar and XLA paths remain finite. | additions13 | acknowledged (2026-12-16) |
| [bug_037_igamma_large_arguments_range](tensorflow/bug_037_igamma_large_arguments_range/) | igamma/igammac exceed [0, 1] for large arguments; upstream reproduced float32, then the stale bot closed the report without a fix. | additions13 | acknowledged (2026-12-16) |

## IREE

| Directory under `iree/` | Summary | Cohort | Status (evidence date) |
|---|---|---|---|
| [bug_001_reduceprod_keepdims0](iree/bug_001_reduceprod_keepdims0/) | ReduceProd keepdims=0 shape/lowering crash | paper86 | fixed (2026-09-24) |
| [bug_002_sceloss_weight_mean](iree/bug_002_sceloss_weight_mean/) | SoftmaxCrossEntropyLoss with weights divides by N instead of weight sum | paper86 | acknowledged (2026-09-24) |
| [bug_003_reverse_sequence](iree/bug_003_reverse_sequence/) | ReverseSequence wrong results when batch_axis=1, time_axis=0 | paper86 | fixed (2026-09-24) |
| [bug_004_f64_demote_buffer_mismatch](iree/bug_004_f64_demote_buffer_mismatch/) | `DemoteF64ToF32Pass` f64/f32 buffer-size mismatch → silent f64 output corruption | paper86 | acknowledged (2026-09-24) |
| [bug_005_pad_wrap_hang](iree/bug_005_pad_wrap_hang/) | ONNX `Pad` with `mode="wrap"` causes IREE compiler to hang in an infinite loop; other padding modes (constant/reflect/edge) compile successfully — triggered by PyTorch circular padding exported as ONNX `Pad(mode='wrap')` | paper86 | acknowledged (2026-09-24) |
| [bug_006_unique_segfault](iree/bug_006_unique_segfault/) | Unique op torch lowering causes compiler SEGFAULT | paper86 | acknowledged (2026-09-24) |
| [bug_007_reduce_segfault](iree/bug_007_reduce_segfault/) | ReduceMax/ReduceMin multi-axis + negative index SEGFAULT | paper86 | acknowledged (2026-09-24) |

## TVM

| Directory under `tvm/` | Summary | Cohort | Status (evidence date) |
|---|---|---|---|
| [bug_001_gemv_keyerror](tvm/bug_001_gemv_keyerror/) | DLight GEMV schedule rule crashes with KeyError on auto-detected CUDA | paper86 | fixed (2026-09-24) |
| [bug_002_softmax_opset11](tvm/bug_002_softmax_opset11/) | ONNX Softmax/LogSoftmax/Hardmax frontend ignores opset <13 semantics | paper86 | fixed (2026-09-24) |
| [bug_003_scatter_reduction](tvm/bug_003_scatter_reduction/) | ONNX ScatterElements ignores `reduction` attribute, silently produces wrong results | paper86 | fixed (2026-09-24) |
| [bug_004_gather_negative_idx](tvm/bug_004_gather_negative_idx/) | ONNX Gather with negative indices reads out-of-bounds memory (garbage values) | paper86 | fixed (2026-09-24) |
| [bug_005_cumsum_axis](tvm/bug_005_cumsum_axis/) | CumSum ignores axis parameter, always reduces along axis 0 | paper86 | fixed (2026-09-24) |
| [bug_006_scatter_elements_cuda](tvm/bug_006_scatter_elements_cuda/) | scatter_elements / scatter_nd fail to compile for CUDA target | paper86 | fixed (2026-09-24) |
| [bug_007_isnan_isinf_not_implemented](tvm/bug_007_isnan_isinf_not_implemented/) | `R.isnan`, `R.isinf`, `R.isfinite` crash at build time | paper86 | fixed (2026-09-24) |
| [bug_008_topk_crash](tvm/bug_008_topk_crash/) | ONNX TopK operator crashes during `from_onnx()` — K tensor scalar extraction failure | paper86 | fixed (2026-09-24) |
| [bug_009_reorder_permute_concat_neg_axis](tvm/bug_009_reorder_permute_concat_neg_axis/) | `ReorderPermuteDimsAfterConcat` pass crashes with negative concat axis — missing index normalization | paper86 | fixed (2026-09-24) |
| [bug_010_dataflow_inplace_liveness](tvm/bug_010_dataflow_inplace_liveness/) | `DataflowUseInplaceCalls` corrupts concat input via incorrect liveness analysis — in-place buffer reuse on still-live value | paper86 | fixed (2026-09-24) |
| [bug_011_nan_propagation](tvm/bug_011_nan_propagation/) | `maximum`/`minimum`/`relu`/`clip` do not propagate NaN (IEEE 754 violation) — LLVM `maxss`/`maxps` semantics | paper86 | acknowledged (2026-09-24) |
| [bug_012_relu_sign_nan_propagation](tvm/bug_012_relu_sign_nan_propagation/) | Relax/ONNX `Relu`, `Sign` convert NaN to 0 instead of preserving it; `ReduceMax`/`ReduceMin` exhibit position-dependent NaN behavior — improper `fmax`/`fmin` semantics + comparison chains failing to propagate NaN | paper86 | fixed (2026-09-24) |
| [bug_013_batchnorm_legalize_training](tvm/bug_013_batchnorm_legalize_training/) | `LegalizeOps` lowering of `relax.nn.batch_norm` recomputes mean/variance from input data instead of using supplied `running_mean`/`running_var`, producing training-mode behavior under inference — repro shows max error ~60 vs ground truth | paper86 | fixed (2026-09-24) |
| [bug_014_cumsum_exclusive](tvm/bug_014_cumsum_exclusive/) | Relax/ONNX `CumSum` with `exclusive=1` hits a bare `AssertionError` in `CumSum._impl_v14` — `topi.cumsum`/`relax.op.cumsum` only implement the inclusive variant | paper86 | fixed (2026-09-24) |
| [bug_015_gridsample_5d_crash](tvm/bug_015_gridsample_5d_crash/) | Relax/ONNX `GridSample._impl_v16` unconditionally permutes grid from `[N,H,W,2]` to `[N,2,H,W]` and dispatches to 2D `image.grid_sample`, crashing on 5D volumetric inputs (`PermuteDims` expects 4 axes but tensor ndim=5) | paper86 | fixed (2026-09-24) |
| [bug_016_layernorm_bias_shape](tvm/bug_016_layernorm_bias_shape/) | Relax/ONNX `LayerNormalization` without optional bias synthesizes a zero bias of shape `data.shape[1]` instead of `gamma_shape`, causing dimension mismatch in `relax.nn.layer_norm` (breaks PyTorch transformers exported with `LayerNorm(bias=False)`) | paper86 | fixed (2026-09-24) |
| [bug_017_attention_symbolic_batch](tvm/bug_017_attention_symbolic_batch/) | `relax.op.nn.attention` fails to legalize when batch dim is a symbolic `tir.Var` — `_te_attention` builds two `Mul(B, num_head)` exprs, and `topi.nn.batch_matmul` compares them with Python `==` which returns a deferred `PrimExpr` instead of `True`, tripping the batch-dim assertion | paper86 | fixed (2026-09-24) |
