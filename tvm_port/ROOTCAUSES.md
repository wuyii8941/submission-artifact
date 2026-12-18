# TVM root-cause campaign — verified issue drafts

Target: TVM `main` @ `84657c01` (0.28.dev0, 2026-12-02), which is also the remote
`HEAD` at the time of the campaign, so every repro runs on the latest source.
Every draft was verified **2/2** in fresh processes by `check_drafts.py`
(extract the last `python` block, run it twice, match every `Output:` line).

| # | draft | mechanism | programs | stage | failing site | minimal trigger |
|---|-------|-----------|---------:|-------|--------------|-----------------|
| F02 | `drafts/F02_repeat_symbolic.md` | `F02_floordiv_array_int` | 240 | tvm_import | `base_fx_graph_translator.py:2474` → `manipulate.py:586` (`TileAttrs.repeats: Array<int>`) | dynamic length + `repeat((n + numel - 1) // numel)` |
| F05 | `drafts/F05_clamp_symbolic_max.md` | `F05_broadcast_primtype` | 131 | tvm_import | `base_fx_graph_translator.py:400` → `manipulate.cc:242` | `clamp(x, 0, x.size(0) - 1)` under dynamic shape |
| F13 | `drafts/F13_sort_0d.md` | `F13_gather_axis` | 54 | tvm_import | `base_fx_graph_translator.py:2598` → `manipulate.cc:2390` | `torch.sort` on a 0-D tensor |
| F14 | `drafts/F14_group_norm_no_affine.md` | `F14_shapeexpr_args` | 119 | tvm_import | `exported_program_translator.py:268-276` → `nn.py:2382` | `F.group_norm(x, g)` without weight/bias |
| F15 | `drafts/F15_batch_norm_dynamic.md` | `F15_int_cast` | 62 | tvm_import | `exported_program_translator.py:138` | `batch_norm` with a dynamic channel axis |
| F16 | `drafts/F16_max_pool3d_default_stride.md` | `F16_strides` | 50 | tvm_import | `base_fx_graph_translator.py:1693` → `nn.py:1210` | `F.max_pool3d(..., stride=None)` (export emits `[]`) |
| F30 | `drafts/F30_cuda_const_hash.md` | `F30_const_device_hash` | 682 | tvm_compile | `vm_build.py:73` → `src/ffi/extra/structural_hash.cc:363` | any CUDA-resident constant / buffer |
| T13 | `drafts/T13_const_named_dim.md` | `T13_nvrtc_const_as_param` | 5233 | tvm_compile | `exported_program_translator.py:2205-2215`, `:2108-2111` | `Dim.AUTO` pinned by a literal (`x.reshape(5, 1)`) → kernel parameter named `5` |
| F03 | `drafts/F03_squeeze_none_shape.md` | `F03_none_len` | 822 | tvm_import | `base_fx_graph_translator.py:2632` | `squeeze(x + full((15, 1)))` under dynamic shape (`shape_of → None`) |
| T02 | `drafts/T02_cat_empty_kernel.md` | `T02_verifymem_gpu_buffer` | 363 | tvm_compile | `verify_memory.cc:248` (fused `cat` without `T.Kernel`) | `torch.cat([x, tensor(0 elements)], 0)` |
| F04 | `drafts/F04_matmul_out_dtype.md` | `F04_op_call_missing_ty` | 201 | tvm_import | `exported_program_translator.py:1873-1877` | float64 `matmul` imported as float32 → mixed-dtype `layer_norm` |
| T14 | `drafts/T14_fp16_hyperbolic.md` | `T14_nvrtc_ident_undefined` | 104 | tvm_compile | `intrin_rule_cuda.cc:56-66` + `literal/cuda_half_t.h:320-323` | fp16 `sinh`/`cosh`/`tanh` → undefined `hsinh`/`hcosh`/`htanh` under NVRTC 13 |
| T18 | `drafts/T18_divzero_const.md` | `T18_divzero_const` | 80 | tvm_compile | `include/tvm/ir/prim/const_fold.h:253,256` | `x / 0.0` (float, valid → `inf`), `x / (1 - 1)` (int) |
| F17 | `drafts/F17_topk_0d.md` | `F17_index_bounds` | 48 | tvm_import | `src/relax/op/tensor/sorting.cc:199` (`out_shape[axis]` on rank 0) | `torch.topk` on a 0-D tensor |
| F10 | `drafts/F10_squeeze_symbolic.md` | `F10_reshape_convert` | 34 | tvm_import | `src/relax/op/tensor/manipulate.cc:1430-1438` (`int_len == nullptr` removable) | dynamic `squeeze` (axes from `squeeze.dims`) collapses to rank 0 |
| T24 | `drafts/T24_shape_slot_order.md` | `T24_vmshape_slot` | 33 | tvm_compile | `FuseOps` call placement (operand of `fused_full_add` bound later) → `vm_shape_lower.cc:514` | constant tensor + `.item()` scalar, constant evaluated first |
| F25 | `drafts/F25_chunk_dynamic_axis.md` | `F25_broadcast_shape` | 30 | tvm_import | sample-derived `split_with_sizes` sizes → `InferTypeSplit` `min(k, s)` clamp (`manipulate.cc:1292-1295`) → `manipulate.cc:278-286` | `chunk` on a `Dim.AUTO` axis, then `expand` to a static shape |
| T38 | `drafts/T38_empty_gather.md` | `T38_legalize_gather_0dim` | 27 | tvm_compile | `include/tvm/topi/transform.h:1530-1531` (`TVM_FFI_ICHECK_GE(indices_dim_i, 1)`) via `legalize_ops/manipulate.py:189` | `torch.gather` with a zero-length index axis |
| T12 | `drafts/T12_zero_row_matmul.md` | `T12_dlight_dom_nothing` | 21 | tvm_compile | `dl.gpu.Matmul` `compute_at` on an empty row/batch loop → `compute_at.cc:683` (`CalculateBlockVarDomain`) | `matmul` with zero rows, `(0, 2) @ (2, 10)` |
| T12c | `drafts/T12c_sym_groups.md` | `T12c_dlight_python_bool` | 10 | tvm_import | `nn.py:253` (`if groups <= 0`) on the symbolic `groups` from `_sym_size_int` (`base_fx_graph_translator.py:3167-3180`) | `F.conv2d(..., groups=x.shape[1])` under dynamic shapes |
| T40 | `drafts/T40_scan_0d.md` | `T40_dispatch_sort_indexerror` (bucket; see note) | 16 | tvm_compile | `dispatch_sort_scan.py:159-181` (shape index) and `topi/gpu/scan.py:669-676` → `topi/utils.py:535` (`swap` on an empty axis list) | `torch.cumsum` / `torch.cumprod` on a 0-D tensor |
| F24 | `drafts/F24_upsample_symbolic.md` | `F24_var_value` | 14 | tvm_import | `exported_program_translator.py:311-318` (`int(shape[i].value * scale_factor)`) | `F.interpolate(..., scale_factor=2.0)` under `Dim.AUTO` |
| C01 | `drafts/C01_cat_dtype_promotion.md` | new (found while localizing `F41`) | — | tvm_import | `_cat` (`base_fx_graph_translator.py:2112-2115`) → `manipulate.cc:393-400` | `torch.cat([float32, float16], 0)` |
| F20 | `drafts/F20_scalar_tensor_runtime.md` | `F20_value_scalar` | 8 | tvm_import | `_scalar_tensor` (`exported_program_translator.py:1396-1402`) → `relax.const` (`expr.py:578`) | `.item()` consumed by `xlogy` (decomposes to `prims.scalar_tensor` over a runtime scalar) |
| T35 | `drafts/T35_clamp_tensor_bounds.md` | `T35_legalize_equalcheck_shape` | 5 | tvm_import | `_clamp` (`base_fx_graph_translator.py:385`, `:400`) broadcasts the bound to `shape_of(x)` | `torch.clamp(x (5,24,1), min=lo (1,1,6))` |
| F18 | `drafts/F18_index_squeeze_unknown_ndim.md` | `F18_unknown_ndim` | 3 | tvm_import | `_index_tensor` axis-less `squeeze` (`base_fx_graph_translator.py:2363`) → `manipulate.cc:1443-1455` (unknown ndim) → `take` (`index.cc:127-129`) → `permute_dims` `NormalizeAxes` (`manipulate.cc:983`, `op_common.cc:179`) | `x[None, None, i, j].permute(...)` with symbolic input and index shapes (`F.unfold` decomposes to this) |
| T09 | `drafts/T09_zero_batch_reindex.md` | `T09_dlight_reindex` | 3 | tvm_compile | `dl.gpu.Matmul` `reindex` (`matmul.py:567`) → `GetScopeRoot(require_stage_pipeline=true)` (`cache_read_write.cc:2564`) → region cover rejects an empty loop (`state.cc:115-117`) | `baddbmm` with a zero batch (or zero `N`) |
| T11 | `drafts/T11_gemv_loop_unpack.md` | `T11_dlight_unpack` (+ `T10_dlight_fuse`) | 3 | tvm_compile | `gemv.py:324` four-loop unpack; same rule also `gemv.py:181` `fuse` on an annotated cache loop | `triu(x[0:1].expand(...), 2).sum(-1)` (five loops); annotated-loop case from a multi-matmul chain |
| T41 | `drafts/T41_group_norm_dynamic.md` | `T41_dlight_bind_compact_dataflow` | 3 | tvm_compile | `general_reduction.py:222` `bind` → `analysis.cc:277-289` (block is neither local complete nor local reduction) | `F.group_norm(x, 1, w, b)` with `Dim.AUTO` on batch and channel |
| F45 | `drafts/F45_slice_scatter_dtype.md` | `F45_slice_scatter_dtype` | 10 | tvm_import | `_slice_scatter` (`base_fx_graph_translator.py:2412`, emit `:2456-2458`) → `manipulate.cc:3198-3204` | `torch.slice_scatter` with `float32` data and `float16`/`float64` src |
| T31a | `drafts/T31a_bool_pad_value.md` | `T31_legalize_bool_value` (pad) | 2 | tvm_compile | `_constant_pad_nd`→`relax.op.nn.pad` (`base_fx_graph_translator.py:1788-1804`) → `topi/nn/pad.py:95-98` bool literal → `tvm-tirx/src/ir/expr.cc:974-977` | `F.pad(bool_x, (1,1), 'constant', 2.0)` |
| T31b | `drafts/T31b_sign_bool.md` | `T31_legalize_bool_value` (sign) + `T21_legalize_uint_negative` (folded) | 3 | tvm_compile | `topi::sign` (`include/tvm/topi/elemwise.h:210-224`) builds `-1` in the input dtype → bool range check (`tvm-tirx/src/ir/expr.cc:974-977`) / unsigned range check | `torch.sign` on a bool or `uint8`/`uint16` tensor |
| T25 | `drafts/T25_dup_symbolic_params.md` | `T25_tir_nested_def` | 2 | tvm_compile | `RemoveUnusedParameters` re-promotes a scalar PrimType param as a `param_<var>` shape param (`src/relax/transform/remove_unused_parameters.cc:85-110`; `FreeSymbolicVars` over the body alone, `type_analysis.cc:1431-1439`) → `FuseTIR` collects the same Var twice (`fuse_tir.cc:844-851`, `:885-893`) → `check_well_formed.cc:404-412` | dynamic 2-D→1-D reshape fused with `remainder(..., a.shape[0] + 1)` |

Verified by `check_drafts.py`: **36/36 ok / ok**.

## Dedup notes

- The seven are seven distinct root causes: one attribute-type limit (`tile`), two
  frontend type handling bugs (`broadcast_to` on `PrimType`, `None` in `ir.Call`
  args), two `int()`/shape-of bugs (`batch_norm`), one missing normalization
  (`stride=[]`), one compiler-side hashing limitation.
- `F30` masks other bugs: any module with a `.cuda()` buffer dies in the hash
  before its operators are translated (a `BatchNorm2d(4).cuda().eval()` module
  reproduces F30, not F15). Reproducers for the other frontend bugs therefore
  pass all tensors as inputs rather than module buffers.
- `F13` (0-D `sort`) and `T38_legalize_gather_0dim` (0-dim indices) are different
  triggers with the same op check; they should stay separate.
- `F02` and `F05` are both "symbolic-shape scalar leaks into a static-typed API",
  but the failing APIs and fixes differ, so they stay separate.
- `T14` and `T15_nvrtc_other` are both NVRTC compile failures, but `T14` is a
  missing half-math symbol in TVM's own prelude (deterministic, fp16 hyperbolic
  only) while `T15` needs its own error text before deciding whether it is the
  same mechanism; keep them apart until then.
- `T18` is a constant-folding robustness bug, unrelated to the frontend issues:
  `x / 0.0` is valid IEEE-754 code that PyTorch evaluates to `inf`, yet the
  folder asserts. The float (`fb`) and integer (`pb`) branches are the same
  mechanism (one file, same fix). The bucket's 80 programs all end at the same
  two checks (`include/tvm/ir/prim/const_fold.h:253,256`) but reach them from
  three construction sites: the user-level `x / 0.0`; `FoldIndices` while
  flattening an index of a zero-extent buffer
  (`3rdparty/tvm-tirx/src/tirx/transform/flatten_tensor.cc:275`, the
  `StmtSimplify` rep `1286`); and the GPU sort lowering
  `by_val = by % axis_mul_before` where `axis_mul_before` (a product of extents)
  is 0 (`python/tvm/topi/gpu/sort.py:70,116`, the `DispatchSortScan` rep `1946`).
  One assertion, one fix — counted once.
- `T25` also covers tf program `8921` (`.item()` → `_local_scalar_dense_1_dim`).
  Replayed on `84657c01` it reproduces the same `multiple nested definitions of
  variable` error in the same pass; after `FuseTIR`,
  `fused_tir_clip_cast1_add1_subtract_floor_mod1` carries
  `_local_scalar_dense_1_dim` twice — the same re-promotion of a scalar
  parameter (`t8921_probe2.py`). No extra mechanism is counted for it.
- `F17` as bucketed by the pilot mixed two signatures. Replaying its four
  representatives on the current tree (`replay_cand.py`) leaves exactly one
  import-stage failure — `topk` on a rank-0 tensor (`IndexError: Index 0 out of
  bounds 0`, `sorting.cc:199`). The two `OverflowError` reps (`5487`, `490`) now
  pass import and fail later in CUDA codegen with the `T13`-class
  constant-named/undefined-symbol signature (`int64_t 6`, `s50`); they are not
  a separate F17 mechanism and must not be counted twice. The fourth rep
  (`1720`) no longer crashes (`candidate_numeric`).
- `F06` is the **same root cause as F03**, one op later: under symbolic shapes a
  binary op between the input and a constant tensor with a literal leading
  extent produces `R.Tensor(dtype=..., ndim=2)` with no `ShapeExpr`, and
  `relax.op.reshape` then fails the "input has no shape" check. Verified with
  the identical trigger (`(x + full((15, 1))).reshape(-1)`, all dims
  `Dim.AUTO`). One issue (F03) covers both; the reshape site is evidence, not a
  second draft.
- `T15_nvrtc_other` dissolves on replay (no new mechanism): `648` →
  `Unsupported function types ['sym_float']`, `1815` →
  `Unsupported ... ['cummin.default']` (feature gaps, not crashes), `3336` →
  `identifier "htanh" is undefined` (= `T14`), `8649` → `int64_t 11` + `s67`
  in the kernel signature (= `T13`).
- `F19_index_broadcast` does not reproduce: `2065` passes on replay, and `2141`
  is invalid in eager (`torch.cummin(..., dim=None)`), so its recorded import
  error cannot be a legitimate program. Dropped.
- `T12c_dlight_python_bool` is misnamed by its bucket note: the vast majority of
  the signature is the *frontend*, not DLight. Only `4894` reproduces, and the
  failing code is `relax.op.conv2d`'s `if groups <= 0:` evaluating a symbolic
  `groups` (from `aten.sym_size.int`, `_sym_size_int`). `2828` is
  `Unsupported ['var_mean.correction']`, `3641` is invalid in eager, and `6533`
  drifted into the `T13` constant-named-parameter kernel (`int64_t 9`,
  undefined `cse_*`). Two other new compile signatures appeared while reducing
  and are queued, not counted here: `identifier "s53" is undefined` (literal
  `groups` + dynamic shapes) and `emit_te now only supports Tensor that has
  ShapeExpr shape` (from `T38`'s `324`).
- The `emit_te now only supports Tensor that has ShapeExpr shape` signature is
  the same root cause as `F03`, not a new one. Both witnesses lose the shape
  where an extent that cannot be proved equal to a literal is discarded:
  - `6220`: `torch.maximum(torch.full((1, 30), v, float32), x_fp16)` with `x`
    fully dynamic imports as `R.Tensor(dtype="float32", ndim=2)`
    (`InferBinaryBroadcastShape` → `kUnknown`, `InferTypeBroadcast` fallback,
    `op_common.cc:147` / `binary.cc:126`), and `F.silu` aborts in
    `emit_te` (`utils.py:235`).
  - `324`: `torch.cat([torch.full((5, 1, 2), v, float16), x], dim=2)` imports as
    `R.Tensor(dtype="float16", ndim=3)` (`InferTypeConcat` fallback,
    `manipulate.cc:474-485`); `R.concat` is then refused by `CodeGenVM` and a
    downstream `gather_elements` aborts in `_gather_elements`
    (`legalize_ops/manipulate.py:188-189`).
  The `F03` draft now cites both. Both programs are only valid at the sample
  extent, so the issue asks for an explicit inference diagnostic rather than
  the shape-less type.
- `T20_legalize_const_int` dissolves: neither representative raises
  `Expect value to be constant int` on the current tree. `1601` now stops at import with
  `TypeError: object of type 'NoneType' has no len()` (the `F03` shape-loss family) and
  `6607` reaches CUDA codegen and dies in the `T13`-class signature
  (`matmul1_kernel(..., int64_t 11, ...)` → `error: expected a ")"`).
- `T26_staticplan_small_overlap` dissolves: neither representative reaches
  `StaticPlanBlockMemory` on the current tree (`2896` is
  `Unsupported ['special_chebyshev_polynomial_t.default']`, `8892` is invalid in eager:
  `masked_fill()` with a `None` value). Note that the recorded failure was a
  `ValueError` from a `TVM_FFI_CHECK` in the constant-packing path, not an internal
  assertion, so a clean diagnostic already exists if it is hit again.
- `F23_var_array_int` dissolves: none of the three representatives reaches the
  `Cannot convert from type Array[...] to Array<int>` conversion on the current tree.
  `656` and `1915` stop earlier at `Unsupported function types`
  (`cummin.default` + `prod.dim_int`; `prod.dim_int` + `remainder.Scalar_Tensor`) and
  `1118` fails during program generation (`gen_failed`, `IndexError`), not in TVM. The
  same conversion for `relax.tile` repeats is already covered by `F02`, and none of these
  sources uses `repeat`/`tile`/`split`/`reshape`.
- `F11_storage_offset_symbolic` dissolves: `2080` now passes and `2667` is invalid in
  eager (`The size of tensor a (8) must match the size of tensor b (6)`). The recorded
  message is also raised by PyTorch itself (`Tensor.storage_offset()` on a symbolic
  tensor), not by TVM.
- `T35_legalize_equalcheck_shape` reduces to `2458`: `2706` passes and `3107` drifts to
  the `T13`-class CUDA codegen failure. The live mechanism is `_clamp`'s explicit
  `broadcast_to(a_min, self.shape_of(x))` / `broadcast_to(a_max, ...)`
  (`base_fx_graph_translator.py:385`, `:400`): PyTorch broadcasts `x` and the bound to
  their *common* shape, so `clamp(x (5,24,1), min=lo (1,1,6))` must yield `(5,24,6)`, but
  the frontend broadcasts `lo` to `(5,24,1)` and the op rejects it. Static shapes fail at
  import with the `broadcast_to expects the input tensor shape is broadcastable` error;
  dynamic shapes hide the literal 1, pass the op-level check, and fail in topi's
  `EqualCheck` (`include/tvm/topi/broadcast.h:62`). Not a duplicate of `F25`: no `chunk`
  or sample-derived section size is involved, and the elementwise path
  (`torch.maximum(x, lo)`) already broadcasts correctly.
- `T46_group_conv_symbolic` dissolves: `5544` now passes and `5606` is invalid in eager
  (`must be real number, not NoneType`), so the symbolic-group divisibility assertion is
  not reachable from a valid program on the current tree.
- `T45_crossthread_reduction` dissolves: the only representative (`2372`) stops at
  `Unsupported hw_dtype` and never reaches `LowerCrossThreadReduction`.
- `F47_gather_elements_int64` dissolves: the only representative (`4897`) now stops at
  `Unsupported ['amin.default', 'amax.default']`, and the recorded dtype restriction is
  not a valid-program bug — PyTorch itself accepts only `int32`/`int64` indices for
  `gather` (`uint8`/`int16` raise `gather(): Expected dtype int32/int64 for index`), while
  `R.gather_elements` accepts the `int#` family, so the `uint8` case in the bucket was
  already invalid in eager.
- `T22_legalize_momentum` dissolves: both representatives are invalid in eager on the
  current tree (`1734` raises `unsupported operand type(s) for %: 'Tensor' and 'NoneType'`
  and `7165` trips a device-side CUDA assert during its own eager build), so the recorded
  "torch accepts momentum outside [0, 1]" premise cannot be checked against a valid
  program. The failure was also a `ValueError`-style `AssertionError` with a clear message,
  not an internal crash.
- `F26_broadcast_ndim` dissolves: neither representative reaches `broadcast_to`
  (`2192` is invalid in eager, `logcumsumexp(dim=None)`; `5615` is
  `Unsupported hw_dtype`). The `min(1, s)`-typed `chunk` section in `F25` is the only
  reproduced producer of a `broadcast_to` rank/shape rejection documented so far.
- `F41_none_size` is not a TVM bug: `876`'s `AttributeError: 'NoneType' object has no
  attribute 'size'` happens entirely inside PyTorch. The traceback leaves
  `from_exported_program` and enters `exported_program.run_decompositions()`
  (`exported_program.py:1611` → `_decompose_exported_program` → `_aot_export_joint`
  → `collect_metadata_analysis` → fx interpreter → `_guards_fn` →
  `torch/_dynamo/external_utils.py:215`), and calling `ep.run_decompositions()` alone, with
  no TVM involved, fails identically. The TVM frontend only reaches it because
  `run_ep_decomposition` defaults to `True`. `7785` drifts to the `T13`-class CUDA codegen
  failure. With `run_ep_decomposition=False` the same program instead exposes a real
  frontend bug (`C01`): `torch.maximum(float32, float16)` produces float32, and the
  following `torch.cat` over float16 and float32 operands is rejected by `R.concat` even
  though PyTorch promotes it.
- `C01_cat_dtype_promotion` is a new valid-program issue found while localizing `F41`:
  `torch.cat([float32, float16], 0)` returns float32 in eager and exports with the mixed
  dtypes, but `_cat` emits `relax.op.concat` with no promotion and the op rejects the
  dtypes. The frontend already promotes binary operands through
  `_promote_common_dtype`/`promote_binary_op_args`, so the same helper covers `cat`.
- `F44_importer_param_shape_none` is the `F03` root cause, not a separate one: in both
  live programs the shape-less tensor is an *op result* from a literal-extent constant
  against a symbolic input, and the frontend then reads a shape it does not have.
  `2392`: `torch.minimum(x, torch.full((202, 5), v))` → `R.Tensor(dtype, ndim=2)` →
  `_embedding_impl`'s `weight.ty.shape.values[-1]` (`base_fx_graph_translator.py:1524`)
  raises `AttributeError`; `2679`:
  `torch.addmm(x, torch.full((16, 9), v), torch.full((9, 5), v))` → shape-less bias
  broadcast → `_batch_norm`'s `self.shape_of(x)[1]` (`exported_program_translator.py:138`)
  raises `TypeError`. `1636` is `Unsupported ['logcumsumexp.default']`. The two sites are
  now cited in the `F03` draft under the "treat an unknown shape as cannot-validate" fix.
- `F20_value_scalar` reduces to `2007`; `69` drifted to the `F03` root cause
  (`emit_te ... ShapeExpr shape`). The live mechanism is `_scalar_tensor`: after the
  default `run_decompositions()` rewrites `aten.xlogy.Scalar_Self` into
  `prims.scalar_tensor.default(aten._local_scalar_dense(x))` + `aten.log`/`aten.mul`, the
  handler passes the 0-D Relax value to `relax.const`, which only accepts Python/numpy
  constants. A literal scalar (`xlogy(3.0, x)`) imports; `run_ep_decomposition=False`
  turns the crash into `Unsupported ['xlogy.Scalar_Self']`, so no path supports it.
  Distinct from `F03`: nothing loses its shape here — the operand is a valid 0-D tensor
  that the handler wrongly treats as a constant.
- `F21_padding` dissolves: the two representatives no longer raise `padding must contain
  N values` (`10` now imports and drifts to the `T13`-class `int64_t 7` /
  `expected a ")"` CUDA codegen failure, `8150` is `Unsupported hw_dtype`), and no valid
  padding program reproduces the check: `F.pad` with 2/4/6 values on 3-D/4-D/5-D inputs
  (constant and reflect, static and `Dim.AUTO`), `max_pool2d`/`avg_pool2d` with
  `padding=1` and `(1, 1)`, `max_pool3d`, and `conv2d`/`conv3d` with `padding=1` all
  import. The only failing input is an odd-length `pad` list, which PyTorch itself
  rejects at export (`Padding length must be divisible by 2`).
- `F09_matmul_scalar` dissolves: a scalar operand is invalid in PyTorch itself
  (`torch.matmul` requires both arguments to be at least 1-D), so no valid program can
  reach the frontend's `Matmul operands must not be scalar` check. On replay the four
  representatives are `5361` (passes), `9068` (`gather(): Expected dtype int32/int64 for
  index`, invalid in eager), `9239` (`masked_fill()` with a `None` value, invalid in
  eager) and `4428` (`Unsupported ['logcumsumexp.default', 'cummax.default']`). Nothing
  reproduces; the bucket came from programs that fail earlier under a stricter eager
  check.
- `F24_var_value` reduces to `7574`: `445` is `Unsupported ['_unique2.default']` and
  `1658` is invalid in eager (`'NoneType' object cannot be interpreted as an integer`).
  The live mechanism is `_upsample_impl` computing `int(shape[i].value * scale_factor)`
  from the *sample* extents (`exported_program_translator.py:311-318`), which raises on a
  symbolic `Var`. The explicit-`size` path and static export both work, and
  `relax.image.resize2d` accepts symbolic `size` (`image.py:32`,
  `resize.cc:215-221`; a hand-built `resize2d(x, size=(h*2, w*2))` compiles), so the fix
  is a symbolic size expression rather than a new operator capability. Same *pattern* as
  `F25`'s `_chunk` `.value` path (frontend reads a static extent off a symbolic shape),
  but a different function, op and remedy; not the same root cause.
- `T40_dispatch_sort_indexerror` is the only bucket whose live reproduction led to a new
  valid-program issue rather than a duplicate. On replay, `117` is
  `Unsupported ['_unique2.default']`, `5079` is `Unsupported hw_dtype`, `6260` is the
  `F03` shape loss, and only `387` reproduces `IndexError`. `387` itself is an `F10`
  case: its `squeeze(unsqueeze(x, 0))` imports as
  `R.squeeze(lv, axis=[0, 1, 2, 3])` on a rank-4 tensor, which becomes rank 0, and the
  following `R.cumsum(axis=2)` reaches `topi.utils.swap` with `ndim == 0`. But the same
  crash site is reachable from a *valid* program with no squeeze involved:
  `torch.cumsum(torch.tensor(3.0), dim=0)` is accepted by eager PyTorch and by
  `torch.export` (likewise `dim=-1`, and `cumprod`), imports as `R.cumsum` on
  `R.Tensor(())`, and fails in the scan dispatcher/topi because both assume rank >= 1.
  That valid-program failure is filed as `T40`; `387` is cited as evidence in the
  `F10` note, not double-counted.
- `F22_opaque_pyobject` does not reproduce on the current tree: on replay `1041`,
  `5461`, and `7865` stop earlier at `Unsupported function types`
  (`amax`/`remainder.Scalar_Tensor`/`_unique2`/`cummin`) and `3035` at
  `unsupported hw_dtype`. No `OpaquePyObject` conversion error remains. Dropped.
- `F27_concat_ndim` and `F40_gather_rank` are both downstream manifestations of
  the `F10` root cause (`relax.op.squeeze` removing symbolic axes), not separate
  bugs:
  - `torch.squeeze(x)` on a `Dim.AUTO` tensor is imported as
    `R.squeeze(x, axis=[<all dims>])` and returns rank 0. Consequence in `103`:
    `torch.cat([rank3, squeeze(rank4)])` → `Concat ... ndim 3 and 0`.
  - The same rank-0 squeeze result as a gather index gives `45`:
    `GatherElements ... data rank is 1 while indices rank is 0`; and when it
    feeds `index_select` first, `take` returns rank 1 and `1466` reports
    `data rank is 1 while indices rank is 2`. Verified directly: `squeeze((s,1))`
    imports as `R.Tensor(())`, and `squeeze((s,14,3,1))` as rank 0.
  - `9801` passes on replay; `7752` drifted to the `T13`-class CUDA codegen
    failure (`cse_*` undefined), not the gather check. Evidence programs are
    cited in the `F10` draft, not counted as new issues.
- `T12_dlight_dom_nothing` reduces to `9632`; `1649` is invalid in eager
  (`'NoneType' object cannot be interpreted as an integer`) and `3069` is
  `Unsupported function types ['prod.dim_int', 'sym_max', 'truediv']`. The
  minimal trigger is a zero-row/zero-batch matmul, and DLight's `Matmul` rule
  is the aborting pass (`Matmul` FAIL, all other rules OK). A zero-**N** matmul
  fails earlier in the `T18` integer divide-by-zero fold — same mechanism as
  `T18`, not a second `T12` case.
- `T38_legalize_gather_0dim` also reduces to one replay-stable mechanism: `6707`
  (`Check failed: indices_dim_i >= 1 (0 vs. 1)`). `5956` is `Unsupported
  function types ['var_mean.correction', 'remainder.Scalar_Tensor',
  'amin.default']` (feature gaps), and `324` drifted to a different compile
  failure, `AssertionError: emit_te now only supports Tensor that has ShapeExpr
  shape`, which has no existing bucket and is queued as a new candidate.
- `F25_broadcast_shape` as bucketed by the pilot contained one real mechanism.
  On replay, `1620` and `5046` are invalid in eager (`cumprod(..., dim=None)` /
  a `None` dim), and `8742` is `Unsupported function types ['prod.dim_int']`
  (a feature gap, not a crash); only `8430` reproduces the `broadcast_to`
  error. The mechanism has two symptoms from the same static-extent
  assumption: with the default `run_ep_decomposition=True`, torch's
  `chunk` decomposition bakes the sample extent into `split_with_sizes`
  sizes and the section type becomes `min(1, s)`, which `broadcast_to`
  cannot accept; with `run_ep_decomposition=False`, `_chunk` reads
  `x_shape[dim].value` off the symbolic extent and raises
  `AttributeError: 'Var' object has no attribute 'value'`. One issue covers
  both; the `min(1, s)` type is the evidence, not a second draft.
- `T24` is a compiler-side ordering bug, not an importer one: `FuseOps` emits a
  fused call at the position of the group's tensor binding while the call also
  reads a `match_cast`-bound shape var that is bound later; only that ordering
  reproduces, which is why the same expression with the operands swapped
  compiles. Verified pass-by-pass (`LegalizeOps` →
  `AnnotateTIROpPattern` → `FoldConstant` → `FuseOps`).

- `T21_legalize_uint_negative` is folded into `T31b`: both are `topi::sign`
  building `MakeConst(x_type, -1)` in the input dtype. The only difference is
  which constructor rejects the literal (`bool` range check vs. unsigned range
  check). One draft covers both, and its repro prints both errors.
- `T10_dlight_fuse` is folded into `T11`: same DLight GEMV rule, same
  too-weak applicability check. The `T10` program dies at `gemv.py:181`
  (`sch.fuse(*cache_loops[-2:])` on an annotated cached-read loop →
  `loop_transformation.cc:250`), the `T11` program at `gemv.py:324`
  (four-loop unpack). The draft documents both crash sites; the verified repro
  is the five-loop unpack.
- `T09_dlight_reindex`: with a zero-extent loop the region-cover analysis
  returns `Nothing` for the producer region, `ProducerCoversConsumer` rejects
  it (`state.cc:115-117`), the enclosing block is classified as not a stage
  pipeline, and the `Matmul` rule's first `reindex` aborts. It needs a
  consumer in the scope: `baddbmm`/`addmm` keep the add block; a plain `bmm`
  with a zero batch passes `reindex` and reaches `T12` instead.
- `T41_dlight_bind_compact_dataflow`: dynamic `group_norm` (symbolic batch and
  channel). The symbolic extent makes the reduction block fail the local
  reduction condition, so `general_reduction.py:222` `bind` rejects it; the
  same module with static shapes compiles.

## Controls (all executed)

| bug | fails | passes |
|-----|-------|--------|
| F02 | symbolic repeat count | static shape; constant repeat factor |
| F05 | `SymInt`-derived bound | Python float bound; 0-dim tensor bound as input |
| F13 | 0-D sort | 1-D sort (dim 0) |
| F14 | no weight/bias | weight+bias supplied as inputs |
| F15 | dynamic channel axis | fully static batch_norm |
| F16 | `stride=None` | explicit stride tuple |
| F30 | CUDA constant | CPU constant |
| F25 | `chunk` on a `Dim.AUTO` axis + static `expand` | static chunk+expand; `chunk` on a dynamic axis without a downstream broadcast |
| T38 | zero-length index axis in `gather` | index axis of length 1 |
| T12 | zero-row / zero-batch matmul | `(2, 2) @ (2, 10)`, `(1, 2, 2) @ (1, 2, 10)`, zero-K matmul |
| T12c | `groups=x.shape[1]` under `Dim.AUTO` | static export of the same module; literal `groups=8` |
| T40 | 0-D `cumsum` (`dim=0`, `dim=-1`) and 0-D `cumprod` | 1-D/2-D/3-D `cumsum` on every valid axis; a 1-element 1-D input |
| F24 | `interpolate(scale_factor=...)` on a dynamic spatial dim (`2` or `2.0`) | static export of the same module; `interpolate(size=(9, 23))` under dynamic shapes |
| C01 | `cat` over float32 + float16 | same-dtype `cat`; mixed-dtype `a + b` (binary promotion works) |
| F20 | `.item()` consumed by `xlogy` (`prims.scalar_tensor` over a runtime scalar) | literal `xlogy(3.0, x)` imports |
| T35 | tensor `min`/`max` that broadcasts `x` up (`x (5,24,1)`, bound `(1,1,6)`) | scalar bounds; bound shaped like `x`; `torch.maximum(x, lo)` |
| F18 | symbolic input and index shapes for `x[None, None, i, j].permute(...)` (`F.unfold` decomposes to it) | static export; dynamic input with static index tensors |
| F45 | `slice_scatter` with `float32` data and a `float16`/`float64` src | same-dtype `slice_scatter`; the assignment `y[1:3] = s` (the functionalized `aten.copy` casts first) |
| T31a | bool pad value `2.0` / `-1.0` | bool pad value `0.0`/`1.0`; non-bool dtypes with any value |
| T31b | bool and unsigned (`uint8`/`uint16`) `sign` | signed int / float `sign` |
| T09 | zero-batch and zero-`N` `baddbmm` | batch 1/2; zero-`K` `baddbmm` |
| T11 | `expand` fused into `triu`+`sum` (five loops); annotated cache-read loop | `triu`+`sum` without expand; `expand`+`sum` without `triu` |
| T41 | dynamic-shape `group_norm` (`Dim.AUTO` on batch and channel) | static-shape `group_norm` |
| T25 | fused group with a scalar param plus a compound dynamic dim (`flat = b.reshape(-1)`, then `remainder(flat + 1, a.shape[0] + 1)`) | static shapes; the same expression without the second fusable op; dynamic extents that appear as plain tensor dims |

## Queue (next batch, by program count)

Resolved: `T13` (5233), `F03` (822), `T02` (363), `F04` (201), `F14` (104),
`T18` (80), `F17` (48), `F10` (34), `T24` (33), `F25` (30), `T38` (27),
`T12` (21), `T40` (16), `F24` (14), `T12c` (10), `F20` (8), `T35` (5),
`T09` (3), `T11` (3), `T41` (3), `T31b` (3), `T31a` (2), `T42` (2), `T34` (2),
`T33` (2), `T25` (2);
plus the new `C01` (no bucket) found while localizing `F41`. Dissolved by replay: `T15` (39 → T14/T13/unsupported),
`F19` (39 → not reproducible), `F06` (38 → same root cause as `F03`),
`F09` (13 → invalid in eager; no reproduction),
`F21` (13 → no reproduction; all valid padding forms import),
`F23` (10 → no reproduction; two `Unsupported`, one `gen_failed`),
`F26` (8 → no reproduction; one invalid in eager, one `hw_dtype`),
`T22` (7 → both invalid in eager on the current tree),
`F47` (6 → no reproduction; torch has the same int32/int64 index restriction),
`T20` (8 → no reproduction; drifted to `F03`-family `len(None)` and the `T13` codegen bug),
`F11` (5 → one passes, one invalid in eager; the message is PyTorch-side),
`T45` (4 → no reproduction; stops at `Unsupported hw_dtype`),
`T46` (4 → no reproduction; `5544` passes and `5606` is invalid in eager (`must be real number, not NoneType`)),
`F41` (8 → PyTorch-side `run_decompositions` failure; led to new issue `C01`),
`T26` (8 → no reproduction; one `Unsupported`, one invalid in eager),
`F44` (13 → same root cause as `F03` via `embedding`/`batch_norm` shape reads),
`F12` (2 → same root cause as `F10` via dynamic `squeeze`; the rank-0 result is
rejected by the next `permute` with `PermuteDims ... ndim is 0`),
`T12b` (1 → `Unsupported ['cummin.default']`, a feature gap), `F22` (20 → no
reproduction; unsupported/hw_dtype), `F27` (19 → `F10` root cause via
`squeeze`), `F40` (18 → `F10` root cause via `squeeze`), `emit_te
ShapeExpr shape` (2 → `F03` root cause via binary broadcast and `concat`).

OATest buckets (`candidates.json` keeps `programs: 0` for every one of them;
the failing `e3` programs are written in the pre-`tvm-tirx` script dialect and do
not parse on `84657c01`):

- `OA4` (24) — reachable from a well-formed module and **already reported
  upstream**: `#20499` (open; older closed report `#17210`). Re-verified here on
  `84657c01`: `MergeCompositeFunctions` builds the partition from `main` alone
  (`merge_composite_functions.cc:551-555`), but `MakeGroupedFunctions` defaults
  `entry_function_names` to empty, so `OperatorFusor::Transform` walks every global
  Relax function (`fuse_ops.cc:840-856`) and `GetGroupFromVar` aborts on the first
  binding var of any other function (`fuse_ops.cc:1062-1075`). Minimal trigger: a
  module with `main` plus any second Relax function that has a dataflow binding
  (`Variable <v> could not be found in any group`); a module with only `main`, with
  the helper marked `Primitive`, or with a helper that has no dataflow block
  passes. Evidence: `oa4_probe1.py`–`oa4_probe3.py`. No new draft filed.
- `OA2` (37), `OA3` (17), `OA5` (9), `OA8` (1) — counted from the well-formed
  analysis (14 clusters / 267 programs across the eight OATest mechanisms;
  RESULTS.md §6), but no minimal repro is retained (`candidates.json` keeps
  `programs: 0`). The failure sites are present on `84657c01`; each was matched
  against the campaign's own traceback: `Inconsistent tensors` at
  `src/relax/transform/fuse_tir.cc:394` (FuseTIR inside `tvm.compile`; an earlier
  attribution to AlterOpImpl/DCE was wrong); `TypeBaseCheck` at
  `src/relax/script/ir_builder/ir.cc:274` (the script builder, hit before any
  pass — matching the 17-program representative's empty pass log; not
  `RealizeVDevice`); `Do not have a default for` at
  `include/tvm/relax/expr_functor.h:199`, which prints the type key
  `ir.DataTypeImm`; `Cannot convert from type` at
  `3rdparty/tvm-tirx/3rdparty/tvm-ffi/include/tvm/ffi/any.h:473` (the FFI attr
  cast; `gradient.cc` itself holds no conversion).
- `OA6` (4), `OA7` (3) — counted from the same analysis. `OA6`'s guard is
  `exec_builder.cc:76` ("already declared in a different kind"); `OA7`'s recorded
  `Check failed: (var_binding)` is `gradient.cc:135`, where the `Gradient`
  checkpoint collector assumes every binding is a `VarBinding`, hit by the
  generated program's legal `R.match_cast` bindings (`gradient.cc` carries a TODO
  for other binding kinds) — not `BindParams`, and not the `block_builder.cc:273/283`
  guard. Caveat: `OA6` fires only when one symbol is registered under two kinds,
  so its status as a valid-program bug is weaker than the other seven.

Next: `T18`'s second failure site (`flatten_tensor.cc` `FoldIndices` vs `sort.py`
`index % extent`) — add it to the dedup notes without touching the draft; then the
non-dtype numeric warnings (`RESULTS_TVM_10K.md` §7.2).
