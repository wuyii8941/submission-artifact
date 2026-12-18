# Root causes, PyTorch arms A / B / C / D / OATest, three seeds (2026, 173173/173, 941941/941)

Same unit, pipeline and catalogue as `main_eval_v1/analysis/rootcause/rootcauses_main.md`:
candidates are minimized cluster representatives (one per reproduced non-benign triage
cluster); each candidate is adjudicated by the seed-2026 pipeline (stage-1 ablations,
stage-2 `inductor_emul`, targeted mechanism ablations gb/noceil/rem/hs, ubcheck, and the
seed-2026 rule cascade; crash signatures matched to the M catalogue). Seed 2026 values are
from `main_eval_v1/analysis/rootcause/rootcauses_main.json`; seeds 173173/941941 (and 173/941
for OATest) are the seed-repeat redo. WhiteFox has only seed 2026 (not re-run in seed-repeat).

Metric definitions:
- `candidates`: minimized cluster representatives of the group (finding-level dedup: one per
  reproduced non-benign triage cluster).
- `in real RCs`: candidates confirmed as real bugs and assigned to an M root-cause id (not deduped).
- `distinct real RCs`: number of distinct M root-cause ids (bug-level dedup; members of the
  same root cause count once; union rows = size of the union of M ids).

## Per-arm, per-seed counts

| arm | seed | candidates | in real RCs | distinct real RCs | class 1 | class 2 | rejected | uncounted (unmatched) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pt_A | 2026 | 579 | 9 | 6 | 4 | 2 | 575 | 0 |
| pt_A | 173173 | 569 | 7 | 4 | 3 | 1 | 555 | 11 |
| pt_A | 941941 | 587 | 10 | 5 | 3 | 2 | 575 | 9 |
| pt_A | **3-seed union** | 1735 | 26 | 7 | 5 | 2 | 1705 | 20 |
| pt_B | 2026 | 904 | 163 | 21 | 16 | 5 | 834 | 0 |
| pt_B | 173173 | 1206 | 311 | 12 | 10 | 2 | 919 | 80 |
| pt_B | 941941 | 1184 | 267 | 13 | 10 | 3 | 917 | 83 |
| pt_B | **3-seed union** | 3294 | 741 | 25 | 19 | 6 | 2670 | 163 |
| pt_C | 2026 | 611 | 113 | 41 | 29 | 12 | 587 | 0 |
| pt_C | 173173 | 628 | 76 | 24 | 19 | 5 | 563 | 75 |
| pt_C | 941941 | 627 | 82 | 24 | 18 | 6 | 562 | 67 |
| pt_C | **3-seed union** | 1866 | 271 | 42 | 30 | 12 | 1712 | 142 |
| pt_D | 2026 | 699 | 136 | 43 | 31 | 12 | 651 | 0 |
| pt_D | 173173 | 696 | 103 | 25 | 20 | 5 | 651 | 79 |
| pt_D | 941941 | 711 | 100 | 25 | 19 | 6 | 633 | 101 |
| pt_D | **3-seed union** | 2106 | 339 | 45 | 31 | 14 | 1935 | 180 |
| pt_OAT | 2026 | 214 | 10 | 5 | 3 | 2 | 205 | 0 |
| pt_OAT | 173 | 229 | 9 | 5 | 3 | 2 | 191 | 30 |
| pt_OAT | 941 | 215 | 5 | 4 | 3 | 1 | 191 | 19 |
| pt_OAT | **3-seed union** | 658 | 24 | 5 | 3 | 2 | 587 | 49 |
| WF | 2026 (only seed) | 241 | 9 | 9 | 6 | 3 | 235 | 0 |
| union A+B+C+D+OAT (3-seed) | **union** | | | 62 | | | | |
| union incl. WF (2026) | **union** | | | 68 | 44 | 24 | | |

## Rejected candidates by reason (three seeds pooled per arm)

| reason | pt_A | pt_B | pt_C | pt_D | pt_OAT | WF |
|---|---:|---:|---:|---:|---:|---:|
| precision noise: compiled-vs-eager within 4x eager 1-ulp input-perturbation spread | 837 | 1069 | 525 | 552 | 98 | 41 |
| precision noise (within eager 1-ulp spread, or passes under emulate_precision_casts) | 91 | 398 | 189 | 190 | 246 | 9 |
| low-precision accumulation/rounding difference (compiled closer to true value or fp16 range overflow) | 6 | 88 | 35 | 64 | 34 | 1 |
| precision: cancellation on identical/constant values amplified (rsqrt(eps), near-zero divisor) | 42 | 87 | 19 | 22 | 0 | 0 |
| ties in sort/argsort/topk/argmax/cummax/median/mode | 575 | 265 | 64 | 108 | 1 | 1 |
| integer UB (div/mod by zero, shift out of range) | 0 | 323 | 151 | 155 | 0 | 0 |
| integer overflow / out-of-range float->int cast | 103 | 64 | 171 | 158 | 4 | 1 |
| NaN/inf comparison artifact | 28 | 57 | 221 | 253 | 10 | 4 |
| RNG difference (passes with fallback_random) | 0 | 0 | 1 | 0 | 0 | 161 |
| invalid input | 3 | 2 | 5 | 9 | 0 | 1 |
| not reproduced 2/2 in fresh processes | 4 | 27 | 11 | 17 | 37 | 1 |
| eager backend also fails (uninitialized memory etc.) | 0 | 6 | 52 | 46 | 154 | 12 |
| harness artifact | 0 | 4 | 6 | 10 | 0 | 0 |
| explicitly unsupported feature (NotImplementedError NYI) | 0 | 0 | 3 | 3 | 0 | 0 |
| unconfirmed: could not be reduced to a standalone torch-only repro (not counted, listed in caveats) | 0 | 0 | 0 | 0 | 1 | 0 |
| integer overflow (triage label benign?:integer_wraparound; not minimized) | 16 | 268 | 99 | 88 | 2 | 0 |
| ties in sort/topk/argmax (triage label benign:tie_sensitive_index; not minimized) | 0 | 12 | 160 | 260 | 0 | 3 |

## Unique to arm and overlaps (3-seed union per arm; WF = 2026 only)

- unique to pt_A (1): M38
- unique to pt_B (4): M18, M22, M23, M50
- unique to pt_C (4): M02, M62, M66, M67
- unique to pt_D (6): M17, M41, M49, M54, M63, M65
- unique to pt_OAT (4): M29, M34, M59, M60
- unique to WF (6): M11, M20, M43, M48, M55, M58
- pt_A&pt_B (6): M15, M30, M36, M40, M56, M57
- pt_A&pt_C (4): M30, M36, M40, M56
- pt_A&pt_D (4): M30, M36, M40, M56
- pt_A&pt_OAT (0): -
- pt_A&WF (0): -
- pt_B&pt_C (16): M07, M14, M19, M24, M25, M27, M28, M30, M33, M36, M40, M42, M44, M47, M56, M68
- pt_B&pt_D (17): M07, M08, M14, M24, M25, M27, M28, M30, M33, M36, M40, M42, M44, M47, M51, M56, M68
- pt_B&pt_OAT (1): M31
- pt_B&WF (1): M27
- pt_C&pt_D (37): M01, M03, M04, M05, M06, M07, M09, M10, M12, M13, M14, M16, M21, M24, M25, M26, M27, M28, M30, M32, M33, M35, M36, M37, M39, M40, M42, M44, M45, M46, M47, M52, M53, M56, M61, M64, M68
- pt_C&pt_OAT (0): -
- pt_C&WF (3): M06, M12, M27
- pt_D&pt_OAT (0): -
- pt_D&WF (3): M06, M12, M27
- pt_OAT&WF (0): -

## Root causes across three seeds

Cells are member counts per arm/seed (full member id lists in `ROOTCAUSES_PT_ABCDOAT.json`).

| id | class | kind | component | pt_A | pt_B | pt_C | pt_D | pt_OAT | WF (2026) | mechanism | repro | confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| M01 | 1 reported | crash | AOTAutograd |  |  | 2026:3, 173173:3, 941941:3 | 2026:2, 173173:3, 941941:3 |  |  | torch.inference_mode() entered inside a compiled function returning a view: AOTAutograd tries to set version_counter on an inference tensor ('Cannot set version_counter for inference tensor'). | repro/M01.py | high |
| M02 | 1 reported | crash | AOTAutograd (sgn on real tensors) |  |  | 2026:1 |  |  |  | torch.sgn on a grad-requiring real tensor produced by linear/mm (or a view) breaks AOTAutograd: the sgn backward/functionalization mixes real and fake tensors ('Please convert all Tensors to FakeTensors first ...'; variant: 'copy_() on an invalid python storage'). | repro/M02.py | high |
| M03 | 1 reported | wrong result | AOTAutograd / dispatch mode (complex linalg) |  |  | 2026:1 | 2026:4 |  |  | Complex torch.linalg.matrix_sqrth / torch.linalg.polar (and pinv) return wrong values when executed under a TorchDispatchMode such as AOTAutograd tracing (backend aot_eager/inductor); plain eager and backend='eager' are correct. | repro/M03.py | high |
| M04 | 1 reported | wrong result | AOTAutograd / functionalization (as_strided) |  |  | 2026:3 | 2026:4 |  |  | as_strided / as_strided_copy on an input whose storage layout is non-contiguous (or expanded) with a storage_offset: the compiled graph resolves size/stride/offset against a different storage than eager, selecting different elements. | repro/M04.py | high |
| M05 | 1 reported (own) | crash | AOTAutograd / inductor (complex views) |  |  | 2026:4, 173173:3, 941941:3 | 2026:3, 173173:3, 941941:2 |  |  | Inductor's complex `add` decomposition (torch/_inductor/decomposition.py) views complex tensors as their real dtype; with degenerate strides (empty tensors, expanded or size-1 dims) the view.dtype requirements fail: 'self.stride(0) must be divisible by 2 to view Float as ComplexFloat' or 'self.stride(-1) must be 1 to view ComplexFloat as Float, but got 0'. Triggers: empty complex tensors with grad (pinv(hermitian), pad reflect/circular, matrix_power backward), a 0-d complex input of addmv. | repro/M05.py | medium |
| M06 | 1 reported | wrong gradient (eager) | ATen CUDA kernel (eager upsample_nearest backward) |  |  | 2026:3 | 2026:3 |  | 1 | Eager CUDA backward of nearest interpolation with a non-integer scale_factor (recompute_scale_factor=False) sends gradients to different source positions than the forward selected; CPU eager and torch.compile agree with each other. Eager-side CUDA defect. | repro/M06.py | medium |
| M07 | 1 reported | wrong result (eager) | ATen CUDA kernel (eager) |  | 2026:5 | 2026:7, 173173:1, 941941:1 | 2026:3, 941941:1 |  |  | Eager CUDA hardswish/hardsigmoid on float64 use a float32 1/6 constant, giving float32-level error (~3e-7); torch.compile (and CPU eager) compute the exact float64 value. Eager-side numerics defect. | repro/M07.py | medium |
| M08 | 1 reported | crash (backward) | autograd (pow_backward) / dynamic shapes |  | 173173:1 |  | 2026:1 |  |  | torch.pow with a SymInt base (x.shape[0]) and tensor exponent under dynamic=True: pow backward compares a SymInt Scalar ('false INTERNAL ASSERT FAILED ... Scalar.h ... NYI SymInt equality'). | repro/M08.py | high |
| M09 | 1 reported | wrong shape | decomposition (multilabel_margin_loss) |  |  | 2026:2, 173173:1, 941941:2 | 2026:1, 173173:1 |  |  | multilabel_margin_loss decomposition returns the wrong output shape for 0-d (unbatched scalar) input/target with reduction='none' (() eager vs (1,) compiled). | repro/M09.py | high |
| M10 | 1 reported | crash | decomposition / AOTAutograd (view_copy) |  |  | 2026:2, 173173:3, 941941:2 | 2026:2, 173173:2, 941941:3 |  |  | torch.view_copy of an expanded (zero-stride) tensor: the compiled decomposition views the expanded tensor directly instead of copying first ('Cannot view a tensor with shape ... and strides (0, 1)'). | repro/M10.py | high |
| M11 | 1 reported | crash | dynamo (builtin iadd on list with a tensor) |  |  |  |  |  | 1 | Extending a list with the rows of a tensor via `list += tensor` fails under torch.compile with every backend: Dynamo executes builtin iadd on fake tensors and raises "'immutable_list' object does not support mutation" (a.extend(x) and a += list(x) work). | repro/M11.py | high (identical error and trigger as #136499, which is closed as completed but still fails on the target build) |
| M12 | 1 reported | crash | dynamo (unbacked symbols) |  |  | 2026:9, 173173:11, 941941:15 | 2026:9, 173173:7, 941941:6 |  | 1 | Dynamo loses pending unbacked symbols for data-dependent ops (here torch.narrow with a 0-d CUDA tensor start): 'PendingUnbackedSymbolNotFound', also with backend='eager'. | repro/M12.py | medium |
| M13 | 1 reported | crash | dynamo / fake tensor (cov decomposition) |  |  | 2026:1, 173173:1 | 2026:1, 173173:1 |  |  | torch.cov with fweights/aweights under dynamic=True: fake-tensor propagation of the cov decomposition fails (also with backend='eager'). | repro/M13.py | medium |
| M14 | 1 reported (own) | crash | dynamo / symbolic shapes (unbacked) |  | 2026:3, 173173:52, 941941:54 | 2026:6, 173173:8, 941941:6 | 2026:8, 173173:6, 941941:9 |  |  | A data-dependent (unbacked) size that is 1 at runtime is broadcast/expanded against size N: eager broadcasts, compile fails (Inductor 'expected size 1==N' assert; backend=eager runtime assertion u0>=N / fake-tensor non-broadcasting error). | repro/M14.py | medium |
| M15 | 1 reported | crash | inductor | 173173:1 | 2026:1 |  |  |  |  | torch.div(float64 CUDA tensor of shape (1,), Python float) with dynamic=True: the scalar reaches the generated Triton kernel as a CPU tensor pointer (CUDA driver error: invalid argument, cuPointerGetAttribute). | repro/M15.py | medium |
| M16 | 1 reported (own) | crash | inductor (bucketize/searchsorted lowering) |  |  | 2026:1 | 2026:1 |  |  | Inductor searchsorted with a sorter on a non-contiguous (transposed) sorted_sequence reads out of bounds (illegal memory access). | repro/M16.py | high |
| M17 | 1 reported | crash | inductor (CPU codegen, unsigned int promotion) |  |  |  | 2026:1 |  |  | Inductor CPU codegen for torch.fmax on uint64 tensors fails: type promotion Bool/UInt64 unsupported (eager works). | repro/M17.py | medium (linked to umbrella uint16/32/64 support issue) |
| M18 | 1 reported | wrong dtype | inductor (decomposition dtype) |  | 2026:2, 941941:1 |  |  |  |  | F.soft_margin_loss with mixed-dtype input/target (float16 input, float32 target, reduction='none'): Inductor returns float32 while eager/aot_eager return float16. | repro/M18.py | high |
| M19 | 1 reported | wrong dtype | inductor (decomposition dtype) |  | 2026:3 | 941941:1 |  |  |  | F.huber_loss with mixed-dtype input/target (float16 input, float32 target): Inductor returns float32 while eager/aot_eager return float16. | repro/M19.py | high |
| M20 | 1 reported | crash | inductor (fuse_attention pattern 24 extra check) |  |  |  |  |  | 1 | Inductor's attention fusion pattern 24 (bmm -> + mask -> softmax -> bmm) is applied although the 3-d mask broadcasts the scores to 5-d; compilation fails with 'expand: the requested shape has too few dimensions!' (CUDA; CPU raises a different assertion). Pattern 24 is registered with the uncalled _sfdp_extra_check factory, so its parameter/mask checks never run; calling the check as intended makes the program compile (fusion rejected). | repro/M20.py | high (ablation: pattern_matcher=False compiles; wiring pattern 24 extra check as #198509 describes compiles; the WF program is the pattern-24 code with a 3-d mask) |
| M21 | 1 reported (own) | crash | inductor (HOP lowering) [private API] |  |  | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1, 941941:1 |  |  | invoke_quant_packed higher-order op (private API torch._higher_order_ops) returns a tuple that Inductor tries to realize ('tuple' object has no attribute 'realize'). | repro/M21.py | high |
| M22 | 1 reported | crash | inductor (index dtype selection / triton codegen) |  | 2026:1 |  |  |  |  | Inductor selects int32 index dtype for a kernel whose folded index expression carries a constant coefficient/offset beyond int32 (arange(int64) * C with /C/ > 2**31), and Triton fails to compile ('Scalar ... is out of range for type int32'). | repro/M22.py | high |
| M23 | 1 reported | crash | inductor (joint_graph pattern) |  | 2026:1 |  |  |  |  | Inductor joint-graph mul/softmax pattern guard _other_is_broadcasted_in_dim indexes the shape of a 0-d tensor with dim=-1 (IndexError: list index out of range) for softmax(softmax(x)) on a 0-d input. | repro/M23.py | high |
| M24 | 1 reported | wrong result | inductor (lowering floor_divide) |  | 2026:1 | 2026:1 | 2026:7 |  |  | Inductor lowers floating-point floor division to floor(a/b) instead of eager's fmod-based algorithm, so quotients just below an integer that round up give results one too high (3 // 0.3 -> 10 vs eager/Python 9). | repro/M24.py | high |
| M25 | 1 reported (own) | crash | inductor (lowering) |  | 2026:2, 173173:2, 941941:2 | 2026:2, 173173:2, 941941:2 | 2026:2, 173173:2, 941941:2 |  |  | Inductor lowers torch.pow(int tensor, SymInt exponent) under dynamic=True through the Tensor/Tensor overload (LoweringException: expected Tensor, found SymInt). | repro/M25.py | high |
| M26 | 1 reported (own) | crash (backward) | inductor (lowering) |  |  | 2026:1, 173173:1, 941941:1 | 2026:2, 173173:2, 941941:1 |  |  | avg_pool2d called with 1-element padding (or kernel/stride) lists: Inductor's avg_pool2d_backward lowering asserts len(padding)==2. | repro/M26.py | high |
| M27 | 1 reported | wrong gradient | inductor (lowering) |  | 2026:19, 173173:15, 941941:12 | 2026:8, 173173:6, 941941:8 | 2026:20, 173173:25, 941941:35 |  | 1 | Inductor's avg_pool backward lowering divides the overhanging last window (ceil_mode=True, count_include_pad=True) by the full kernel size; compiled input gradient differs from eager (forward correct). | repro/M27.py | high |
| M28 | 1 reported | wrong gradient | inductor (recompute / reduction backward) |  | 2026:110, 173173:43, 941941:32 | 2026:4, 173173:3, 941941:8 | 2026:11, 173173:12, 941941:3 |  |  | Compiled backward of amax/amin (and aminmax) builds the equality mask from an input value Inductor recomputes in the backward kernel; the recompute is not bitwise equal to the forward value, so the mask is empty or partial and gradients become NaN (0/0) or are dropped. | repro/M28.py | high |
| M29 | 1 reported | crash | inductor (scheduler fusion) |  |  |  |  | 2026:2, 173:2, 941:2 |  | Inductor scheduler can_fuse_vertical asserts 'expected rnumel1 == 1 and rnumel2 != 1, got 1 and 1' when fusing reductions over size-1/long rows (here max -> zero-padded cat -> add -> amin -> cat). | repro/M29.py | medium |
| M30 | 1 reported | crash | inductor (SDPA layout constraint) | 2026:2, 173173:2, 941941:2 | 2026:3, 173173:3, 941941:3 | 2026:2, 173173:3, 941941:1 | 2026:2, 173173:2 |  |  | scaled_dot_product_attention on CUDA with head_dim==1 and grad: when k or v is an Inductor-produced intermediate, its size-1 last dim gets stride!=1 and the efficient-attention kernel rejects it ('key/value/query: last dimension must be contiguous'). | repro/M30.py | high |
| M31 | 1 reported | crash | inductor (sizevars index simplification / Identity sympy function, cat lowering) |  | 941941:1 |  |  | 2026:3, 173:4, 941:1 |  | Inductor CUDA: cat-of-(flattened broadcast add, zeros) -> slice -> cat with zeros -> slice makes LoopBody index simplification (sizevars.simplify_with_ranges -> visit_modular_indexing -> remove_zero_terms) recurse forever through Identity.__ge__ (_identity_atom_compare): RecursionError. | repro/M31.py | medium-high (new symptom/path; closest reports differ in symptom or code path) |
| M32 | 1 reported | crash | inductor (tiling) |  |  | 2026:1 | 2026:1, 173173:1, 941941:1 |  |  | Inductor tiling assertion ('Unexpected tiling') on int16 maximum/fmax/cumsum with mixed layouts under dynamic shapes. | repro/M32.py | high |
| M33 | 1 reported | wrong result | inductor (triton codegen div) |  | 2026:1 | 2026:1 | 2026:1 |  |  | Inductor CUDA float32 true division of integer tensors is not correctly rounded (21/-7 slightly below -3), so floor()/trunc of exact integer quotients is off by one. | repro/M33.py | high |
| M34 | 1 reported | crash | inductor (triton codegen indexing) |  |  |  |  | 2026:1, 173:1, 941:1 |  | Inductor emits a raw ModularIndexing(...) (unexpanded sympy function) into a tl.load address when a slice of a pointwise-lowered cat/repeat buffer is concatenated and reduced; Triton compilation fails with NameError('ModularIndexing is not defined'). | repro/M34.py | medium |
| M35 | 1 reported | crash | inductor (triton codegen) |  |  | 2026:1 | 2026:1, 941941:1 |  |  | Inductor emits tl.atomic_add for int8/uint8/int16 accumulation (index_add, scatter_add, scatter_reduce sum, index_put accumulate) and Triton fails to compile ('atomic_add does not support int8'). | repro/M35.py | high |
| M36 | 1 reported | wrong result | inductor (triton lowering remainder/fmod) | 2026:1, 941941:3 | 2026:2, 173173:188, 941941:155 | 2026:25, 173173:17, 941941:16 | 2026:23, 173173:22, 941941:18 |  |  | Inductor (CUDA) computes floating-point torch.remainder as a - floor(a/b)*b, which is wrong for large /a/b/ (results far outside [0,b), -inf or NaN); eager computes it exactly. (fmod is correct on this build.) | repro/M36.py | high |
| M37 | 1 reported | crash | inductor (triton signature) |  |  | 2026:2, 173173:2, 941941:1 | 2026:2, 173173:2, 941941:2 |  |  | A complex64/complex128 CUDA buffer reaches a generated Triton kernel signature and Inductor has no Triton type for it (KeyError: 'complex64'); old trigger (bool->complex casts) is fixed, other triggers (as_strided_scatter, view_as_complex of non-contiguous, complex constants) remain. | repro/M37.py | high |
| M38 | 1 reported | crash | inductor (value ranges / sympy) | 2026:1 |  |  |  |  |  | With dynamic=True, a Python float -inf combined with symbolic float/int expressions makes Inductor's symbolic value-range analysis produce NaN ('AssertionError: sympy expression is NaN'). | repro/M38.py | medium |
| M39 | 1 reported | wrong result | inductor (welford reduction) |  |  | 2026:1 | 2026:1 |  |  | Inductor's var_mean/std_mean over an empty reduction returns mean 0.0 instead of NaN. | repro/M39.py | high |
| M40 | 1 reported | crash (backward) | inductor / AOTAutograd partitioner | 2026:2, 173173:2, 941941:2 | 2026:2, 173173:2, 941941:2 | 2026:2, 173173:2, 941941:2 | 2026:2, 173173:2, 941941:2 |  |  | A value from Tensor.item() used in a dynamic forward whose output is multiplied by a grad-requiring tensor: the compiled backward references the unbacked symbol (zuf0/u1) that is never bound in the backward graph (NameError). | repro/M40.py | high |
| M41 | 1 reported | crash | inductor / meta (constant_pad_nd in FFT) |  |  |  | 2026:1, 173173:1, 941941:1 |  |  | FFT with n larger than the input (padding via constant_pad_nd) on a non-contiguous input under dynamic shapes with grad: compiled output strides of constant_pad_nd disagree with the meta strides, failing assert_size_stride. | repro/M41.py | medium |
| M42 | 1 reported | crash | meta / AOTAutograd |  | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1 | 2026:1, 173173:1, 941941:1 |  |  | Backward of F.interpolate(mode='bicubic', antialias=True) with a symbolic output size (dynamic=True) hits 'isIntList() INTERNAL ASSERT' (missing meta for _upsample_bicubic2d_aa_backward). | repro/M42.py | high |
| M43 | 1 reported | crash | meta registration (convolution_backward memory format) / inductor layout optimization |  |  |  |  |  | 1 | Backward of ConvTranspose2d with many input channels and out_channels=1 under torch.compile (CUDA): the convolution_backward meta kernel predicts a contiguous grad_input but CUDA returns channels_last, failing assert_size_stride ('expected size 128==128, stride 27==1 at dim=1'). | repro/M43.py | high (same error on convolution_backward; the #171622 reproducer itself still fails on the target build) |
| M44 | 1 reported (own) | crash | meta registration (unique_consecutive) |  | 173173:1 | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1, 941941:1 |  |  | unique_consecutive with a negative dim: the fake/meta kernel reports a result of the wrong rank ('AssertionError: wrong number of dimensions'). | repro/M44.py | high |
| M45 | 2 new | wrong gradient | AOTAutograd (output that is an overlapping view of an intermediate) |  |  | 2026:4 | 2026:1 |  |  | Wrong gradient when a compiled function returns an overlapping view of an intermediate tensor (Tensor.unfold with step < size, or torch.as_strided with overlapping elements). The grad_output of the overlapping positions is not summed: the compiled backward keeps the value written last (the result changes with the memory layout of grad_output). Also with backend='aot_eager'; passes when the view is cloned, for non-overlapping views, and when the same view is taken of a graph input. | repro/M45.py | high (deterministic; CPU and CUDA; aot_eager and inductor; probe with distinct grad_output values shows last-write-wins) |
| M46 | 2 new | crash | AOTAutograd / functionalization (inference_mode) |  |  | 2026:1, 173173:2, 941941:3 | 2026:2, 173173:2 |  |  | F.instance_norm with running statistics inside torch.inference_mode() within a compiled function (CUDA): functionalization/partitioning asserts on the in-place running-stat update through a repeat() view ('AssertionError: n=copy__1, n.args[0]=repeat_...'). | repro/M46.py | medium |
| M47 | 2 new | crash | AOTAutograd / symbolic shapes (var_backward) |  | 2026:1, 173173:1, 941941:1 | 2026:1, 941941:1 | 941941:1 |  |  | torch.var/var_mean with correction equal to the reduced size (N-correction==0) under dynamic=True with grad: tracing var's backward divides by the SymInt (N-correction) and raises ZeroDivisionError at compile time (eager returns inf). | repro/M47.py | high |
| M48 | 2 new | wrong result | ATen cuDNN conv_transpose2d (result depends on the memory format of an earlier call) |  |  |  |  |  | 1 | Wrong result in eager CUDA: cuDNN conv_transpose2d with an (N, 1, 1, 1) output (C_out = 1, 1x1 output) returns a wrong value when the same problem was run before with the other memory format (contiguous vs channels_last); whichever format is used second is wrong. The output tensor is both contiguous and channels_last, so a cached cuDNN plan/algorithm for one input layout appears to be reused for the other. torch.compile surfaces it because Inductor's layout optimization runs the convolution with a channels_last input after eager ran it contiguous. | repro/M48.py | high (deterministic, call-order dependent; cudnn disabled is correct; 2x2 output or C_out=2 is correct) |
| M49 | 2 new | wrong dtype | decomposition (addr dtype) |  |  |  | 2026:1 |  |  | torch.addr with a 0-d float32 self and float16 vectors: eager result dtype is float32, Inductor's decomposition returns float16 (0-d self excluded from promotion). | repro/M49.py | high |
| M50 | 2 new | crash | inductor (codegen index dtype selection) |  | 2026:2 |  |  |  |  | torch.roll on an unfold() view with dynamic=True on CUDA: Inductor's int32-overflow check substitutes values into index expressions and PythonMod.eval asserts on a negative literal (AssertionError: -3). | repro/M50.py | high |
| M51 | 2 new | wrong result | inductor (constant folding / triton codegen) |  | 2026:1 |  | 2026:1 |  |  | Inductor (CUDA/Triton) constant-folds integer torch.fmod of constants with Python modulo semantics (fmod(3,-10) -> -7 instead of 3) when the constant reaches fmod through cummax/cummin over a size-1 dim. | repro/M51.py | high |
| M52 | 2 new | crash (backward) | inductor (index_propagation) |  |  | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1, 941941:1 |  |  | Backward of torch.native_group_norm compiled with dynamic=True: Inductor index propagation builds a float TypedExpr from a symbolic size expression and fails with 'TypeError: Cannot convert expression to float'. | repro/M52.py | high |
| M53 | 2 new | crash | inductor (lerp lowering, complex Python scalar weight) |  |  | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1, 941941:1 |  |  | Inductor fails to compile torch.lerp with a complex Python scalar weight on complex tensors: "TypeError: '>=' not supported between instances of 'complex' and 'float'" (the lowering compares the weight with 0.5). With and without grad; backend='aot_eager' passes. | repro/M53.py | high |
| M54 | 2 new | crash | inductor (lowering select on 0-d view) |  |  |  | 2026:1 |  |  | torch.take on a 0-d tensor produced inside the graph with a 0-d index: Inductor lowering of the resulting select.int on a 0-d view raises 'LoweringException: NotImplementedError: View'. | repro/M54.py | high |
| M55 | 2 new | crash | inductor (pattern_matcher replacement re-trace, bool inputs) |  |  |  |  |  | 1 | Compiling attention-like code whose value tensor is bool (cast to the float dtype inside) fails with 'Only Tensors of floating point and complex dtype can require gradients': the pattern matcher's check_fn re-creates the matched inputs with requires_grad and only skips integer dtypes, so a bool input reaches empty_strided(requires_grad=True). | repro/M55.py | high (CPU and CUDA; pattern_matcher=False and a float value tensor both compile) |
| M56 | 2 new | crash | inductor (post-grad add+mm -> addmm rewrite with a dynamic Python float as a CPU 0-d tensor) | 2026:2, 173173:2, 941941:2 | 2026:1, 173173:2, 941941:2 | 2026:1, 941941:1 | 941941:2 |  |  | torch.add(python float, matmul(...)) on CUDA with dynamic=True: the float becomes a CPU scalar tensor and the mm/addmm path fails with a cpu/cuda device mismatch. | repro/M56.py | high |
| M57 | 2 new | crash | inductor (post_grad pattern) | 2026:1, 941941:1 | 2026:1 |  |  |  |  | Inductor post-grad addcdiv/FMA re-fusion pattern matches inp + (t1/t2)*value with a Python-number inp and crashes in _is_addcdiv_fma_eligible ('int' object has no attribute 'meta'). | repro/M57.py | high |
| M58 | 2 new | wrong result | inductor (post_grad pointless_cumsum_replacement) |  |  |  |  |  | 1 | Wrong result: torch.full(shape, v, dtype=float32/float16).cumsum(dim, dtype=<integer>) under torch.compile. Inductor's post-grad pattern pointless_cumsum_replacement (fx_passes/post_grad.py) rewrites cumsum(full) to arange*fill and, for an integer out dtype, converts the raw Python fill value with int() instead of first rounding it to full()'s float dtype; 0.9999999993 (float32 1.0) becomes 0, so compiled returns [0,0,0,0] vs eager [1,2,3,4]. | repro/M58.py | high (deterministic; CPU and CUDA; float32 and float16 (0.9999); pattern_matcher=False fixes it on CPU; emulate_precision_casts=True does not) |
| M59 | 2 new | crash | inductor (scheduler fusion / memory planning, CUDA) |  |  |  |  | 2026:3, 173:1 |  | Inductor CUDA scheduler/memory planning raises 'Cycle detected in memory planning' when a mean-centred tensor feeds one reduction directly and a second reduction via cat-with-zeros+reshape+slice, with the result concatenated to an input. Not mix-order-reduction specific. | repro/M59.py | high for 17015 (reduced by hand from it); 37854 merged by identical error signature + same op family (mean/cat-zeros/slice/amax), medium |
| M60 | 2 new | crash | inductor (scheduler fusion planning) |  |  |  |  | 2026:1, 173:1, 941:1 |  | Inductor's staged-reduction fusion planning (StagedReductionPlan.plan_from_topology) unpacks a fused foreach node's group as (numel, rnumel) and fails ('not enough values to unpack (expected 2, got 1)') when a normalisation + grouped abs-max feeds torch._foreach_abs. | repro/M60.py | high |
| M61 | 2 new | crash (backward) | inductor (scheduler) |  |  | 2026:1, 173173:1 | 2026:1, 173173:1, 941941:1 |  |  | Backward of max_unpool2d/3d whose output is sliced (reshape(-1)[:k]) under dynamic=True: Inductor's scheduler topological sort fails ('topological sort did not consume all nodes'). | repro/M61.py | high |
| M62 | 2 new | crash (backward) | inductor (split_iteration_ranges) |  |  | 2026:1 |  |  |  | Backward of a complex64 conv2d under dynamic=True on CUDA: Inductor's iteration-range splitting raises CantSplit ('2 not divisible by <symbolic product>'), apparently splitting the real/imag pair against a symbolic size. | repro/M62.py | medium |
| M63 | 2 new | wrong result | inductor (Triton codegen: masked-out bool load in the broadcast path filled with True) |  |  |  | 2026:1 |  |  | On CUDA, a single-element/broadcast load of a bool buffer under a mask (e.g. a padded position of constant_pad_nd or F.unfold/im2col) is emitted as tl.where(mask, tl.load(ptr + <negative offset>), True): the masked-out value for bool defaults to True (TritonKernel.load, zero = 'True' for torch.bool) and the load is issued without a mask. F.pad(x_bool, (1,1,1,1))[0,0,0,0].float() gives 1.0 instead of 0.0. | repro/M63.py | high (deterministic; generated code shows the True fill; CPU and uint8 pass) |
| M64 | 2 new | wrong gradient (precision) | inductor (Triton printer: true division of symbolic sizes evaluated in float32) |  |  | 2026:2 | 2026:2 |  |  | On CUDA with dynamic=True, Inductor prints the true division of symbolic integer sizes as `(ks0 / 3)` in the Triton kernel; int / int is float32 in Triton, so float64 code that uses a size ratio is only float32-accurate. F.interpolate (linear, bilinear, bicubic, trilinear; forward and backward) computes its scale this way. | repro/M64.py | high (all members fixed by printing IntTrueDiv in float64: coord_check/last/diag.py with PATCH_INTTRUEDIV=1) |
| M65 | 2 new | crash | inductor / meta (combinations, complex) |  |  |  | 2026:1 |  |  | torch.combinations(with_replacement=True) on a complex64 CUDA tensor: compiled output strides disagree with the fake/meta strides (assert_size_stride fails). | repro/M65.py | high |
| M66 | 2 new | crash (backward) | meta / AOTAutograd (solve_triangular backward, complex) |  |  | 2026:1 |  |  |  | Compiled backward of torch.linalg.solve_triangular on complex inputs: output strides disagree with the meta strides, failing assert_size_stride. | repro/M66.py | high |
| M67 | 2 new | crash | meta / fake tensor (masked_select) |  |  | 2026:1 |  |  |  | torch.masked_select with a mask that broadcasts the input to a larger shape: the fake/meta size bound assumes the result has at most input.numel() elements, so the compiled graph fails a runtime assertion (u0 <= N), also with backend='eager'. | repro/M67.py | high |
| M68 | 2 new | crash | meta registration (pow.Scalar) / inductor stride assert |  | 941941:1 | 2026:1, 173173:1, 941941:1 | 2026:1, 173173:1, 941941:1 |  |  | torch.pow(Python int, non-contiguous integer tensor): the meta/fake output strides of aten.pow.Scalar differ from the eager kernel's, so the compiled graph's assert_size_stride fails. | repro/M68.py | high |

## Notes and caveats

- Seed 2026 rows are taken unchanged from `main_eval_v1/analysis/rootcause/rootcauses_main.md`
  (arms A, B, C, D, OAT, WF). WhiteFox was not re-run in the seed-repeat campaign; it has only
  the seed-2026 row.
- Seeds 173173/941941 (A, B, C, D) and 173/941 (OATest) are adjudicated with the final
  seed-2026 pipeline uniformly: stage 1 (inductor, eager, aot_eager, 1-ulp sens), stage 2
  (inductor_emul), targeted ablations (gb->M28, noceil->M27, rem->M36, hs->M07), ubcheck, and
  the seed-2026 rule cascade; `_S.op`-form minimized programs substitute the sampled op name
  from `load_sample` before pattern matching.
- Uncounted (unmatched) candidates are programs matched to neither an M root cause nor a
  rejection reason; they are not counted as root causes and are listed in the JSON per group
  (`out/<group>_decisions.json`).
- OATest crash root causes M29/M31/M34/M59/M60 were adjudicated by hand in seed 2026; the
  redo maps the same error signatures to the same catalogue ids (rnumel1 assertion /
  `expected inside_reduction` + cat -> M29, `RecursionError` + cat -> M31, `ModularIndexing is
  not defined` -> M34, `Cycle detected in memory planning` -> M59, `not enough values to
  unpack (expected 2, got 1)` + foreach -> M60).
- Additional rejection patterns mirroring seed-2026 hand-checked OATest decisions:
  `empty_like` (uninitialized memory) in the compiled program -> `rej:eagerfail`; prod
  overflowing to non-finite (compiled non-finite, eager finite) -> `rej:lowp`.
- M36 in the new seeds is predominantly integer int8/int16 `torch.remainder` lowering
  differences confirmed by the rem ablation (same criterion as seed-2026 D). Seed-2026 B was
  decided before the rem ablation rule existed, so its integer remainder cases went to
  `rej:intub`; the 3-seed union keeps M36 as a shared root cause.

