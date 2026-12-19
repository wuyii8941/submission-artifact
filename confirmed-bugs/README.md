# 已确认报告与修复关联清单

核对日期：**2026 年 12 月 19 日（日本时间，Asia/Tokyo）**。三栈覆盖 wuyii8941 在 PyTorch、TensorFlow、OpenXLA 和 Apache TVM 的报告，OpenXLA 归入 TensorFlow / XLA。IREE 沿用上一版 7 项及其修复分类。

三栈合计 **106 项，Fixed 104 项，Open 2 项**；四栈合计 **113 项，Fixed 106 项，Open 7 项**。按本次定义，四栈 Fixed 占 **93.8%**。

## 总表

| 编译栈 | Total | Fixed | Open | 有修复记录 | PR 进行中 | 仅有已关闭未合并 PR | GitHub 仍开放 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch / Inductor | 39 | 39 | 0 | 28 | 7 | 4 | 11 |
| TensorFlow / XLA | 35 | 33 | 2 | 28 | 2 | 3 | 7 |
| TVM | 32 | 32 | 0 | 26 | 6 | 0 | 10 |
| 三栈小计 | 106 | 104 | 2 | 82 | 15 | 7 | 28 |
| IREE（沿用） | 7 | 2 | 5 | 2 | 0 | 0 | 5 |
| 四栈合计 | 113 | 106 | 7 | 84 | 15 | 7 | 33 |

**Fixed 的口径：** 已有修复提交、合并记录或上游明确确认修复的报告，连同曾有对应代码修复 PR 的报告，均计为 Fixed。进行中的 PR 包括草稿；因清理积压、长期无活动等原因关闭且未合并的代码修复 PR 也计入。仅有文档改动、无关引用、明确否认的报告和重复项不单独计数。

**如何读表：** Fixed 的三类依据互斥，依次按已有修复记录、仍有进行中的 PR、仅有已关闭未合并 PR 归类。四栈为 **84＋15＋7＝106**。有些修复通过提交或同步引入，原 PR 可显示 Closed。最右列单独按代表 issue 页面计数；统计状态和 GitHub 工单状态分别记录。每项只计一次，多份 PR 不增加问题数。

## 与上一版统计的差异

| 编译栈 | 上一版 Total | 补录 | Open 转 Fixed | 本版 Total | 本版 Fixed | 本版 Open |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch / Inductor | 36 | 3 | 8 | 39 | 39 | 0 |
| TensorFlow / XLA | 33 | 2 | 3 | 35 | 33 | 2 |
| TVM | 32 | 0 | 0 | 32 | 32 | 0 |
| IREE | 7 | 0 | 0 | 7 | 2 | 5 |
| 合计 | 108 | 5 | 11 | 113 | 106 | 7 |

上一版统计为 90 项 Fixed，本次重新分类 11 项并补录 5 项，增加 16 项 Fixed。这里的“上一版 108 项”是本次提供的统计基线；仓库 12 月 16 日的归档用例目录快照为 102 条，两者不是同一统计范围。

- [PyTorch #207883](https://github.com/pytorch/pytorch/issues/207883) 与[父问题 #208113](https://github.com/pytorch/pytorch/issues/208113)通过[PR #208477](https://github.com/pytorch/pytorch/pull/208477)关联，合计一项。
- [PyTorch #208559](https://github.com/pytorch/pytorch/issues/208559) 与 [#208279](https://github.com/pytorch/pytorch/issues/208279)为相同的常量折叠插入位置问题，合计一项。
- [TensorFlow #118647](https://github.com/tensorflow/tensorflow/issues/118647)的[TF PR](https://github.com/tensorflow/tensorflow/pull/130753)已关闭，[OpenXLA PR #49250](https://github.com/openxla/xla/pull/49250)覆盖同一 NaN 用例，按进行中处理。
- [TensorFlow #116934](https://github.com/tensorflow/tensorflow/issues/116934)、[#117547](https://github.com/tensorflow/tensorflow/issues/117547)虽被自动关闭，仍无对应修复 PR 或确切修复记录，本次继续列 Open。

## 补录 · PyTorch / Inductor（3 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#207883](https://github.com/pytorch/pytorch/issues/207883) | 整数 fmod 在 cummax 后遇到负除数时符号错误 | 补录 · Fixed | Open | PR 进行中 | [#208477](https://github.com/pytorch/pytorch/pull/208477) | [账号历史](../confirmed-bugs/sources/pytorch/bug_042_integer_fmod_negative_divisor/) |
| [#208559](https://github.com/pytorch/pytorch/issues/208559) | 常量折叠把依赖符号形状的节点插入错误位置，产生前向引用或环 | 补录 · Fixed | Open | PR 进行中 | [#209175](https://github.com/pytorch/pytorch/pull/209175) | [账号历史](../confirmed-bugs/sources/pytorch/bug_043_constant_folding_symbolic_insertion/) |
| [#208560](https://github.com/pytorch/pytorch/issues/208560) | 动态 var 反向计算的校正量等于归约长度时除零 | 补录 · Fixed | Open | PR 进行中 | [#208739](https://github.com/pytorch/pytorch/pull/208739) | [账号历史](../confirmed-bugs/sources/pytorch/bug_044_dynamic_var_backward_zero_division/) |

## 补录 · TensorFlow / XLA（2 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#118647](https://github.com/tensorflow/tensorflow/issues/118647) | 非 2 的幂长度下，含 NaN 的 XLA argmin、argmax 下标错误 | 补录 · Fixed | Open | PR 进行中 | [#130753](https://github.com/tensorflow/tensorflow/pull/130753) · [XLA #49250](https://github.com/openxla/xla/pull/49250) | [原表 · 022](../data/confirmed_bugs/tensorflow/bug_022_xla_argmax_nan_nonpow2/) |
| [#116944](https://github.com/tensorflow/tensorflow/issues/116944) | XLA 对大虚部复数的 sin、cos 错误溢出 | 补录 · Fixed | Closed（自动） | 仅有已关闭未合并 PR | [#124480](https://github.com/tensorflow/tensorflow/pull/124480) | [仓库候选](../confirmed-bugs/sources/tensorflow/bug_039_complex_sin_cos_overflow/) |

## Open 转 Fixed · PyTorch / Inductor（8 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#184408](https://github.com/pytorch/pytorch/issues/184408) | CUDA 截断除法偶发相差 1 | Open → Fixed | Open | PR 进行中 | [#198028](https://github.com/pytorch/pytorch/pull/198028)（草稿） | [原表 · 023](../data/confirmed_bugs/pytorch/bug_023_div_trunc_approximate_division/) |
| [#186799](https://github.com/pytorch/pytorch/issues/186799) | atan2 接 amin 时反向重算导致梯度错误 | Open → Fixed | Open | PR 进行中 | [#186953](https://github.com/pytorch/pytorch/pull/186953) | [增补 13 · 040](../data/confirmed_bugs/pytorch/bug_040_atan2_amin_backward_recompute/) |
| [#206385](https://github.com/pytorch/pytorch/issues/206385) | 需梯度的空复数张量执行 tanhshrink 失败 | Open → Fixed | Open | PR 进行中 | [#206888](https://github.com/pytorch/pytorch/pull/206888) · [维护者接手](https://github.com/pytorch/pytorch/issues/206385#issuecomment-7216383629) | [增补 13 · 041](../data/confirmed_bugs/pytorch/bug_041_empty_complex_tanhshrink/) |
| [#207887](https://github.com/pytorch/pytorch/issues/207887) | 动态形状下线性插值损失 float64 精度 | Open → Fixed | Open | PR 进行中 | [#209638](https://github.com/pytorch/pytorch/pull/209638) | [增补 3 · 034](../data/confirmed_bugs/pytorch/bug_034_dynamic_linear_interpolation_float64/) |
| [#182200](https://github.com/pytorch/pytorch/issues/182200) | FFT、STFT 与转置复数运算反向计算的步长不匹配 | Open → Fixed | Open | 仅有已关闭未合并 PR | [#184632](https://github.com/pytorch/pytorch/pull/184632) | [原表 · 029](../data/confirmed_bugs/pytorch/bug_029_fft_backward_stride_crash/) |
| [#183015](https://github.com/pytorch/pytorch/issues/183015) | vmap 与 Hessian 嵌套时编译失败 | Open → Fixed | Open | 仅有已关闭未合并 PR | [#184595](https://github.com/pytorch/pytorch/pull/184595) | [原表 · 031](../data/confirmed_bugs/pytorch/bug_031_vmap_hessian_crash/) |
| [#183249](https://github.com/pytorch/pytorch/issues/183249) | fractional_max_pool2d 随机采样结果不一致 | Open → Fixed | Open | 仅有已关闭未合并 PR | [#183628](https://github.com/pytorch/pytorch/pull/183628) | [原表 · 014](../data/confirmed_bugs/pytorch/bug_014_frac_maxpool_random_compile/) |
| [#185470](https://github.com/pytorch/pytorch/issues/185470) | bf16 的 threshold 标量比较精度错误 | Open → Fixed | Open | 仅有已关闭未合并 PR | [#185846](https://github.com/pytorch/pytorch/pull/185846) · [#187609](https://github.com/pytorch/pytorch/pull/187609) | [增补 13 · 039](../data/confirmed_bugs/pytorch/bug_039_threshold_bf16_scalar_comparison/) |

## Open 转 Fixed · TensorFlow / XLA（3 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#118643](https://github.com/tensorflow/tensorflow/issues/118643) | CPU atan2 对次正规 float32 输入返回 NaN | Open → Fixed | Open | PR 进行中 | [#131443](https://github.com/tensorflow/tensorflow/pull/131443) | [原表 · 001](../data/confirmed_bugs/tensorflow/bug_001_atan2_subnormal_nan/) |
| [#116992](https://github.com/tensorflow/tensorflow/issues/116992) | CPU XLA 的最小值、最大值操作丢弃 NaN | Open → Fixed | Open | 仅有已关闭未合并 PR | [#117046](https://github.com/tensorflow/tensorflow/pull/117046) | [原表 · 024](../data/confirmed_bugs/tensorflow/bug_024_xla_cpu_nan_minmax/) |
| [#118642](https://github.com/tensorflow/tensorflow/issues/118642) | XLA 的 floordiv 与 floormod 结果违反除法恒等式 | Open → Fixed | Open | 仅有已关闭未合并 PR | [#130063](https://github.com/tensorflow/tensorflow/pull/130063) | [原表 · 026](../data/confirmed_bugs/tensorflow/bug_026_xla_floordiv_floormod_identity/) |

## 沿用上一版状态 · PyTorch / Inductor（28 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#179561](https://github.com/pytorch/pytorch/issues/179561) | 融合时省略 bf16 转换，丢失应有舍入 | Fixed | Closed | 有修复记录 | [#180575](https://github.com/pytorch/pytorch/pull/180575) · [24c273c4](https://github.com/pytorch/pytorch/commit/24c273c4) | [原表 · 001](../data/confirmed_bugs/pytorch/bug_001_bf16_cast_elided/) |
| [#179931](https://github.com/pytorch/pytorch/issues/179931) | 自适应均值池化接展平、求和，融合后步长错误 | Fixed | Closed | 有修复记录 | [#180197](https://github.com/pytorch/pytorch/pull/180197) · [eb06bf6c](https://github.com/pytorch/pytorch/commit/eb06bf6c) | [原表 · 002](../data/confirmed_bugs/pytorch/bug_002_adaptive_avgpool_flatten_sum/) |
| [#180164](https://github.com/pytorch/pytorch/issues/180164) | slice_scatter 反向传播产生错误梯度 | Fixed | Closed | 有修复记录 | [#180166](https://github.com/pytorch/pytorch/pull/180166) · [af24caa7](https://github.com/pytorch/pytorch/commit/af24caa7) | [原表 · 003](../data/confirmed_bugs/pytorch/bug_003_slice_scatter_backward/) |
| [#180221](https://github.com/pytorch/pytorch/issues/180221) | 长维度 cumsum 与广播相加后编译失败 | Fixed | Closed | 有修复记录 | [#180369](https://github.com/pytorch/pytorch/pull/180369) · [bdec947c](https://github.com/pytorch/pytorch/commit/bdec947c) | [原表 · 004](../data/confirmed_bugs/pytorch/bug_004_cumsum_splitscan_crash/) |
| [#181512](https://github.com/pytorch/pytorch/issues/181512) | inference_mode 下批量矩阵乘编译失败 | Fixed | Closed | 有修复记录 | [#181913](https://github.com/pytorch/pytorch/pull/181913) · [6cc67177](https://github.com/pytorch/pytorch/commit/6cc67177) | [原表 · 009](../data/confirmed_bugs/pytorch/bug_009_inference_mode_batched_matmul/) |
| [#181581](https://github.com/pytorch/pytorch/issues/181581) | create_graph 丢失高阶梯度信息 | Fixed | Closed | 有修复记录 | [#181606](https://github.com/pytorch/pytorch/pull/181606) | [原表 · 008](../data/confirmed_bugs/pytorch/bug_008_create_graph_requires_grad_dropped/) |
| [#181584](https://github.com/pytorch/pytorch/issues/181584) | 动态形状下多维 associative_scan 编译失败 | Fixed | Closed | 有修复记录 | [#183706](https://github.com/pytorch/pytorch/pull/183706) · [e4dd9bde](https://github.com/pytorch/pytorch/commit/e4dd9bde) | [原表 · 007](../data/confirmed_bugs/pytorch/bug_007_associative_scan_dynamic/) |
| [#182012](https://github.com/pytorch/pytorch/issues/182012) | diagonal_scatter 反向传播返回全零梯度 | Fixed | Closed | 有修复记录 | [#182292](https://github.com/pytorch/pytorch/pull/182292) · [c004e2dc](https://github.com/pytorch/pytorch/commit/c004e2dc) | [原表 · 010](../data/confirmed_bugs/pytorch/bug_010_diagonal_scatter_backward/) |
| [#182217](https://github.com/pytorch/pytorch/issues/182217) | 嵌套张量的 layer_norm 在编译时失败 | Fixed | Closed | 有修复记录 | [#184628](https://github.com/pytorch/pytorch/pull/184628) · [462c7e03](https://github.com/pytorch/pytorch/commit/462c7e03) | [原表 · 011](../data/confirmed_bugs/pytorch/bug_011_layer_norm_nestedtensor_guard_crash/) |
| [#182766](https://github.com/pytorch/pytorch/issues/182766) | 部分头维度触发 SDPA 反向计算失败 | Fixed | Closed | 有修复记录 | [#183662](https://github.com/pytorch/pytorch/pull/183662) · [1521e057](https://github.com/pytorch/pytorch/commit/1521e057) | [增补 13 · 035](../data/confirmed_bugs/pytorch/bug_035_sdpa_backward_alignment_crash/) |
| [#183017](https://github.com/pytorch/pytorch/issues/183017) | while_loop 反向计算步长不匹配 | Fixed | Closed | 有修复记录 | [#183658](https://github.com/pytorch/pytorch/pull/183658) · [c7bf8ab9](https://github.com/pytorch/pytorch/commit/c7bf8ab9) | [原表 · 012](../data/confirmed_bugs/pytorch/bug_012_while_loop_backward_stride/) |
| [#183018](https://github.com/pytorch/pytorch/issues/183018) | 高阶 map 生成无效 C++ 包装代码 | Fixed | Closed | 有修复记录 | [#183657](https://github.com/pytorch/pytorch/pull/183657) · [d4a7c4cb](https://github.com/pytorch/pytorch/commit/d4a7c4cb) | [增补 13 · 036](../data/confirmed_bugs/pytorch/bug_036_map_cpp_wrapper_codegen/) |
| [#183250](https://github.com/pytorch/pytorch/issues/183250) | 长维度 cumprod 反向计算崩溃 | Fixed | Closed | 有修复记录 | [#183653](https://github.com/pytorch/pytorch/pull/183653) · [d1d96569](https://github.com/pytorch/pytorch/commit/d1d96569) | [原表 · 013](../data/confirmed_bugs/pytorch/bug_013_cumprod_splitdim_bwd_crash/) |
| [#183986](https://github.com/pytorch/pytorch/issues/183986) | index_add 等操作对扩展张量给出错误结果 | Fixed | Closed | 有修复记录 | [#184488](https://github.com/pytorch/pytorch/pull/184488) · [bf8ea888](https://github.com/pytorch/pytorch/commit/bf8ea888) | [原表 · 015](../data/confirmed_bugs/pytorch/bug_015_index_family_expanded_wrong_result/) |
| [#183987](https://github.com/pytorch/pytorch/issues/183987) | 原地 addcmul、addcdiv 的反向计算失败 | Fixed | Closed | 有修复记录 | [#184629](https://github.com/pytorch/pytorch/pull/184629) · [186212ea](https://github.com/pytorch/pytorch/commit/186212ea) | [原表 · 016](../data/confirmed_bugs/pytorch/bug_016_addcmul_addcdiv_inplace_bwd_crash/) |
| [#184081](https://github.com/pytorch/pytorch/issues/184081) | 特定 GPU 架构上的 float8 转换编译失败 | Fixed | Closed | 有修复记录 | [#184521](https://github.com/pytorch/pytorch/pull/184521) · [e8fdac84](https://github.com/pytorch/pytorch/commit/e8fdac84) | [原表 · 026](../data/confirmed_bugs/pytorch/bug_026_float8_cast_arch_crash/) |
| [#184088](https://github.com/pytorch/pytorch/issues/184088) | 函数返回 expand 视图时反向计算失败 | Fixed | Closed | 有修复记录 | [#184519](https://github.com/pytorch/pytorch/pull/184519) · [33403281](https://github.com/pytorch/pytorch/commit/33403281) | [原表 · 018](../data/confirmed_bugs/pytorch/bug_018_expand_backward_aot_crash/) |
| [#184089](https://github.com/pytorch/pytorch/issues/184089) | 对零维张量执行 flip 时编译失败 | Fixed | Closed | 有修复记录 | [#184104](https://github.com/pytorch/pytorch/pull/184104) · [6f3a71dc](https://github.com/pytorch/pytorch/commit/6f3a71dc) | [原表 · 019](../data/confirmed_bugs/pytorch/bug_019_flip_0d_inductor_crash/) |
| [#184100](https://github.com/pytorch/pytorch/issues/184100) | 复数张量乘标量时反向计算失败 | Fixed | Closed | 有修复记录 | [#184516](https://github.com/pytorch/pytorch/pull/184516) · [be61313f](https://github.com/pytorch/pytorch/commit/be61313f) | [原表 · 020](../data/confirmed_bugs/pytorch/bug_020_complex_scalar_backward_crash/) |
| [#184222](https://github.com/pytorch/pytorch/issues/184222) | 调度器融合条件重复检查同一节点 | Fixed | Closed | 有修复记录 | [#184239](https://github.com/pytorch/pytorch/pull/184239) · [3ba0ebb8](https://github.com/pytorch/pytorch/commit/3ba0ebb8) | [原表 · 022](../data/confirmed_bugs/pytorch/bug_022_scheduler_prologue_fusion_typo/) |
| [#184410](https://github.com/pytorch/pytorch/issues/184410) | pad_mm 无法追溯 getitem 的源节点 | Fixed | Closed | 有修复记录 | [#184495](https://github.com/pytorch/pytorch/pull/184495) · [6bd86471](https://github.com/pytorch/pytorch/commit/6bd86471) | [原表 · 030](../data/confirmed_bugs/pytorch/bug_030_pad_mm_getitem_dead_code/) |
| [#184415](https://github.com/pytorch/pytorch/issues/184415) | foreach_sub 忽略 alpha 参数 | Fixed | Closed | 有修复记录 | [#184421](https://github.com/pytorch/pytorch/pull/184421) · [8fdef8bb](https://github.com/pytorch/pytorch/commit/8fdef8bb) | [原表 · 024](../data/confirmed_bugs/pytorch/bug_024_foreach_sub_alpha_ignored/) |
| [#184416](https://github.com/pytorch/pytorch/issues/184416) | 确定性模式选错外部内核类型 | Fixed | Closed | 有修复记录 | [#184493](https://github.com/pytorch/pytorch/pull/184493) · [1f6b4453](https://github.com/pytorch/pytorch/commit/1f6b4453) | [原表 · 025](../data/confirmed_bugs/pytorch/bug_025_deterministic_extern_kernel/) |
| [#185382](https://github.com/pytorch/pytorch/issues/185382) | 图中断后 addcdiv 复用旧标量 | Fixed | Closed | 有修复记录 | [#195040](https://github.com/pytorch/pytorch/pull/195040) · [维护者确认修复](https://github.com/pytorch/pytorch/issues/185382#issuecomment-5547516923) | [增补 13 · 037](../data/confirmed_bugs/pytorch/bug_037_addcdiv_graphbreak_stale_scalar/) |
| [#185464](https://github.com/pytorch/pytorch/issues/185464) | 多标签间隔损失错误处理 -1 填充 | Fixed | Closed | 有修复记录 | [#189552](https://github.com/pytorch/pytorch/pull/189552) · [86d94a23](https://github.com/pytorch/pytorch/commit/86d94a23) | [增补 13 · 038](../data/confirmed_bugs/pytorch/bug_038_multilabel_margin_padding/) |
| [#185472](https://github.com/pytorch/pytorch/issues/185472) | bf16 下 hardtanh 边界梯度丢失 | Fixed | Closed | 有修复记录 | [#185840](https://github.com/pytorch/pytorch/pull/185840) · [78b98dad](https://github.com/pytorch/pytorch/commit/78b98dad) | [原表 · 028](../data/confirmed_bugs/pytorch/bug_028_hardtanh_bf16_boundary_grad/) |
| [#207881](https://github.com/pytorch/pytorch/issues/207881) | 返回重叠 unfold 视图时梯度错误 | Fixed | Closed | 有修复记录 | [#208664](https://github.com/pytorch/pytorch/pull/208664) · [6421330e](https://github.com/pytorch/pytorch/commit/6421330e) | [增补 3 · 032](../data/confirmed_bugs/pytorch/bug_032_aot_unfold_tangent_overlap/) |
| [#207888](https://github.com/pytorch/pytorch/issues/207888) | 广播后 masked_select 输出大小上界错误 | Fixed | Closed | 有修复记录 | [#208134](https://github.com/pytorch/pytorch/pull/208134) · [cb17fd29](https://github.com/pytorch/pytorch/commit/cb17fd29) | [增补 3 · 033](../data/confirmed_bugs/pytorch/bug_033_masked_select_broadcast_bound/) |

## 沿用上一版状态 · TensorFlow / XLA（30 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#116934](https://github.com/tensorflow/tensorflow/issues/116934) | 大参数下 igamma、igammac 结果超出 [0,1] | Open | Closed（自动） | 待核实修复 | [上游复现](https://github.com/tensorflow/tensorflow/issues/116934#issuecomment-5814163407) | [增补 13 · 037](../data/confirmed_bugs/tensorflow/bug_037_igamma_large_arguments_range/) |
| [#117547](https://github.com/tensorflow/tensorflow/issues/117547) | 未使用的空维度 argmin、argmax 导致 XLA 编译失败 | Open | Closed（自动） | 待核实修复 | 尚无确切修复记录 | [原表 · 023](../data/confirmed_bugs/tensorflow/bug_023_xla_argmin_dead_code_crash/) |
| [XLA #41122](https://github.com/openxla/xla/issues/41122) | erf 的 float32 结果随形状改变 | Fixed | Closed | 有修复记录 | [XLA #41167](https://github.com/openxla/xla/pull/41167) · [9b21f50d](https://github.com/openxla/xla/commit/9b21f50d) | [原表 · 001](../data/confirmed_bugs/tensorflow/bug_001_erf_shape_dependent_lowering/) |
| [XLA #42732](https://github.com/openxla/xla/issues/42732) | XLA 消去互逆函数对时忽略浮点特殊情况 | Fixed | Closed | 有修复记录 | [XLA #45560](https://github.com/openxla/xla/pull/45560) · [6a6c5cb3](https://github.com/openxla/xla/commit/6a6c5cb3) | [增补 13 · 035](../data/confirmed_bugs/tensorflow/bug_035_xla_inverse_pair_overflow/) |
| [#116436](https://github.com/tensorflow/tensorflow/issues/116436) | Grappler 错误移除非严格单调变换，改变极值下标 | Fixed | Closed（自动） | 有修复记录 | [#122826](https://github.com/tensorflow/tensorflow/pull/122826) · [上游复测](https://github.com/tensorflow/tensorflow/issues/116436#issuecomment-5514489761) | [原表 · 013](../data/confirmed_bugs/tensorflow/bug_013_grappler_argmin_monotonic/) |
| [#116933](https://github.com/tensorflow/tensorflow/issues/116933) | 长度为 1 的 softmax 偏离 1 一个 ULP | Fixed | Closed | 有修复记录 | [#127963](https://github.com/tensorflow/tensorflow/pull/127963) · [53369cfc](https://github.com/tensorflow/tensorflow/commit/53369cfc) | [增补 13 · 032](../data/confirmed_bugs/tensorflow/bug_032_softmax_singleton_ulp/) |
| [#116943](https://github.com/tensorflow/tensorflow/issues/116943) | 小负数的 SELU、ELU 发生精度损失 | Fixed | Closed | 有修复记录 | [#116947](https://github.com/tensorflow/tensorflow/pull/116947) · [7400d13d](https://github.com/tensorflow/tensorflow/commit/7400d13d) | [原表 · 021](../data/confirmed_bugs/tensorflow/bug_021_selu_elu_expm1/) |
| [#116945](https://github.com/tensorflow/tensorflow/issues/116945) | 微小非零复数的 sign 被算成零 | Fixed | Closed | 有修复记录 | [#116986](https://github.com/tensorflow/tensorflow/pull/116986) · [cfa54990](https://github.com/tensorflow/tensorflow/commit/cfa54990) | [原表 · 005](../data/confirmed_bugs/tensorflow/bug_005_complex_sign_eager/) |
| [#117286](https://github.com/tensorflow/tensorflow/issues/117286) | 大幅值相同元素的 moments 方差错误 | Fixed | Closed | 有修复记录 | [#129621](https://github.com/tensorflow/tensorflow/pull/129621) | [增补 13 · 033](../data/confirmed_bugs/tensorflow/bug_033_moments_large_identical_variance/) |
| [#117287](https://github.com/tensorflow/tensorflow/issues/117287) | CPU 的 top_k、sort、argsort 结果受 NaN 位置影响 | Fixed | Open | 有修复记录 | [e2c7deec](https://github.com/tensorflow/tensorflow/commit/e2c7deec) | [仓库候选](../confirmed-bugs/sources/tensorflow/bug_038_cpu_sort_nan_position/) |
| [#117546](https://github.com/tensorflow/tensorflow/issues/117546) | 复数 cumsum、cumprod 在 XLA 下编译失败 | Fixed | Closed（自动） | 有修复记录 | [#125286](https://github.com/tensorflow/tensorflow/pull/125286) · [上游确认已合入](https://github.com/tensorflow/tensorflow/pull/125286#issuecomment-5393964291) | [原表 · 025](../data/confirmed_bugs/tensorflow/bug_025_xla_cumsum_cumprod_complex_crash/) |
| [#117802](https://github.com/tensorflow/tensorflow/issues/117802) | 复数零的零次幂在 eager 下返回 NaN | Fixed | Closed | 有修复记录 | [#126876](https://github.com/tensorflow/tensorflow/pull/126876) | [原表 · 004](../data/confirmed_bugs/tensorflow/bug_004_complex_pow_zero/) |
| [#117803](https://github.com/tensorflow/tensorflow/issues/117803) | 双线性缩放在 XLA 下过度传播 NaN | Fixed | Closed | 有修复记录 | [#125562](https://github.com/tensorflow/tensorflow/pull/125562) | [原表 · 017](../data/confirmed_bugs/tensorflow/bug_017_resize_bilinear_nan_xla/) |
| [#117804](https://github.com/tensorflow/tensorflow/issues/117804) | XLA 的右侧 searchsorted 对 NaN 返回错误位置 | Fixed | Closed | 有修复记录 | [#117850](https://github.com/tensorflow/tensorflow/pull/117850) | [原表 · 019](../data/confirmed_bugs/tensorflow/bug_019_searchsorted_nan_xla/) |
| [#117807](https://github.com/tensorflow/tensorflow/issues/117807) | XLA 的 eigvalsh 处理大幅值矩阵时返回错误特征值 | Fixed | Open | 有修复记录 | [XLA #48092](https://github.com/openxla/xla/pull/48092) · [上游复测](https://github.com/tensorflow/tensorflow/issues/117807#issuecomment-7692107804) | [原表 · 009](../data/confirmed_bugs/tensorflow/bug_009_eigvalsh_large_xla/) |
| [#117862](https://github.com/tensorflow/tensorflow/issues/117862) | 分段最小值和最大值的结果受 NaN 位置影响 | Fixed | Closed（自动） | 有修复记录 | [#121273](https://github.com/tensorflow/tensorflow/pull/121273) | [原表 · 020](../data/confirmed_bugs/tensorflow/bug_020_segment_min_max_nan_position/) |
| [#117864](https://github.com/tensorflow/tensorflow/issues/117864) | XLA 对复数矩阵求特征值时结果错误 | Fixed | Closed | 有修复记录 | [#130003](https://github.com/tensorflow/tensorflow/pull/130003) | [原表 · 008](../data/confirmed_bugs/tensorflow/bug_008_eigvalsh_complex_xla/) |
| [#117962](https://github.com/tensorflow/tensorflow/issues/117962) | fake_quant 在 XLA 与 eager 下的舍入区间不一致 | Fixed | Closed | 有修复记录 | [#117965](https://github.com/tensorflow/tensorflow/pull/117965) · [#124718](https://github.com/tensorflow/tensorflow/pull/124718) · [62a368aa](https://github.com/tensorflow/tensorflow/commit/62a368aa) | [原表 · 011](../data/confirmed_bugs/tensorflow/bug_011_fake_quant_nudge_rounding/) |
| [#118034](https://github.com/tensorflow/tensorflow/issues/118034) | 向量化复数 log 对大幅值输入返回 NaN | Fixed | Open | 有修复记录 | [#130062](https://github.com/tensorflow/tensorflow/pull/130062) · [Eigen 修复已引入 master](https://github.com/tensorflow/tensorflow/pull/130062#issuecomment-7844243800) | [增补 13 · 036](../data/confirmed_bugs/tensorflow/bug_036_complex_log_vectorized_overflow/) |
| [#118673](https://github.com/tensorflow/tensorflow/issues/118673) | 含 NaN 的极值归约梯度错误地返回零 | Fixed | Closed | 有修复记录 | [#130066](https://github.com/tensorflow/tensorflow/pull/130066) | [原表 · 028](../data/confirmed_bugs/tensorflow/bug_028_xla_reduce_max_grad_nan/) |
| [#118674](https://github.com/tensorflow/tensorflow/issues/118674) | where 的未选中分支向梯度传播 NaN 或无穷值 | Fixed | Closed | 有修复记录 | [#129705](https://github.com/tensorflow/tensorflow/pull/129705) · [d86e9721](https://github.com/tensorflow/tensorflow/commit/d86e9721) | [原表 · 029](../data/confirmed_bugs/tensorflow/bug_029_xla_where_gradient_dead_branch/) |
| [#118675](https://github.com/tensorflow/tensorflow/issues/118675) | tanh 等在 float32 下饱和，优化后极值下标改变 | Fixed | Closed | 有修复记录 | [#122826](https://github.com/tensorflow/tensorflow/pull/122826) | [原表 · 014](../data/confirmed_bugs/tensorflow/bug_014_grappler_monotonic_saturation/) |
| [#118701](https://github.com/tensorflow/tensorflow/issues/118701) | 融合批归一化产生负方差与 NaN | Fixed | Closed | 有修复记录 | [#125679](https://github.com/tensorflow/tensorflow/pull/125679) · [#126117](https://github.com/tensorflow/tensorflow/pull/126117) · [#126263](https://github.com/tensorflow/tensorflow/pull/126263) · [2df58eec](https://github.com/tensorflow/tensorflow/commit/2df58eec) | [原表 · 027](../data/confirmed_bugs/tensorflow/bug_027_xla_fused_batchnorm_negative_variance/) |
| [#119380](https://github.com/tensorflow/tensorflow/issues/119380) | GPU 动态输出大小错误，影响 unique、boolean_mask 等 | Fixed | Closed | 有修复记录 | [#125660](https://github.com/tensorflow/tensorflow/pull/125660) · [XLA #47509](https://github.com/openxla/xla/pull/47509) · [e54cb5e4](https://github.com/tensorflow/tensorflow/commit/e54cb5e4) | [增补 13 · 034](../data/confirmed_bugs/tensorflow/bug_034_gpu_dynamic_size_16bit/) |
| [#119429](https://github.com/tensorflow/tensorflow/issues/119429) | Grappler 错误消去连续两次倒数 | Fixed | Closed | 有修复记录 | [#123195](https://github.com/tensorflow/tensorflow/pull/123195) | [原表 · 016](../data/confirmed_bugs/tensorflow/bug_016_grappler_reciprocal_involution/) |
| [#119430](https://github.com/tensorflow/tensorflow/issues/119430) | 含零的 cumprod 梯度错误 | Fixed | Closed | 有修复记录 | [#120282](https://github.com/tensorflow/tensorflow/pull/120282) | [原表 · 006](../data/confirmed_bugs/tensorflow/bug_006_cumprod_gradient_zero/) |
| [#119476](https://github.com/tensorflow/tensorflow/issues/119476) | xlogy、xlog1py 在零点的梯度错误 | Fixed | Closed | 有修复记录 | [#119869](https://github.com/tensorflow/tensorflow/pull/119869) | [原表 · 030](../data/confirmed_bugs/tensorflow/bug_030_xlogy_xlog1py_gradient_zero/) |
| [#119477](https://github.com/tensorflow/tensorflow/issues/119477) | 奇异矩阵的行列式梯度计算失败 | Fixed | Closed（自动） | 有修复记录 | [#122823](https://github.com/tensorflow/tensorflow/pull/122823) · [上游确认已合入](https://github.com/tensorflow/tensorflow/pull/122823#issuecomment-5045211744) | [原表 · 007](../data/confirmed_bugs/tensorflow/bug_007_det_gradient_singular_crash/) |
| [#120578](https://github.com/tensorflow/tensorflow/issues/120578) | bessel_i1 在零点的梯度错误 | Fixed | Closed | 有修复记录 | [#120944](https://github.com/tensorflow/tensorflow/pull/120944) | [原表 · 002](../data/confirmed_bugs/tensorflow/bug_002_bessel_i1_gradient_zero/) |
| [#121629](https://github.com/tensorflow/tensorflow/issues/121629) | erfinv 在接近 ±1 时损失精度 | Fixed | Closed | 有修复记录 | [#121644](https://github.com/tensorflow/tensorflow/pull/121644) | [原表 · 010](../data/confirmed_bugs/tensorflow/bug_010_erfinv_eager_precision/) |

## TVM（32 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#19570](https://github.com/apache/tvm/issues/19570) | ONNX Resize 非整数缩放比例的坐标错误 | Fixed | Open | PR 进行中 | [#19698](https://github.com/apache/tvm/pull/19698) | [历史补录](../confirmed-bugs/sources/tvm/bug_018_onnx_resize_noninteger_coordinates/) |
| [#21227](https://github.com/apache/tvm/issues/21227) | squeeze 将两个动态维度误删，矩阵变标量 | Fixed | Open | PR 进行中 | [#21228](https://github.com/apache/tvm/pull/21228) | [12 月新增](../confirmed-bugs/sources/tvm/bug_028_squeeze_dynamic_dimensions/) |
| [#21230](https://github.com/apache/tvm/issues/21230) | clamp 的符号化标量边界导致导入失败 | Fixed | Open | PR 进行中 | [#21236](https://github.com/apache/tvm/pull/21236) | [12 月新增](../confirmed-bugs/sources/tvm/bug_029_clamp_symbolic_scalar/) |
| [#21231](https://github.com/apache/tvm/issues/21231) | max_pool3d 省略 stride 时导入失败 | Fixed | Open | PR 进行中 | [#21235](https://github.com/apache/tvm/pull/21235) | [12 月新增](../confirmed-bugs/sources/tvm/bug_030_max_pool3d_default_stride/) |
| [#21232](https://github.com/apache/tvm/issues/21232) | 额外广播循环触发 DLight GEMV 调度崩溃 | Fixed | Open | PR 进行中 | [#21237](https://github.com/apache/tvm/pull/21237) | [12 月新增](../confirmed-bugs/sources/tvm/bug_031_gemv_extra_broadcast_loop/) |
| [#21233](https://github.com/apache/tvm/issues/21233) | 移除未用参数时把保留的标量再次提升为形状参数 | Fixed | Open | PR 进行中 | [#21234](https://github.com/apache/tvm/pull/21234) | [12 月新增](../confirmed-bugs/sources/tvm/bug_032_duplicate_scalar_shape_parameter/) |
| [#19419](https://github.com/apache/tvm/issues/19419) | DLight GEMV 调度读取缺失属性而崩溃 | Fixed | Closed | 有修复记录 | [#19453](https://github.com/apache/tvm/pull/19453) | [原表 · 001](../data/confirmed_bugs/tvm/bug_001_gemv_keyerror/) |
| [#19420](https://github.com/apache/tvm/issues/19420) | ONNX Softmax 等忽略旧版 opset 的轴语义 | Fixed | Closed | 有修复记录 | [#19428](https://github.com/apache/tvm/pull/19428) | [原表 · 002](../data/confirmed_bugs/tvm/bug_002_softmax_opset11/) |
| [#19435](https://github.com/apache/tvm/issues/19435) | ONNX ScatterElements 忽略 reduction 属性 | Fixed | Closed | 有修复记录 | [#19527](https://github.com/apache/tvm/pull/19527) | [原表 · 003](../data/confirmed_bugs/tvm/bug_003_scatter_reduction/) |
| [#19436](https://github.com/apache/tvm/issues/19436) | ONNX Gather 负索引处理错误 | Fixed | Closed | 有修复记录 | [#19525](https://github.com/apache/tvm/pull/19525) | [原表 · 004](../data/confirmed_bugs/tvm/bug_004_gather_negative_idx/) |
| [#19437](https://github.com/apache/tvm/issues/19437) | ONNX CumSum 忽略 axis 参数 | Fixed | Closed | 有修复记录 | [#19467](https://github.com/apache/tvm/pull/19467) | [原表 · 005](../data/confirmed_bugs/tvm/bug_005_cumsum_axis/) |
| [#19451](https://github.com/apache/tvm/issues/19451) | scatter_elements、scatter_nd 在 CUDA 下编译失败 | Fixed | Closed | 有修复记录 | [#19497](https://github.com/apache/tvm/pull/19497) | [原表 · 006](../data/confirmed_bugs/tvm/bug_006_scatter_elements_cuda/) |
| [#19452](https://github.com/apache/tvm/issues/19452) | isnan、isinf、isfinite 在 VM 代码生成时失败 | Fixed | Closed | 有修复记录 | [#19492](https://github.com/apache/tvm/pull/19492) | [原表 · 007](../data/confirmed_bugs/tvm/bug_007_isnan_isinf_not_implemented/) |
| [#19517](https://github.com/apache/tvm/issues/19517) | DLight 四维张量非末轴归约调度失败 | Fixed | Closed | 有修复记录 | [#20057](https://github.com/apache/tvm/pull/20057) | [历史补录](../confirmed-bugs/sources/tvm/bug_019_dlight_nonlast_axis_reduction/) |
| [#19524](https://github.com/apache/tvm/issues/19524) | CUDA 转置卷积带输出填充时结果错误 | Fixed | Closed | 有修复记录 | [#20169](https://github.com/apache/tvm/pull/20169) | [历史补录](../confirmed-bugs/sources/tvm/bug_020_conv_transpose_output_padding/) |
| [#19571](https://github.com/apache/tvm/issues/19571) | ONNX TopK 标量 K 解析失败 | Fixed | Closed | 有修复记录 | [#19573](https://github.com/apache/tvm/pull/19573) | [原表 · 008](../data/confirmed_bugs/tvm/bug_008_topk_crash/) |
| [#19572](https://github.com/apache/tvm/issues/19572) | ONNX Relu、Sign、ReduceMax、ReduceMin 对 NaN 处理不一致 | Fixed | Closed | 有修复记录 | [#19750](https://github.com/apache/tvm/pull/19750) · [#19674](https://github.com/apache/tvm/pull/19674) · [#19755](https://github.com/apache/tvm/pull/19755) | [原表 · 012](../data/confirmed_bugs/tvm/bug_012_relu_sign_nan_propagation/) |
| [#19574](https://github.com/apache/tvm/issues/19574) | ONNX BatchNormalization 默认推理模式导入错误 | Fixed | Closed | 有修复记录 | [#19818](https://github.com/apache/tvm/pull/19818) | [原表 · 013](../data/confirmed_bugs/tvm/bug_013_batchnorm_legalize_training/) |
| [#19575](https://github.com/apache/tvm/issues/19575) | 拼接后维度重排不支持负轴 | Fixed | Closed | 有修复记录 | [#19588](https://github.com/apache/tvm/pull/19588) | [原表 · 009](../data/confirmed_bugs/tvm/bug_009_reorder_permute_concat_neg_axis/) |
| [#19576](https://github.com/apache/tvm/issues/19576) | AdjustMatmulOrder 处理多维批量矩阵乘链时崩溃 | Fixed | Open | 有修复记录 | [#19650](https://github.com/apache/tvm/pull/19650) | [历史补录](../confirmed-bugs/sources/tvm/bug_021_adjust_matmul_order/) |
| [#19577](https://github.com/apache/tvm/issues/19577) | 原地计算错误复用仍然有效的输入缓冲区 | Fixed | Closed | 有修复记录 | [#19644](https://github.com/apache/tvm/pull/19644) | [原表 · 010](../data/confirmed_bugs/tvm/bug_010_dataflow_inplace_liveness/) |
| [#19578](https://github.com/apache/tvm/issues/19578) | 零长度维度的矩阵乘和归约返回未初始化结果 | Fixed | Open | 有修复记录 | [#19680](https://github.com/apache/tvm/pull/19680) | [历史补录](../confirmed-bugs/sources/tvm/bug_022_zero_length_matmul_reduction/) |
| [#19579](https://github.com/apache/tvm/issues/19579) | 浮点 min、max 及派生运算的 NaN 传播错误 | Fixed | Open | 有修复记录 | [TIRx #31](https://github.com/apache/tvm-tirx/pull/31) · [TIRx #23](https://github.com/apache/tvm-tirx/pull/23) | [原表 · 011](../data/confirmed_bugs/tvm/bug_011_nan_propagation/) |
| [#19688](https://github.com/apache/tvm/issues/19688) | ONNX GridSample 五维输入导入失败 | Fixed | Closed | 有修复记录 | [#19816](https://github.com/apache/tvm/pull/19816) | [原表 · 015](../data/confirmed_bugs/tvm/bug_015_gridsample_5d_crash/) |
| [#19689](https://github.com/apache/tvm/issues/19689) | ONNX AffineGrid 无法导入三维网格 | Fixed | Closed | 有修复记录 | [#19863](https://github.com/apache/tvm/pull/19863) | [历史补录](../confirmed-bugs/sources/tvm/bug_023_affine_grid_3d/) |
| [#19690](https://github.com/apache/tvm/issues/19690) | AffineGrid 无法处理 align_corners=0 | Fixed | Closed | 有修复记录 | [#19864](https://github.com/apache/tvm/pull/19864) | [历史补录](../confirmed-bugs/sources/tvm/bug_024_affine_grid_align_corners/) |
| [#19691](https://github.com/apache/tvm/issues/19691) | LayerNormalization 缺省偏置的形状和类型错误 | Fixed | Closed | 有修复记录 | [#19772](https://github.com/apache/tvm/pull/19772) | [原表 · 016](../data/confirmed_bugs/tvm/bug_016_layernorm_bias_shape/) |
| [#19692](https://github.com/apache/tvm/issues/19692) | ONNX CumSum exclusive 模式触发断言 | Fixed | Closed | 有修复记录 | [#19773](https://github.com/apache/tvm/pull/19773) | [原表 · 014](../data/confirmed_bugs/tvm/bug_014_cumsum_exclusive/) |
| [#19693](https://github.com/apache/tvm/issues/19693) | ONNX NonMaxSuppression 无法处理一维单元素输入 | Fixed | Closed | 有修复记录 | [#19843](https://github.com/apache/tvm/pull/19843) | [历史补录](../confirmed-bugs/sources/tvm/bug_025_nms_single_element_input/) |
| [#19694](https://github.com/apache/tvm/issues/19694) | 转置卷积的膨胀率和布局在 lowering 时处理不完整 | Fixed | Open | 有修复记录 | [#19842](https://github.com/apache/tvm/pull/19842) · [#19899](https://github.com/apache/tvm/pull/19899) | [历史补录](../confirmed-bugs/sources/tvm/bug_026_conv_transpose_dilation_layout/) |
| [#19695](https://github.com/apache/tvm/issues/19695) | nn.dropout 在推理模式触发 VM 代码生成失败 | Fixed | Closed | 有修复记录 | [#19841](https://github.com/apache/tvm/pull/19841) | [历史补录](../confirmed-bugs/sources/tvm/bug_027_dropout_inference_codegen/) |
| [#19696](https://github.com/apache/tvm/issues/19696) | attention 无法处理符号化批次维度 | Fixed | Closed | 有修复记录 | [#19779](https://github.com/apache/tvm/pull/19779) | [原表 · 017](../data/confirmed_bugs/tvm/bug_017_attention_symbolic_batch/) |

## IREE · 沿用原分类（7 项）

| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |
|---|---|---|---|---|---|---|
| [#24180](https://github.com/iree-org/iree/issues/24180) | float64 运算的缓冲区大小与输出不匹配 | Open | Open | 待核实修复 | 沿用 IREE 快照 | [原表 · 004](../data/confirmed_bugs/iree/bug_004_f64_demote_buffer_mismatch/) |
| [#24228](https://github.com/iree-org/iree/issues/24228) | 加权 SoftmaxCrossEntropyLoss 均值归约错误 | Open | Open | 待核实修复 | 沿用 IREE 快照 | [原表 · 002](../data/confirmed_bugs/iree/bug_002_sceloss_weight_mean/) |
| [#24230](https://github.com/iree-org/iree/issues/24230) | ONNX Unique 导致编译器崩溃 | Open | Open | 待核实修复 | 沿用 IREE 快照 | [原表 · 006](../data/confirmed_bugs/iree/bug_006_unique_segfault/) |
| [#24265](https://github.com/iree-org/iree/issues/24265) | 多轴和负索引 ReduceMax、ReduceMin 导致编译器崩溃 | Open | Open | 待核实修复 | 沿用 IREE 快照 | [原表 · 007](../data/confirmed_bugs/iree/bug_007_reduce_segfault/) |
| [#24585](https://github.com/iree-org/iree/issues/24585) | Pad wrap 模式导致编译挂起 | Open | Open | 待核实修复 | 沿用 IREE 快照 | [原表 · 005](../data/confirmed_bugs/iree/bug_005_pad_wrap_hang/) |
| [#24181](https://github.com/iree-org/iree/issues/24181) | ReduceProd keepdims=0 形状 lowering 失败 | Fixed | Closed | 有修复记录 | [torch-mlir #4540](https://github.com/llvm/torch-mlir/pull/4540) | [原表 · 001](../data/confirmed_bugs/iree/bug_001_reduceprod_keepdims0/) |
| [#24229](https://github.com/iree-org/iree/issues/24229) | ReverseSequence 特定 batch_axis 与 time_axis 下结果错误 | Fixed | Closed | 有修复记录 | [LLVM #195359](https://github.com/llvm/llvm-project/pull/195359) | [原表 · 003](../data/confirmed_bugs/iree/bug_003_reverse_sequence/) |

## 数据来源与范围

以[12 月 16 日仓库快照](https://github.com/wuyii8941/submission-artifact/tree/e4057d76ad10c1ef88d09ab0344eb9fcdab91120)为起点，按描述及复现条件匹配匿名目录。本轮重新读取了三栈 **106 个代表 issue** 的作者与页面状态，均与本表一致；IREE 沿用。所有 15 个进行中 PR 类报告和 7 个仅有已关闭未合并 PR 类报告均有关键 PR 元数据核对。已有修复记录类沿用提供的逐项审计，并补入上游明确确认的链接。

本次统计衡量报告与修复 PR 的对应关系。没有重新执行全部用例，也未对全部历史报告重新开展独立根因审计。判断报告是否来自论文原始实验，仍需对照运行日志，尤其是账号历史及候选区补入的报告。

来源目录有两类：93 项链接到原有匿名用例目录，20 项使用本附录新增的匿名来源索引。来源索引若未打包脚本，会明确说明，并指向上游报告；不会把目录索引当作已完成最小化或实验归属核验。原有 102 条目录及其旧口径快照完整保留，其中 9 条未纳入本次指定范围，详见[范围对照](SCOPE.md)。

[逐项结构化清单](status.json) · [上游页面快照](upstream_snapshot.json) · [逐项输入记录](records.tsv) · [归档复现目录](../data/confirmed_bugs/)

验证命令：`python3 tools/check_confirmed_bugs.py`。
