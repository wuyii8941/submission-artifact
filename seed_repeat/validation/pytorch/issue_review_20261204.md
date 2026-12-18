# 163 上 PyTorch issue 草稿独立审查，2026-12-04

审查对象是当前 [正式目录](../issue_drafts/README.md) 中 M45–M68 的 24 份，以及 [12 月 4 日精简目录](../issue_review_20261204/) 中的 M45、M49、M51、M58。归档目录里的旧编号不参与计数。本报告中的“可用”表示技术证据足以写 issue；上游是否首次报告、是否适合原文提交另列。

**23/24 份原稿的核心现象在两套指定构建上独立复现。** 其中 17 份在 eager 通过后产生所述编译或运行异常，6 份进程正常结束但值、dtype 或梯度与参考不一致。另 1 份 M63 有两版归档复现记录，本次仅独立验证 eager 填充语义。4 份精简版全部在两个构建上逐字复现，它们属于上述 23 份。**至少 M48 是已有上游报告的同一问题。不能从这组证据得出“24 个上游新 issue”或“24 个独立根因”。**

## 逐份意见

每个编号链接到 11 月 30 日的实际执行目录，包括从 Markdown 提取的脚本、stdout、stderr 和带源码哈希的回执。11 月 25 日有对应的 [独立目录](runs/1125/)。各项控制实验另有[脚本、日志与回执](controls/)。“未找到精确重复”仅限所查 PyTorch issues 和 PR。[检索词和返回结果](upstream_search.json)

| 草稿 | 实测、独立对照与上游关系 | 技术审稿结论 |
|---|---|---|
| [M45](runs/1130/M45_revised/) 重叠视图梯度 | 只读返回中间张量的两个相交窗口，中间梯度手算为 10；eager 为 10，AOT eager 为 12，返回 clone 后两者为 10。原稿同时复现 CPU Inductor。#202364 涉及原位修改视图元数据。 | **精简版可用。** 保留权重与手算，避免把一次观察到的写入次序定为根因。 |
| [M46](runs/1130/M46/) instance_norm | CUDA 的 inference_mode 路径在 AOT 的 assert_functional_graph 失败。将上下文换成 no_grad 后成功。 | **可报告，小修。** 报错阶段写到 AOT 图检查，附 copy_ 到 repeat 的栈。示例显式标明使用输入统计量。 |
| [M47](runs/1130/M47/) var | 非恒定输入且自由度为零时 eager 警告并返回 inf，反向可执行但梯度含无穷；恒定输入给 NaN。动态编译原稿触发 ZeroDivisionError，correction=1 通过。 | **改写预期。** 报合法运行路径上的内部异常。用固定非恒定输入，不承诺所有输入皆为 inf 或梯度有限。 |
| [M48](runs/1130/M48/) 转置卷积 | 手算中心像素约 −0.165839，两次连续布局调用都正确，第二次改成 channels_last 得 +0.227408。纯 eager 即可触发。上游报告同样的退化输出形状、布局顺序与 cuDNN plan cache 冲突。 | **症状成立，已有精确重复。** 补充材料可并入 [#207239](https://github.com/pytorch/pytorch/issues/207239)。此结论不推断谁先发现。 |
| [M49](runs/1130/M49_revised/) addr dtype | 同一 CPU 调用 eager 为 float32，编译为 float16。只把 self 改成二维或换 float16，两边即一致。#203771 已涉及零维 self 的 meta dtype，但 PR 描述默认模式仍使用原分解。 | **精简版技术上可用。** 加上 [相关 PR #203771](https://github.com/pytorch/pytorch/pull/203771)，将期望限定为两种模式 dtype 一致。 |
| [M50](runs/1130/M50/) roll/unfold | 动态 CUDA 编译在选择 index dtype、计算符号边界时触发 AssertionError: -3；静态模式数值一致。#181624 虽也包含 roll 与 unfold，但栈落在调度器融合。 | **可报告。** 加本例堆栈，避免仅凭算子相同与 [#181624](https://github.com/pytorch/pytorch/issues/181624) 合并。 |
| [M51](runs/1130/M51_revised/) 整数 fmod | 单元素 cummax 仍为 3；fmod(3, −10) 应为 3，CUDA 编译返回 −7，生成内核中已经是 −7。移除 cummax 或使用正除数，输出均为 3。已知 #194345 是大商浮点输入。 | **精简版可用。** 精确整数结果和两个对照足够。 [fmod 语义](https://docs.pytorch.org/docs/stable/generated/torch.fmod.html) · [相关旧报](https://github.com/pytorch/pytorch/issues/194345) |
| [M52](runs/1130/M52/) native_group_norm | 补跑 eager 反向，三个梯度全部有限。动态编译反向失败，静态反向执行成功。异常落在 Inductor 的 TypedExpr/index_expr。#207454 的同文异常落在 ValueRanges.mul。 | **可报告，小修。** 给出 eager backward，限定低层 native_group_norm 及返回三个值的条件。[相邻报告](https://github.com/pytorch/pytorch/issues/207454) |
| [M53](runs/1130/M53/) 复数 lerp | eager 前反向通过；CPU Inductor 的 _lerp_scalar 尝试以有序关系比较 complex 和 float。把权重替换为实数后成功。上游有 strict CUDA 专项工作。 | **可报告。** 明示 CPU、Python complex 标量、默认模式，列出 [相关 CUDA PR](https://github.com/pytorch/pytorch/pull/203817)。 |
| [M54](runs/1130/M54/) 标量 take | 输入为标量，索引 0 合法；对图内 tan 的结果取值时 lowering 抛 NotImplementedError: View；直接取输入时成功。 | **可用。** 附 select/get_stride 栈，并保留合法索引 0。 |
| [M55](runs/1130/M55/) bool attention | 用户给 bool 的 v 设置了显式浮点转换，输入均未要求梯度。编译器的 pattern_matcher.refresh_arg 尝试设梯度而失败，换成浮点 v 后成功。 | **可用。** 把栈和显式转换放在同一段，避免误解成“要求 bool 张量可求导”。 |
| [M56](runs/1130/M56/) 动态矩阵加标量 | eager 正常，动态 CUDA 遇到 CPU/CUDA 设备不匹配，静态编译正确。符合公开张量运算习惯的 [a @ b + s](controls/M56_public/) 同样失败。 | **换主示例后可用。** 用矩阵在左的写法，省去 Python 标量能否作 torch.add 首参的争议。 |
| [M57](runs/1130/M57/) 标量在 add 首位 | eager 接受，编译在 _is_addcdiv_fma_eligible 读标量 .meta 时失败。将标量改为张量、或[交换两个加数](controls/M57_public/)，公开签名的形式通过。 | **改为兼容性或诊断问题。** torch.add 文档将 input 列作 Tensor。保留实现崩溃，收窄所宣称的 API 保证。[API 签名](https://docs.pytorch.org/docs/2.15/generated/torch.add.html) |
| [M58](runs/1130/M58_revised/) cumsum/full | 原 fill 值存为 float32 后精确等于 1。单元素 int32 前缀和 eager 得 1，编译得 0；关闭 pattern matcher 恢复 1。安装源码的 post_grad.py 对整数输出直接执行 int(fill_value)。旧报是丢失输出 dtype。 | **精简版可用。** 本例两边输出 dtype 都正确，错误在数值。[旧报 #189518](https://github.com/pytorch/pytorch/issues/189518) |
| [M59](runs/1130/M59/) 调度依赖环 | CUDA eager 成功，内存规划遍历实际给出了环；关闭 nested reduction 后编译成功。 | **可报告。** 附环路径；与 M60 共享开关，尚不能凭此认定同根或完全独立。 |
| [M60](runs/1130/M60/) foreach_abs | CUDA eager 成功，编译在 plan_from_topology 解包失败；关闭 nested reduction 后编译成功。 | **可报告，小修。** 标明使用下划线接口，附调度栈，关联 M59。在有共同修复证据前单列症状。 |
| [M61](runs/1130/M61/) max_unpool2d | 由非重叠 max_pool2d 产生合法索引。eager 反向成功，动态编译在 joint graph 的拓扑排序失败，静态反向通过。 | **可用。** 保留索引来源及反向阶段。 |
| [M62](runs/1130/M62/) 动态复数卷积 | eager 反向成功，动态 CUDA 触发 SIMD 迭代范围 CantSplit，静态反向成功。#207460 的表达式和触发图不同，但失败层及空间维度压缩相近。#204997、#207459 也属相邻问题。 | **真实候选，暂缓声称独立新根因。** 先与 [#207460](https://github.com/pytorch/pytorch/issues/207460)、[#207459](https://github.com/pytorch/pytorch/issues/207459)、[#204997](https://github.com/pytorch/pytorch/issues/204997) 对照，必要时补充到已有报告。 |
| M63 布尔 padding | 原仓库记录两个指定版本的异常；本次独立验证 CPU/CUDA 上 eager 的填充位置均为 False，内部原值为 True。草稿同时涉及生成代码的越界读取，本次没有执行该 CUDA 编译路径。 | **保留为有归档证据的候选。** 不能标成“本次独立复现”。把可见布尔值错误和内存安全判断分别核验。[本次参考结果](controls/M63_eager_only/stdout.log) |
| [M64](runs/1130/M64/) 符号尺寸除法 | 101/3 乘全 1 张量有精度差，但默认 assert_close 通过。对 linear 插值，按精确有理数坐标和原始 FP64 输入计算参考；eager 和静态编译误差均约 2.66e−13，动态为 1.65e−4，默认容差下 62/67 个值失败。 | **证据充分，收窄草稿。** 首例用 linear 前向和独立参考；原稿推广到所有线性族模式及反向的结论，不能从这段复现程序得出。[有理数参考](controls/M64_resize_ref/example.py) · [误差明细](controls/M64_resize_ref/stdout.log) |
| [M65](runs/1130/M65/) combinations | complex64 CUDA eager 返回 (3, 2)；编译对 aten.index.Tensor 输出的实际 strides 报错，改 float32 后成功。 | **可报告。** 给期望和实际 strides。要断言具体 meta 注册函数有错，还需单独验证该算子的真实输出与 fake 输出。 |
| [M66](runs/1130/M66/) solve_triangular | CPU complex64 三角系统 eager 反向成功，编译反向在 aten.linalg_solve_triangular.default 返回时触发 stride assertion，实数对照通过。 | **可报告。** 保留 backward 和 CPU 条件，给出触发断言的算子。 |
| [M67](runs/1130/M67/) masked_select | 10 个输入广播到 (3, 10)，全 True 应选 30 个。eager 返回 30，Inductor 以及编译后的 eager 后端都强加上界 10。改为同大小 mask 后通过。安装源码以 self.numel() 推导上界。 | **可用。** 直接给出 FakeTensor 上界与合法广播的冲突。[eager 后端复核](controls/M67_backend_eager/) · [广播契约](https://docs.pytorch.org/docs/stable/generated/torch.masked_select.html) |
| [M68](runs/1130/M68/) pow.Scalar | 整数标量底数配转置整数张量，eager 与编译包装器对结果 stride 的预期不一致；同形状 contiguous 对照成功。 | **可报告。** 附输出 stride 与包装器断言。与历史涉及 SymInt 的 pow 重载错误症状不同，本例底数是常量整数。 |

## 提交准备度

四份精简稿的问题描述、可执行代码和实际/预期结果均足以让维护者验证。在技术优先级上，M45、M51、M58 是证据最直接的静默错误，M49 有稳定的 dtype 对照，补上相关 PR 后更容易判断分工。M64 与 M67 也有独立参考可以解释哪个行为正确。异常类报告可从每条运行目录取完整 stderr，并保留对该问题有辨识力的短栈。只比较 shape 的控制实验仅证明对应路径可执行。

所有这些稿件据任务描述由 AI 协助生成，现有 24 份原稿及 4 份精简稿都缺少明确的 AI 内容标识和作者本人的说明。按 PyTorch 现行要求，**没有一份适合将当前全文原样粘贴提交**。需要由实际负责的人说明自己核验了什么、现象为何重要，标注 AI 生成内容。技术证据可作为其依据。编译问题使用 torch.compile 模板；它也给出了 fuzzer 数值比较、环境和复现信息的要求。没有据此对作者的个人核验情况作推断。[上游 AI 政策](https://github.com/pytorch/pytorch/blob/main/AI_POLICY.md) · [torch.compile 报告模板](https://github.com/pytorch/pytorch/blob/main/.github/ISSUE_TEMPLATE/pt2-bug-report.yml)

## 范围与可复核记录

- 从原稿代码块直接提取、独立进程和空缓存各跑一次。两套 wheel 都是 CUDA 13.2，T4、驱动 580.95.05。11 月 25 日 torch commit 823c872fd5、Python 3.11.18；11 月 30 日 af1d942f8f、Python 3.11.15。原稿统一写的 Python 3.11.15 只适合后者。[11 月 25 日环境](controls/env_1125/stdout.log) · [11 月 30 日环境](controls/env_1130/stdout.log) · [运行脚本](replay.py)
- 测试在主机 163 进行。每份草稿的正例按所用设备运行，小写 eager backend 指经 torch.compile 的 eager 后端，普通 eager 表示未编译。32 个后续控制任务包括两个环境采集。原文中的每个附带版本、设备、算子变种和根因断言没有自动继承“已复现”结论。[单因素对照](controls.py) · [补充判别](boundary.py)
- 审查时官方索引已列出较新的 12 月 3 日 cu132 构建。163 连接两个官方下载主机的请求均超时；本报告不把 11 月 30 日标作 12 月 4 日最新版本，也不声称这些现象在更新构建上仍然存在。[官方构建索引](https://download.pytorch.org/whl/nightly/cu132/torch/)
- 每个编号都检索了 PyTorch 的 issue 和 PR。M48 有直接对应的已发布材料；M62 等条目保留相关报告并说明不确定性。其余无精确匹配不能证明首次发现。本次没有提交任何报告、评论或 PR，也没有改写原稿。
