# 消融结果（2026-12-04）

设置与主实验 C 完全相同：目标构建 2.16.0.dev20261125+cu132、seed 2026、每组 100k 程序、1 GPU × 2 worker、实时覆盖。
后处理与主实验同一流程、同一标准：triage → 新进程重放 2/2 → minimize → 诊断变体（inductor / eager / aot_eager / 1-ulp 敏感度 / emulate_precision_casts / fallback_random / no-TF32）→ 自动规则 → 人工判定。
能对应到 M01–M68 的按原编号计；不在其中的新根因单独编号 N01–N07（work/new_rcs.json，复现脚本在 rootcause/repro_new/，均已在新进程里 2/2 复现）。

## 1. 主表

| 配置 | 去掉的阶段 | 告警 crash / numeric | 重放成立的告警簇 | 根因数（class 1 / 2） | 与 C 共有 | 行覆盖 | 分支覆盖 | K2 |
|---|---|---|---|---|---|---|---|---|
| C（完整） | — | 1,721 / 935 | 611 | **41**（29 / 12） | 41 | 107,515 | 22,732 | 42,494 |
| NS（−结构） | 阶段 1：只用 TorchFuzz 算子图 | 1,435 / 1,078 | 465 | **6**（4 / 2） | 5 | 88,264 | 16,823 | 16,653 |
| NC（−条件） | 阶段 2：原生尺寸 / 数值，无布局 / 缩放，只用 dynamic | 463 / 1,119 | 508 | **33**（23 / 10） | 29 | 107,985 | 22,799 | 39,377 |
| NF（−反馈） | 阶段 3：无语料、无探测、无切换点，OpInfo 比例固定 32.7% | 1,885 / 1,149 | 882 | **41**（29 / 12） | 32 | 108,241 | 23,036 | 61,847 |
| −验证（由 C 直接算） | 阶段 4：只看 crash | — | — | **28**（执行反向）/ **22**（不执行反向） | 28 / 22 | 同 C | 同 C | 同 C |
| A（TorchFuzz） | 阶段 1–3 | 127 / 1,476 | 579 | **6**（4 / 2） | 4 | 87,124 | 16,531 | 22,949 |

按程序数的根因发现曲线（某根因所有告警簇成员中最早的程序编号；rc_discovery.json）：

| 程序数 | 10k | 20k | 30k | 50k | 70k | 100k |
|---|---|---|---|---|---|---|
| C | 17 | 24 | 28 | 32 | 36 | 41 |
| NF（−反馈） | 19 | 24 | 30 | 38 | 38 | 41 |
| NC（−条件） | 16 | 21 | 23 | 26 | 29 | 33 |
| NS（−结构） | 2 | 3 | 4 | 5 | 6 | 6 |
| A | 2 | 5 | 6 | 6 | 6 | 6 |

## 2. 结论（单个种子）

- **阶段 1（结构）贡献最大**：去掉后 41 → 6，与 A 相同；覆盖和 K2 也降到 A 的水平（行 88k vs 87k）。
- **阶段 2（条件）有贡献**：41 → 33，C 的 12 个根因丢失（M01 M02 M04 M06 M10 M16 M32 M39 M46 M53 M56 M62）；NC 另找到 4 个（M41 M49 N01 N02）。覆盖几乎不变（行 108.0k vs 107.5k），K2 略低（39.4k vs 42.5k）。
- **阶段 3（决策反馈）在这次 100k、单种子的运行里看不出收益**：NF 同样是 41 个根因，发现速度不慢于 C（30k 时 30 vs 28，50k 时 38 vs 32），行 / 分支覆盖略高，K2 反而高很多（61.8k vs 42.5k）。两者共有 32 个，各自独有 9 个：
  - C 独有：M13 M16 M35 M39 M42 M53 M56 M62 M66；
  - NF 独有：M17 M19 M54，以及新根因 N01 N03 N04 N05 N06 N07。
  - 这说明根因集合的差异主要来自随机性，而不是反馈机制。要确认是否真无差别需要多个种子，单种子下的 ±9 个可能就在运行间波动范围内。
- **阶段 4（验证）**：按主实验 C 直接算，只看 crash 时 41 → 28（执行反向）/ 22（不执行反向）。
- 新根因：NC 有 2 个（N01 N02），NF 有 6 个（N01 N03–N07），NS 没有。class 1 指已有 GitHub issue/PR 描述，class 2 指只读检索没有找到对应报告。N01–N07 都不在 M01–M68 里，主实验各组也没有对应的告警：主实验各组没有整型 linspace / logspace 和 _unsafe_masked_index 的告警；B 的两个 ldexp 告警（69449、69609）eager 与编译的输出 dtype 相同（已核对），不是 N04。

## 3. 新根因（只在消融组出现）

| 编号 | 类型 | class | 组件 | 机制 | 已有报告 | 组 / 告警 |
|---|---|---|---|---|---|---|
| N01 | 错误结果 | 1 | refs.linspace（整型） | 浮点端点的整型 linspace：分解在浮点里插值、最后截断，eager 先把端点转成整型；`linspace(4.3, 0, 50, dtype=int16)` 前几项 eager [4,3,3,3] vs 编译 [4,4,4,4] | #137546；修复 PR #187396 已关闭未合并 | NC 84029，NF 41671 |
| N02 | crash | 2 | joint-graph 常量折叠（dynamic） | 全 True 的 bool 张量（实数张量的 isreal / ones_like）reshape 后按符号 numel 算出的次数 repeat，常量折叠后图里引用了已不存在的 SymInt 节点，KeyError: pow_1 / mul_5；关掉 joint_graph_constant_folding 可编译 | 未找到 | NC 63669 |
| N03 | crash | 1 | _unsafe_masked_index lowering | 结果被切片并转整型时，非零 fill 值被当作 int64 索引 load 的 other，指针 + 浮点导致 Triton 编译失败 | #204915；修复 PR #207707 未合并 | NF 2896 |
| N04 | 错误 dtype | 1 | ldexp lowering | `ldexp(float16, float32)` 编译返回 float16（eager 提升为 float32），精度损失并导致下游 dtype 报错 | #197091；修复 PR #197162 未合并 | NF 49476、84557 |
| N05 | crash | 2 | 界分析（ValueRanges） | `where(全 True 常量掩码, True, signbit(整型常量的切片或归约))`：signbit 得到数值区间，ValueRanges.where 对 -oo 做 sympy.And，报 TypeError | 未找到 | NF 84012 |
| N06 | 错误结果 | 2 | Triton 打印 FloorDiv（dynamic） | `div(SymInt, 负的整型常量, rounding_mode='floor')` 再接 fmod，被打印成 `(ks0 // (-16)) % 6`；Triton 的 `//` 是截断除，floor 语义丢失（a=9：eager -1，编译 0）；static 正确 | 未找到（#198545 是整型最小值的情况） | NF 47903 |
| N07 | 错误结果 | 2 | refs.logspace（整型） | `logspace(1, 4, 4, base=3.0, dtype=int64)` 编译 [2,9,27,81]，eager / 精确值 [3,9,27,81]：分解在 float32 里算 base**x 后截断 2.9999998 | 未找到（#203834 是复数的情况） | NF 97405 |

## 4. 判定说明（与主实验同一标准，记录可能有争议的点）

- **M64 的触发方式扩展**：除了 F.interpolate 的尺寸比，用户代码里两个 Python int（dynamic 下变成 SymInt，或 `.item()` 得到的 unbacked SymInt）在编译函数内做真除，也会被打印成 float32 的 IntTrueDiv（NC 80113、27640，NF 68349）。核对方法：static 精确；把这两个 int 改成 float 传入后差异消失。机制与 M64 相同，因此归入 M64。
- **M24 与 M33 同时出现**：NC 58278、67611、23614 是 `floor_divide(x, div(int, int))`，两种机制都存在。用 eager 算好的除数单独编译 floor_divide 仍能复现，因此归 M24。只由 int/int 除法不精确导致的差异归 M33（NC 72160，NF 9726、39538、69297、70391、90543、7221）。
- **soft_margin_loss 反向的精度**：分解写成 `target*(sigmoid(target*x)-1)`，样本分类很有把握时会抵消，相对误差约为 eps/loss。例如 x=-30 时编译得 9.237e-14，eager / 精确值为 9.2452e-14。这一项判为 rej:prec（NC 73812，NF 76341、3177），理由是默认模式下 PyTorch 只在一个未合并的 strict-numerics PR（#203795）里改成与 eager 一致的写法。如果改为计入，NC 和 NF 各多 1 个根因。
- **特殊值抵消**：TorchFuzz 的 'special' 数值会产生约 ±8.5e37 的值，在 matmul、trapz、sum 中相互抵消，结果取决于求和顺序。这类判为 rej:cancel 或 rej:lowp（NS 5108，NF 73599、99671、16846、34054、82397）。
- **torch.where 的 uint8 条件**：eager 接受，fake/meta 拒绝。GitHub 上 #161088 认为应该报错的是 eager，因此判为 rej:invalid（NF 3231）。
- **NS 11289**：traceback 落在 post_grad 的 `_is_addcdiv_fma_eligible`，报错为 'float' object has no attribute 'meta'，是 M57 的 float 版本（A 5686 是 int 版本）。

## 5. 文件

- 判定：rootcause/work/{NS,NC,NF}_decisions.json；新根因：rootcause/work/new_rcs.json；复现脚本：rootcause/repro_new/N0*.py。
- 各组根因集合与成员：rc_sets.json；发现曲线：rc_discovery.json。
- 覆盖 / K2：analysis_cov/{NS,NC,NF}.json（rootcause/work/cov_abl.py，与 cov_all.py 定义相同）。
- 人工核对用到的脚本：rootcause/scratch/chk/{bisect.py, symdiv.py, chk_nc.py}。bisect.py 逐条编译程序前缀，找出第一个与 eager 不一致的语句。
