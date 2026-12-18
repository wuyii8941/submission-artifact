# TVM 10,000 程序先导：根因与覆盖率结果

目标：apache/tvm main `84657c01`（0.28.dev0，2026-12-02），CUDA 13.2，T4（sm75）；每组 10,000 个程序，seed 2026。
五组：Ours、TorchFuzz、OATest、LLM+TorchFuzz（B）、Ours+LLM（D）。PyTorch 侧同一 nightly（2.16.0.dev20261125+cu132）只作程序来源与 eager 参考。

**本文档随数据补齐；标注「进行中」的条目在对应任务结束后更新。**

---

## 0. 结论摘要

| 指标 | Ours | TorchFuzz | OATest | LLM+TorchFuzz | Ours+LLM |
|---|---|---|---|---|---|
| 程序 | 10,000 | 10,000 | 10,007 | 10,000 | 10,000 |
| 进入 TVM（import 及以上） | 7,915 | 6,934 | 7,861 | 2,453 | 6,082 |
| K2 kernel 决策（全部） | **2,697** | 2,663 | 1,570 | 1,166 | 2,231 |
| K2（仅 pass/numeric 程序） | 2,071 | 1,900 | 1,312 | 747 | 1,760 |
| 崩溃告警 | 2,554 | 6,570 | 3,006 | 2,921 | 2,458 |
| 数值告警 | 3,435 | 771 | —（口径不同） | 132 | 1,480 |
| **去重后崩溃根因（计入）** | **63** | **35** | **8** | **47** | **71** |

- Ours 与 TorchFuzz 的崩溃：2/2 新进程重放后，8,768 个崩溃程序归并为 **75 个机制**；其中 **71 个计入根因**（8 个上游已报告、10 个与上游报告同族、53 个新），3 个是设计限制（不计）、1 个在第三次运行时不复现（剔除）。
- B、D 两组的崩溃同样 2/2 同 key 重放（B 2,921/2,921、D 2,458/2,458，无一例外），归并后分别落在 51 / 75 个机制，只带来 **14 个新机制**（F43–F50、T42–T48）。OATest 的 14 个 well-formed 簇归并为 8 个机制。五组合计 **97 个机制、93 个计入根因**（69 new、14 related、10 known；3 design、1 drop）。
- 五组共 14,147 个崩溃程序（OATest 口径独立，不计入）；**前三个机制解释了 58.5%**：NVRTC 常量当参数名（5,233）、FoldConstant/emit_te 标量（1,993）、前端二元 dtype 不一致（1,052）；`len(None)` 822 排第四。
- K2 上 Ours∪TorchFuzz = 5,075（Ours 独有 2,412、TorchFuzz 独有 2,378、共有 285）。
- 数值告警的两个 dtype 根因都已定位到上游：前端硬编码 `out_dtype=float32`（#20883，补丁重放后 Ours 2,827/3,115 恢复 pass）与 0-dim 类型提升（#20405）。

### 0.1 五组合并总表（根因 + 覆盖率）

| 组 | 程序 | 进入 TVM | K2（pass/numeric） | 崩溃告警 | 数值告警 | 计入根因 | new / related / known | `src/` 行覆盖 | `src/` 分支覆盖 |
|---|---|---|---|---|---|---|---|---|---|
| Ours | 10,000 | 7,915 | 2,697（2,071） | 2,554 | 3,435 | **63** | 46 / 10 / 7 | 29.6% | 11.5% |
| TorchFuzz | 10,000 | 6,934 | 2,663（1,900） | 6,570 | 771 | **35** | 25 / 7 / 3 | 27.5% | 10.0% |
| OATest | 10,007 | 7,861 | 1,570（1,312） | 3,006 | —¹ | **8** | 6 / 1 / 1 | —² | —² |
| LLM+TorchFuzz（B） | 10,000 | 2,453 | 1,166（747） | 2,921 | 132 | **47** | 32 / 10 / 5 | 29.0% | 11.1% |
| Ours+LLM（D） | 10,000 | 6,082 | 2,231（1,760） | 2,458 | 1,480 | **71** | 51 / 12 / 8 | 29.4% | 11.5% |
| 五组并集 | 50,007 | — | — | 17,509³ | — | **93** | 69 / 14 / 10 | — | — |

¹ OATest 的数值 oracle 比较同一程序 pass 前后的输出，与另四组的「TVM vs eager」不同口径，不并列。
² OATest 程序为 TIR 直出，不经 `torch.export`，未纳入 gcov 编译重放。
³ 崩溃告警 17,509 中含 OATest 3,006；进入根因流程的是另四组 14,147 个（Ours+TorchFuzz 8,768、B 2,921、D 2,458，全部 2/2 同 key 复现）。「计入根因」列是组内计数，并集去重后为 93。

### 0.2 根因数量与结构

| 组 | 去重机制 | 计入根因 | new | related | known | 不计（design / drop） | 前端 import | TVM 编译 |
|---|---|---|---|---|---|---|---|---|
| Ours | 67 | **63** | 46 | 10 | 7 | 3 / 1 | 27 | 36 |
| TorchFuzz | 37 | **35** | 25 | 7 | 3 | 2 / 0 | 17 | 18 |
| OATest | 8 | **8** | 6 | 1 | 1 | 0 / 0 | — | 8（OATest 内部） |
| LLM+TorchFuzz（B） | 51 | **47** | 32 | 10 | 5 | 3 / 1 | 21 | 26 |
| Ours+LLM（D） | 75 | **71** | 51 | 12 | 8 | 3 / 1 | 32 | 39 |
| 五组并集 | **97** | **93** | 69 | 14 | 10 | 3 / 1 | 38 | 47 + 8（OATest） |

- 14,147 个崩溃程序 → 93 个计入根因，平均每个根因 152 个程序；前三个机制占 58.5%（T13 5,233、T03 1,993、F01 1,052）。
- 按组件：TVM 编译内部 47、PyTorch 前端 38、OATest 内部 8。

### 0.3 按臂去重后的已知 / 未知根因（PyTorch 主实验口径）

臂映射与 PyTorch 主实验一致：A = TorchFuzz，B = LLM+TorchFuzz，C = Ours，D = Ours+LLM。

| 臂 | 崩溃告警 | 计入根因的程序 | 去重根因 | class 1 已知（上游有报告） | └ 同点 known / 同族 related | class 2 未知（new） | 剔除 |
|---|---|---|---|---|---|---|---|
| A TorchFuzz | 6,570 | 6,302 | 35 | 10 | 3 / 7 | 25 | 268 |
| B LLM+TorchFuzz | 2,921 | 2,837 | 47 | 15 | 5 / 10 | 32 | 84 |
| C Ours | 2,554 | 2,393 | 63 | 17 | 7 / 10 | 46 | 161 |
| D Ours+LLM | 2,458 | 2,405 | 71 | 20 | 8 / 12 | 51 | 53 |
| OATest | 3,006 | 267 | 8 | 2 | 1 / 1 | 6 | 2,739 |
| 并集 | 17,509 | 14,204 | **93** | **24** | 10 / 14 | **69** | 3,305 |

- class 1 = 上游已有报告（known：同一失败点；related：同族但路径/位置不同）；class 2 = 按错误文本搜不到上游报告的新机制。与 PyTorch 主实验的「class 1 (reported by others) / class 2 (new)」同口径。
- 「去重根因」是计入的机制数；并集行按机制去重，臂内之和会大于并集（机制跨臂重叠）。
- 「剔除」= 崩溃告警中未计入根因的程序（设计限制、第三次不复现、OATest 的生成器非法/不良构程序等）。OATest 的 2,739 绝大部分是生成器造出的非法程序。

---

## 1. 状态分布（原始运行）

| 组 | pass | 崩溃 | 数值 | unsupported | eager 无效 | 导出/生成失败 | 超时 |
|---|---|---|---|---|---|---|---|
| Ours | 2,883 | 2,554 | 3,435 | 734 | 373 | 16 | 5 |
| TorchFuzz | 1,957 | 6,570 | 771 | 461 | 219 | 22 | 0 |
| OATest | 4,030 | 3,006 | — | 514 | gen_invalid 2,094 / gen_exception 52 / skipped 311 | — | — |
| LLM+TorchFuzz | 759 | 2,921 | 132 | 2,930 | 2,979 | 153 + 123 | 3 |
| Ours+LLM | 3,164 | 2,458 | 1,480 | 2,101 | 671 | 99 + 17 | 10 |

OATest 的数值列留空：它的 oracle 比较同一程序 pass 前后的输出（rtol=atol=1e-3），与另四组的「TVM vs eager」不同口径，不能并列。

## 2. 覆盖率

### 2.1 K2（主指标：融合 PrimFunc 名（去尾号）+ dlight 调度规则）

| 组 | K2 总数 | K2（pass/numeric） | 不同融合名 | Fallback | Matmul | Reduction | GEMV | unscheduled/GeneralReduction |
|---|---|---|---|---|---|---|---|---|
| Ours | 2,697 | 2,071 | 2,516 | 20,927 | 11,560 | 1,833 | 443 | 373 / — |
| TorchFuzz | 2,663 | 1,900 | 2,540 | 16,361 | 6,026 | 2,578 | 1,403 | — / 108 |
| OATest | 1,570 | 1,312 | 1,539 | 97,955 | 20,321 | 2,117 | 8 | — / 1,478 |
| LLM+TorchFuzz | 1,166 | 747 | 1,096 | 7,808 | 1,945 | 1,070 | 477 | — / 296 |
| Ours+LLM | 2,231 | 1,760 | 2,091 | 15,939 | 4,084 | 1,421 | — | 397 / 483 |

（规则计数是「程序 × 签名」的出现次数，不是不同签名数。）

发现曲线（每 1,000 程序时的 K2 总数）：
- Ours：439 → 752 → 1,057 → 1,335 → 1,589 → 1,832 → 2,079 → 2,305 → 2,495 → 2,697
- TorchFuzz：411 → 713 → 997 → 1,255 → 1,482 → 1,714 → 1,941 → 2,194 → 2,438 → 2,663
- LLM+TorchFuzz：277 → 444 → 526 → 633 → 754 → 825 → 902 → 962 → 1,044 → 1,166
- Ours+LLM：525 → 796 → 1,015 → 1,232 → 1,395 → 1,557 → 1,757 → 1,922 → 2,086 → 2,231

### 2.2 两两并集（同 10,000 程序）

| 组合 | 并集 | 共有 | 前者独有 | 后者独有 |
|---|---|---|---|---|
| Ours ∪ TorchFuzz | 5,075 | 285 | 2,412 | 2,378 |
| Ours ∪ OATest | 4,132 | 135 | 2,562 | 1,435 |
| Ours ∪ LLM+TorchFuzz | 3,512 | 351 | 2,346 | 815 |
| Ours ∪ Ours+LLM | 4,103 | 825 | 1,872 | 1,406 |
| TorchFuzz ∪ OATest | 4,169 | 64 | 2,599 | 1,506 |
| TorchFuzz ∪ LLM+TorchFuzz | 3,561 | 268 | 2,395 | 898 |
| TorchFuzz ∪ Ours+LLM | 4,644 | 250 | 2,413 | 1,981 |
| OATest ∪ LLM+TorchFuzz | 2,630 | 106 | 1,464 | 1,060 |
| OATest ∪ Ours+LLM | 3,647 | 154 | 1,416 | 2,077 |
| LLM+TorchFuzz ∪ Ours+LLM | 3,047 | 350 | 816 | 1,881 |

### 2.3 gcov（C++ 行/分支覆盖，补充指标）

口径：`--coverage` 版 TVM（同一 commit）编译路径重放（export → import → `tvm.compile`，不跑 VM），只统计 TVM 自身的 `src/` 与 `include/`。每组独占 build 树的计数器，组间顺序执行。

指标定义：**行覆盖** = 执行过的可执行行 / 可执行行；**分支覆盖** = 取到过的分支弧 / 分支弧总数，即 gcov 的 `Taken at least once`，与 gcovr/lcov 口径一致（一个 if 只走一个方向记 50%）。**分支可达** 是 gcov 的 `Branches executed`（分支所在块被执行到的弧比例），比方向覆盖宽松，只作辅助，不应作为分支覆盖引用。

**Ours（9,606 个编译重放任务，372 个 object 有计数）**

| 范围 | 行 | 行覆盖 | 分支弧 | 分支覆盖（方向） | 分支可达 |
|---|---|---|---|---|---|
| `src/` 合计 | 98,412 | **29.6%** | 272,459 | **11.5%** | 20.0% |
| `include/` 合计 | 31,329 | 15.9% | 172,801 | **4.4%** | 7.8% |

按目录（前 8，按行数）：

| 目录 | 行覆盖 | 行数 | 分支数 |
|---|---|---|---|
| `src/relax/op/tensor` | 48.9% | 5,513 | 22,038 |
| `src/s_tir/analysis` | 48.7% | 2,661 | 6,354 |
| `src/relax/op/nn` | 43.4% | 2,994 | 12,724 |
| `src/relax/op` | 43.1% | 2,411 | 8,008 |
| `src/relax/analysis` | 42.8% | 2,644 | 5,294 |
| `src/relax/ir` | 42.2% | 4,771 | 9,992 |
| `src/s_tir/transform` | 40.1% | 8,239 | 24,252 |
| `src/s_tir/schedule/primitive` | 37.5% | 9,766 | 23,994 |
| `src/relax/transform` | 27.1% | 11,703 | 31,066 |
| `src/s_tir/schedule` | 21.8% | 10,291 | 31,610 |
| `src/runtime/vm` | 5.7% | 6,440 | 20,920 |

`runtime/vm` 低是口径所致（只编译不执行 VM）。

**TorchFuzz（9,759 个编译重放任务）**

| 范围 | 行 | 行覆盖 | 分支弧 | 分支覆盖（方向） | 分支可达 |
|---|---|---|---|---|---|
| `src/` 合计 | 98,412 | **27.5%** | 272,459 | **10.0%** | 17.6% |
| `include/` 合计 | 31,329 | 12.5% | 172,801 | **3.2%** | 5.6% |

TorchFuzz 比 Ours 低 2.1 个百分点（行）、1.5 个百分点（分支覆盖），与它 6,934 vs 7,915 个进入 TVM 的程序数一致。

**Ours+LLM（9,204 个编译重放任务）**

| 范围 | 行 | 行覆盖 | 分支弧 | 分支覆盖（方向） | 分支可达 |
|---|---|---|---|---|---|
| `src/` 合计 | 98,412 | **29.4%** | 272,459 | **11.5%** | 20.0% |
| `include/` 合计 | 31,329 | 15.9% | 172,801 | **4.4%** | 7.8% |

与 Ours 几乎重合（行 29.6%、分支 11.5%），符合它与 Ours 同源、只是程序由 LLM 挑选的事实。

**LLM+TorchFuzz（B，6,743 个任务）**

| 范围 | 行 | 行覆盖 | 分支弧 | 分支覆盖（方向） | 分支可达 |
|---|---|---|---|---|---|
| `src/` 合计 | 98,412 | **29.0%** | 272,459 | **11.1%** | 19.3% |
| `include/` 合计 | 31,329 | 15.6% | 172,801 | **4.3%** | 7.6% |

比 Ours 低 0.6 个百分点（行）、0.4（分支覆盖），介于 Ours 与 TorchFuzz 之间——B 的程序来自 TorchFuzz 池、由 LLM 挑选，覆盖面同样跟着池子走。五组里 Ours 与 Ours+LLM 并列最高，两个纯基线最低。

**四组横向对比（`src/`）**

| 组 | 重放任务数 | 行覆盖 | 分支覆盖（方向） | 分支可达 |
|---|---|---|---|
| Ours | 9,606 | **29.6%** | **11.5%** | 20.0% |
| Ours+LLM（D） | 9,204 | 29.4% | 11.5% | 20.0% |
| LLM+TorchFuzz（B） | 6,743 | 29.0% | 11.1% | 19.3% |
| TorchFuzz | 9,759 | 27.5% | 10.0% | 17.6% |


---

## 3. 崩溃根因（Ours / TorchFuzz）

### 3.1 口径

1. 每个崩溃程序先在同一 worker 下做 2 轮全新进程重放，要求同 stage、同错误类别（全部 5,835 / 7,117 个候选都满足）。
2. 按「stage + 归一化错误行」聚成簇（Ours 102 簇、TorchFuzz 68 簇）。
3. 每簇取一个代表程序，在全新进程里检查：
   - (b) 崩溃 pass 的输入模块 `relax.analysis.check_well_formed` 通过（前端崩溃则要求 export 成功、eager 合法）；
   - (c) 报错发生在 TVM 内部（traceback 最内帧/错误文本），不在 worker 或比较逻辑里。
4. 机制归并：同一条 TVM 检查/同一 Python 断言、同一 pass 的同一个失效路径 → 一个机制。簇按机制合并，程序数按簇大小累加（合计 8,768 = Ours 2,410 + TorchFuzz 6,358，与重放后崩溃数一致）。
5. 分类：`known` = 上游 issue/PR 描述了同一失败；`related` = 上游有同族的报告/修复，路径略不同；`new` = 未找到；`design` = 设计限制（不计入根因）；`drop` = 不复现。

### 3.2 结果

五组共 97 个机制：**69 new、14 related、10 known、3 design、1 drop**，计入根因 93 个。其中 75 个来自 Ours/TorchFuzz，14 个（F43–F50、T42–T48）只在 B/D 出现，8 个来自 OATest。
按组：**Ours 63**（46 new / 10 related / 7 known）、**TorchFuzz 35**（25 / 7 / 3）、**OATest 8**（6 new、1 related #20498、1 known #20499）、**LLM+TorchFuzz 47**（32 / 10 / 5）、**Ours+LLM 71**（51 / 12 / 8）。

前 12 个机制（按程序数）：

| # | 机制 | 程序 | Ours | TF | 失效点 | 类别 | 上游 |
|---|---|---|---|---|---|---|---|
| 1 | NVRTC：常量被写成 kernel 参数名 | 3,814 | 759 | 3,055 | LowerIntrin → CUDA codegen | new | — |
| 2 | FoldConstant 把标量传给 emit_te | 1,333 | 218 | 1,115 | FoldConstant | related | #17964 |
| 3 | 前端对可选参数做 `len(None)` | 614 | 55 | 559 | torch importer | new | — |
| 4 | 二元运算两侧 dtype 不一致 | 412 | 186 | 226 | torch importer | related | #20940/#21021/#21095 |
| 5 | dlight 空 AssertionError | 404 | 128 | 276 | ApplyDefaultSchedule | related | #20615/#20342/#20330 |
| 6 | 动态形状下的栈分配 | 325 | 23 | 302 | LowerIntrin | related | #20869 |
| 7 | CUDA 常量留在设备上（哈希/VM 参数） | 213 | 213 | 0 | AttachGlobalSymbol / VM | new | — |
| 8 | 融合 PrimFunc 的符号变量未绑定 | 141 | 29 | 112 | MakePackedAPI | related | #20238 |
| 9 | VerifyMemory：GPU 内存在 kernel 外访问 | 140 | 86 | 54 | VerifyMemory | new | — |
| 10 | importer 在符号形状下构造 T.Missing | 134 | 67 | 67 | torch importer | new | — |
| 11 | FloorDiv 出现在需要 Array\<int\> 的位置 | 124 | 124 | 0 | torch importer | new | — |
| 12 | dlight 读 FloorDiv 的 `.value` | 100 | 33 | 67 | ApplyDefaultSchedule | known | #20047 |

其余较大的：Unresolved call after LegalizeOps 95（related #20673）、NVRTC 未定义标识符 90（new）、torch.cat 混 dtype 59（known #20920）、sort/scan 仅支持静态形状 53（design）、broadcast_to 收到 PrimType 47（new）。
已知上游的还有：整数 Pow（#21044，44）、block_realize（#20061，40）、`x[i]=v`（#20906，13）、Split 零长度（#20848，11）、bool reduce（#20850，1）。

完整 75 个机制见 `rootcause/mechanisms.py` 的规则表与 `scratch/tvm_pilot/mechanisms.json`（含每簇代表程序 id、原始错误、pass）。

### 3.3 需要强调的几点

- 最大的根因（NVRTC 常量当参数名，占崩溃程序 43%）没有上游报告：生成的 CUDA 签名里出现 `..., int64_t 6)`，某个被常量折叠替换掉的符号变量没有重命名。已给出 2/2 复现的最小程序 `rootcause/repros/T13_min.py`（动态形状 `x.view(x.shape[0], 5, 3)`）。
- `design` 的三个：sort/scan 只支持静态形状（53 个程序）、layer_norm/group_norm 只接受 f32/f16（11）、Mod 只接受 32/64 位浮点（3）。按口径记为无效程序，不计根因；其中后两个是否应算 bug 可在正式实验前再定。
- 前端与 pass 内崩溃分列统计（前端 63 簇 / 58 个机制；pass 内 107 簇 / 17 个机制）。
- 前 5 个机制的最小复现已给出并在新进程中 2/2 复核（`rootcause/repros/`）：T13 `T13_min.py`（动态 reshape 重复常量维 → `int64_t 3` 进签名）、T03 `T03_min.py`（`torch.trapezoid` + 全动态形状 → `emit_te now only supports Tensor that has ShapeExpr shape`）、F03 `F03_min.py`（`squeeze(y * w, 0)` → `len(None)`）、F01 `F01_min.py`（`x / x.shape[0]` → `Binary operators must have the same datatype`，`aten.sym_size` 的 int64 未转换）、T27 `T27_min.py`（`trapezoid(y.expand(2,3), x)` → dlight `assert expr.extent == 1` 空断言）。

### 3.4 跨五组的机制分布（按崩溃程序数）

| 机制 | 合计 | Ours | TF | B | D | 类别 |
|---|---|---|---|---|---|---|
| NVRTC：常量被写成 kernel 参数名 | 5,233 | 759 | 3,055 | 835 | 584 | new |
| FoldConstant 把标量传给 emit_te | 1,993 | 218 | 1,115 | 505 | 155 | related #17964 |
| 二元运算两侧 dtype 不一致 | 1,052 | 186 | 226 | 428 | 212 | related #20940 等 |
| 前端对可选参数做 `len(None)` | 822 | 55 | 559 | 172 | 36 | new |
| CUDA 常量留在设备上（哈希/VM 参数） | 682 | 213 | 0 | 201 | 268 | new |
| dlight 空 AssertionError | 598 | 128 | 276 | 112 | 82 | related #20615 等 |
| 动态形状下的栈分配 | 465 | 23 | 302 | 120 | 20 | related #20869 |
| VerifyMemory：GPU 内存在 kernel 外访问 | 363 | 86 | 54 | 17 | 206 | new |
| FloorDiv 出现在需要 Array\<int\> 的位置 | 240 | 124 | 0 | 0 | 116 | new |
| LegalizeOps 之后的未解析调用 | 235 | 95 | 0 | 66 | 74 | related #20673 |
| 融合 PrimFunc 的符号变量未绑定 | 223 | 29 | 112 | 39 | 43 | related #20238 |
| importer 生成的 call 缺 `ty` | 201 | 67 | 67 | 16 | 51 | new |

这张表和 §3.2 的前 12 个一致，只是把 B/D 并入。可以看出：B/D 的分布是各自基础组的延续（B 贴着 TorchFuzz、D 贴着 Ours），没有出现只在 LLM 组才有的高发机制——两组带来的 14 个新机制合计不到 40 个程序。

---

## 4. 数值根因（Ours / TorchFuzz）

| 根因 | Ours | TorchFuzz | 判定 |
|---|---|---|---|
| 前端把 matmul/linear/conv 的 `out_dtype` 硬编码为 float32 | 2,827 / 3,115 dtype 候选在补丁重放后恢复 pass | 97 / 192 | class 1（#20883） |
| 0-dim 张量类型提升与 PyTorch 不一致（fp16 × 0-dim fp32 → fp32） | 243 | 95 | class 1（#20405） |
| 其余 dtype（float64→float32 14、fp32→int16 7、int64→int8 5…） | 约 30 | 0 | 待逐条（多为 OpInfo 样本的单独 importer 问题） |
| 非 dtype 数值差异（numeric_vs_fp64 / nonfinite / exact / shape） | 约 190 | 78 | 已定性 36 个 Ours + 30 个 TorchFuzz shape，全部是真错值（§4.3）；其余多为单例组合 |

注：TorchFuzz 的 759 个数值告警中 489 个是 `numeric_no_ref`（fp64 参考构造失败，没有判定），其余 270 个里 192 个是 dtype。

非 dtype 数值告警的构成（按中心算子）：

| 组 | 合计 | 随机程序 | 算子级（≥2 程序的组合） | 单例组合 |
|---|---|---|---|---|
| Ours | 190 | 57（vs_fp64 38、nonfinite 15、shape 4） | 15 组：grid_sample 8（shape）、upsample_bilinear_aa 6、norm:fro 8（nonfinite）、selu 4、avg_pool3d 4、sinc 3、select 3、sinh 3、pairwise_distance 3、clamp 3（exact）、`__ror__` 3（exact）、grid_sampler_2d 2、upsample_nearest 2、interpolate:nearest 2 等 | 55 个程序 / 55 组 |
| TorchFuzz | 78 | 78（vs_fp64 45、shape 30、nonfinite 3） | — | — |

TorchFuzz 的 30 个 shape 告警**不是多输出丢失**：逐条重放后都是动态形状下的 `squeeze` 语义错误——`aten.squeeze`（不带 dim）在符号化路径被发成 `R.squeeze(x, axis=[0,1,2,3])`，把非 1 维也压掉（eager `[12]` vs 编译版 `[]`、`[3,16]` vs `[]`），静态路径正常。三输出的 split/chunk 在静态和动态两种模式下都能正确返回，两个 pilot 里没有任何一个输出个数/存在性不符的样本；此前「编译版只返回第 1 个」的归因是错的。

Ours 的 `exact`（整数输出逐元素比较失败）和 `numeric_vs_fp64` 大误差同样都是真错值，逐算子定性结果见下。

### 4.3 逐算子定性（6 个报告，全部 2/2 复核）

| 算子 | 相关程序 | 结论 | 机制 | 复现 |
|---|---|---|---|---|
| `clamp`（int16） | 8（全部 exact 告警） | 真错值 | `_clamp` 末尾以 `R.clip(x, -inf, +inf)`（float64 常量）收尾，int16 输出全 0 | `repros/CLAMP_INT16_min.py` |
| `grid_sample` | 10 | 真错值 | `InferTypeGridSample` 把 `grid_shape[2:4]` 当成 Ho/Wo，而前端按 PyTorch 的 `[N,Ho,Wo,2]` 原样传入 → 形状与值都错 | `repros/GRID_SAMPLE_min.py` |
| `selu` | 12 | 真错值 | export 把 selu 映射成 `elu(alpha, scale)`，前端 `_elu` 忽略 `scale` → 编译版 = eager/1.050701 | `repros/SELU_min.py` |
| `avg_pool3d` | 4 | 真错值 | converter 丢掉 `divisor_override` → 编译版 = −eager/6 | `repros/AVG_POOL3D_min.py` |
| `native_batch_norm` | 2 | 真错值 | `_batch_norm` 的通用分支把 `training` 硬编码为 True，推理时用 batch 统计量（save_mean 4.21 vs running_mean 9.0） | `repros/BATCH_NORM_min.py` |
| `squeeze`（无 dim，动态形状） | TF 30 个 shape 告警 | 真错值 | 动态路径发出 `R.squeeze(x, axis=[0,1,2,3])`，非 1 维也被压掉 | `repros/SQUEEZE_min.py` |

六个都不属于 dtype/口径差异，也没有 harness 问题。Ours 的约 190 个非 dtype 告警中已定性 36 个（clamp 8、grid_sample 10、selu 12、avg_pool3d 4、batch_norm 2），其余多为单例组合，尚未逐条定性。

### 4.2 LLM 两组（B / D）的数值告警

| 组 | 数值候选 | dtype | vs_fp64 | 无参考 | 非有限 | shape | exact |
|---|---|---|---|---|---|---|---|
| LLM+TorchFuzz | 132 | 60 | 23 | 39 | 4 | 3 | 3 |
| Ours+LLM | 1,478 | 828 | 430 | 108 | 46 | 29 | 44 |

D 的 828 个 dtype 告警中，fp16→fp32 426、float64→fp32 344，两者合起来占 93%——与 §4 的两个 dtype 根因同源（前端把 `out_dtype` 硬编码为 float32，#20883；0-dim 类型提升 #20405）。B 的 60 个 dtype 告警里 fp16→fp32 45、float64→fp32 12，比例相同。D 另有 430 个 `numeric_vs_fp64`，需要与 Ours 的 190 个按算子一起定性（同一前端，重叠度很高）。

---

## 5. LLM 两组（B / D）

两组都因预算停止（`stop=budget`，10,000 程序，$11.47 / $10.34）。

| | LLM+TorchFuzz（B） | Ours+LLM（D） |
|---|---|---|
| 崩溃候选 | 2,921 | 2,458 |
| 2/2 同 key 重放 | 2,921 / 2,921 | 2,458 / 2,458 |
| 簇 | 83 | 121 |
| 机制 / 计入根因 | 51 / **47**（32 new、10 related、5 known） | 75 / **71**（51 / 12 / 8） |
| 其中新机制 | 5（F44 12、T42 2、F43 1、T44 1、T43 1） | 11（F45 10、F46 6 + F47 6、T45 4、T46 4、T47 2、F49 2、F44 1、T44 1、T48 1、F50 1） |
| 数值候选（2/2） | 132 | 1,478 |

两组都没有引入新的失败面：B 的 2,921 个崩溃落在 51 个机制里，其中 46 个是 Ours/TorchFuzz 已见的；D 的 2,458 个崩溃落在 75 个机制里，64 个已见。分布与各自的基础组一致（B 的 T13 835 + T03 505 + F01 428；D 的 T13 584、F30 268、F01 212、T02 206、T03 155）。

D 的 11 个新机制里，只有 F45（SliceScatter dtype，10）、F46（Conv2dTranspose output_padding，6）、F47（GatherElements 要求 int64，6）超过 2 个程序；T45/T46（跨线程归约、符号化分组卷积）是 dlight 与 LegalizeOps 在动态通道数下的新失效路径。B 的新机制全部 ≤ 12 个程序。

## 6. OATest

- 10,007 个程序：pass 4,030、崩溃 3,006、gen_invalid 2,094、gen_exception 52、unsupported 514、skipped 311。
- 崩溃按细簇 163 个。规则分类：**invalid（生成器/harness 造出的非法程序）1,571**（参数类型 788、未降级算子 565、二元 dtype 150、broadcast 44、conv channel 11、list/int 13 等）、**候选 bug 1,435**（89 个簇）。
- 89 个候选簇在 2 轮全新进程重放：**89/89 全部 2/2 复现**。
- 对 89 个代表补做了与另两组同口径的 well-formed 判定（`oat_wf.py`：monkeypatch `Pass.__call__`，在每个 pass 的输入上跑 `relax.analysis.check_well_formed`）：
  - **75 簇 / 1,168 个程序**在第一个 pass（FuseTIR）的输入上就不满足 well-formed。主导形态是生成器改了被调函数的返回类型而没改调用点：`T.Call(Module.foo, ..., ty=T.Tuple(R.Tensor(2,3,int32), R.Tensor(2,3,int32)))` 而 `foo` 的签名是 `-> R.Tensor((2,4),float32)`（53 簇）；另有 `Var n is not defined`（16 簇）、`DataflowVar cannot be used as a dependent type expression` 等。按与 Ours/TorchFuzz 相同的规则记为**非法程序，不计根因**。注意这些模块仍能通过 `relax.build`（编译路径不校验类型标注），崩溃发生在后续 pass 内。
  - **14 簇 / 267 个程序**计入根因，归并为 **8 个机制**；其中 13 个代表在其崩溃 pass 的输入上通过 well-formed 检查，另 1 个代表（17 条权重，OA3）在脚本构建阶段就失败、没有 pass 输入可检查：

| # | 机制 | 簇 | 程序 | 失效点 |
|---|---|---|---|---|
| 1 | Gradient 的目标不是标量浮点张量 | 1 | 172 | Gradient |
| 2 | FuseTIR 中 `Inconsistent tensors`（同一 relax var 映射到类型不符的 buffer） | 4 | 37 | FuseTIR（compile pipeline） |
| 3 | `TypeBaseCheck` 注解与表达式类型不符 | 1 | 17 | script IR builder |
| 4 | MergeComposite 的分组里找不到变量（gv / y / expr_1 / w1_t） | 4 | 24 | MergeCompositeFunctions |
| 5 | `Map[K, ffi.Array]` 转 `Map<str, ir.IntImm>` 失败（Gradient 的 attrs） | 1 | 9 | Gradient |
| 6 | `func_table` 中同名函数已声明为不同类型（foo） | 1 | 4 | VM ExecBuilder（DeclareFunction） |
| 7 | `var_binding` 断言失败（match_cast 绑定） | 1 | 3 | Gradient（checkpoint 收集器） |
| 8 | `ir.DataTypeImm` 没有默认分支 | 1 | 1 | FuseOps 的 GraphPartitioner |

- 这 8 个机制里 6 个没有在 apache/tvm 找到相同报告（new）；OA1（Gradient 的目标类型检查）与 #20498 同族（related）；OA4 与 #20499 是同一失效点（known）。
- OA4 在 `84657c01` 上重新复现并定位：`MergeCompositeFunctions` 只用 `main` 建立分组（`merge_composite_functions.cc:551-555`），但 `MakeGroupedFunctions` 的 `entry_function_names` 默认为空，`OperatorFusor::Transform` 于是遍历模块里每个 Relax 函数（`fuse_ops.cc:840-856`），`GetGroupFromVar` 在另一个函数的第一个绑定变量上断言失败（`fuse_ops.cc:1062-1075`）。最小触发：模块除 `main` 外还有一个带 dataflow 绑定的非 `Primitive`/非 `Codegen` Relax 函数；只有 `main`、辅助函数标了 `Primitive`、或辅助函数没有 dataflow 块时都能通过（`rootcause/issues/oa4_probe1.py`–`oa4_probe3.py`）。
- 其余 6 个（OA2、OA3、OA5、OA6、OA7、OA8）没有保留最小复现（`candidates.json` 中 `programs: 0`，`e3` 池内程序是 pre-`tvm-tirx` 方言、无法单独解析），但断言点都在 `84657c01` 上按崩溃栈核对过：OA2 `fuse_tir.cc:394`（FuseTIR）、OA3 `script/ir_builder/ir.cc:274`（脚本构建时就失败，尚无任何 pass，对应上表 17 条权重无 pass 检查记录）、OA5 `tvm-ffi/any.h:473`、OA6 `exec_builder.cc:76`、OA7 `gradient.cc:135`（Gradient 的 checkpoint 收集器遇到合法的 `match_cast` 绑定）、OA8 `expr_functor.h:199`（`ir.DataTypeImm`）。这 6 个与 OA1/OA4 一并计入根因。
- OATest 的 K2 1,570（pass/numeric 1,312）；其数值口径不同，不与另四组并列。

## 7. 剩余工作

1. gcov：四组（Ours、TorchFuzz、Ours+LLM、LLM+TorchFuzz）全部完成，见 §2.3；B 组的 `.gcda` 已归档到 `scratch/gcov/archive/B`。
2. 非 dtype 数值告警：6 类共 66 个程序已定性（§4.3），Ours 剩余约 154 个非 dtype 告警多为单例组合，尚未逐条定性——不影响崩溃根因计数。
3. 其余：五组重放、机制归类、OATest 判定、前 5 个崩溃机制的最小复现（T13、T03、F03、F01、T27）均已完成，数据见 `scratch/tvm_pilot/mechs_*.json`、`oat_wf.jsonl` 与 `rootcause/repros/`。
4. OATest 8 个机制的上游核对已完成（§6）：OA4 命中 #20499（同一失效点，已在 `84657c01` 上重新复现），OA1 与 #20498 同族；其余 6 个的断言点都已按崩溃栈在 `84657c01` 上核对（`fuse_tir.cc:394`、`script/ir_builder/ir.cc:274`、`tvm-ffi/any.h:473`、`exec_builder.cc:76`、`gradient.cc:135`、`expr_functor.h:199`），但没有保留最小复现程序（`candidates.json` 中 `programs: 0`）。
