# PyTorch 未提交候选复核，2026-12-05

12 月 8 日已提交其中五条。M52 与 N07 因既有公开记录而暂缓或排除。[最新提交清单与回执](../upstream_batch_3/README.md)

截至 12 月 5 日，`main_eval_v1` 的主实验与消融实验合计有 **7 个已复现、在公开的 pytorch/pytorch issue 与 PR 中未查到同一故障的未提交候选**。主实验 4 个，消融实验 3 个。此数用于决定哪些现象值得单独报告。对某条报告的公开检索无法保证首次发现，也无法替代对更新源码的复测。

## 对账范围

主表 68 个编号，原登记 44 个已有上游记录，24 个需查新。后者有 16 个已提交（含后来关闭的报告），剩余 8 个。消融表有 7 个额外编号，其中 3 个原已匹配公开记录，4 个需查新。本次共复核这 12 个编号。既往报告关闭后仍计入已提交。本次查询也对过提交账号的公开 issue 标题。[主表](../../rootcauses_main.json) · [消融表](../../../../ablation/rootcause/work/new_rcs.json) · [第一批回执](../upstream_batch_1/receipts.json) · [第二批回执](../upstream_batch_2/public_readback.json) · [上游检索记录](searches.json)

独立进程在 PyTorch `2.16.0.dev20261130+cu132` 测试了 9 个候选。每个都有触发例和通过的对照，CPU 或 Tesla T4，按个案使用单独编译缓存。对于会捕获异常的脚本，判据是日志里具体的失败签名或数值。静态编译、关闭一项优化等对照用于定位，具体覆盖的输出在下表标明。[重放脚本](replay.py) · [逐例收据与日志](runs/) · [机制对照](compare.py) · [上游近邻对照](check_neighbors.py)

## 七个未查到同一公开故障的候选

| 编号 | 可观测结果 | 最接近的报告或区分依据 |
|---|---|---|
| M47 | CPU，带梯度的输入上求方差，归约长度与 `correction` 都为 2。eager 发出自由度警告并返回 inf，静态编译也返回 inf。动态编译追踪反向分母时抛出 Python `ZeroDivisionError`。报告范围限于编译异常。[重放](runs/M47/) | 旧修复改的是 eager C++ 的 `var_backward`。另一个 Inductor PR 处理 C++ 后端的除零检查。当前堆栈落在符号节点的 `float_truediv`。[旧修复](https://github.com/pytorch/pytorch/pull/94546) · [C++ 后端 PR](https://github.com/pytorch/pytorch/pull/178591) |
| M52 | CPU，动态编译 `native_group_norm` 后求反向时，索引传播无法将 `IntTrueDiv(2.0,45.0)` 转成 float。静态编译反向成功。[重放](runs/M52/) · [实际表达式](compare/M52/stdout.log) | 相近的报错来自 FakeTensor 阶段乘法的 `ToFloat(6.0)`。本例失败表达式无自由符号且不含 `ToFloat`。[相关 issue](https://github.com/pytorch/pytorch/issues/207454) |
| M59 | CUDA，均值中心化后的张量经过两条归约分支再合并，嵌套归约开启时内存规划检测到依赖环。关闭嵌套归约即能编译，单独关闭 mix-order 后原环仍在。[重放](runs/M59/) · [关闭 mix-order](neighbors/M59/stderr.log) | 相近的合并共享生产者 PR 针对 mix-order。下行 M60 的局部保护也未消除本例的环。[局部对照](compare/M59/stderr.log) · [相关 PR](https://github.com/pytorch/pytorch/pull/203120) |
| M60 | CUDA，`_foreach_abs` 接在归约后，嵌套归约规划把只有一个调度维组的 foreach 节点当作有两个，解包失败。只拒绝这个不满足前提的组合即可编译。关闭 mix-order 后原错误仍在。[重放](runs/M60/) · [局部对照](compare/M60/stdout.log) · [关闭 mix-order](neighbors/M60/stderr.log) | 已有 foreach 崩溃发生于循环重排的类型断言，另一个 PR 处理 mix-order 外层的合法性。[相关 issue](https://github.com/pytorch/pytorch/issues/176591) · [相关 PR](https://github.com/pytorch/pytorch/pull/208208) |
| N02 | CUDA，按符号长度 repeat 常量布尔张量，动态图拷贝报 `KeyError: pow_1`。折叠前没有前向引用，折叠后 `full_default` 出现在它依赖的 `pow_1` 之前。只在此处恢复拓扑顺序即能编译，所得形状与 eager 都是 (27,)。[重放](runs/N02/) · [顺序对照](neighbors/N02_order/stdout.log) · [实际堆栈](neighbors/N02/stderr.log) | 主表 M61 / #208279 的传递自依赖保护对本例无效，本例折叠后的图也没有环或缺失节点。此处修正消融旧表中「节点已被删」的归因。另一个旧 KeyError 缺失的是元数据键 val。[自依赖对照](compare/N02/stdout.log) · [M61](https://github.com/pytorch/pytorch/issues/208279) · [旧修复](https://github.com/pytorch/pytorch/pull/173444) · [旧 KeyError](https://github.com/pytorch/pytorch/issues/110304) |
| N05 | CUDA，整数切片的 `signbit` 作为布尔分支传给 `where`，eager 返回全 True，编译时报「expecting bool or Boolean, not -oo」。只换成对有符号整数等价的 `s < 0` 就能编译且返回全 True。[重放](runs/N05/) | 用算子组合、值域分析函数和错误原文查 open/closed issue 及 PR，未找到匹配的整数 signbit 布尔分支。[查询记录](searches.json) |
| N07 | CUDA，整数输出的 `logspace(1,4,4,base=3)` 应为 [3,9,27,81]，eager 正确，编译成 [2,9,27,81]。Python 和 tensor 端点均可触发。改为 float64 运算后取整，结果正确。[重放](runs/N07/) | 旧 logspace 报告和补丁处理复数端点的精度或 dtype；整型 linspace 旧报依赖非整数端点。本例的整数端点及幂都可精确表示。[复数报告](https://github.com/pytorch/pytorch/issues/203185) · [补丁差异](https://github.com/pytorch/pytorch/pull/203834/files) · [linspace 旧报](https://github.com/pytorch/pytorch/issues/137546) |

## 其余五个编号

| 编号 | 处理依据 |
|---|---|
| M48 | 确认旧报告。相同的退化输出形状、连续布局与 channels-last 调用顺序及 cuDNN 缓存问题，草稿已在此前归档。[旧报告](https://github.com/pytorch/pytorch/issues/207239) |
| N06 | 功能偏差可复现。单独做负除数 floor 除法正确，接 fmod 后出错。打印器记录确认实际算式经过 `ModularIndexing(ks0,-16,6)`，生成了旧 issue 具体讨论的 Triton 整除和取模组合。按已知机制排除；旧 PR 已关闭且未合并，本轮未在完整 PR 上证明它能修复 fmod 的所有符号组合。[原始与静态对照](runs/N06/) · [去掉 fmod](compare/N06/stdout.log) · [打印器记录](neighbors/N06_printer/stdout.log) · [旧 issue](https://github.com/pytorch/pytorch/issues/119883) · [旧 PR](https://github.com/pytorch/pytorch/pull/184392) |
| M62 | CUDA 复数卷积反向在动态形状上复现 `CantSplit`，静态通过。已有多份符号整除及区间切分报告；缺少能将本例与旧修复分开的对照，暂缓。[重放](runs/M62/) · [旧例一](https://github.com/pytorch/pytorch/issues/207460) · [旧例二](https://github.com/pytorch/pytorch/issues/204997) |
| M57 | 草稿把 Python 标量放在 `torch.add` 的 input 位，公开签名将该参数列为 Tensor。使用文档形式的对照通过。保留兼容性或错误提示问题，排除普通功能缺陷计数。[既往核查](../REVIEW.md) · [API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.add.html) |
| M63 | 保留原归档。此前独立核验覆盖 eager 参考语义，当前缺少符合本轮标准的独立编译结果。[既往核查](../REVIEW.md) |
