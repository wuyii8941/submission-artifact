# TVM OATest 两个新增 seed 的重放与归因复核

每个 seed 的预算为前 10,000 条。先核对候选代表重放结果、pass 输入良构检查及实际触发的诊断。良构性不会自动满足每个 pass 的特定前置条件。

| seed | 已检查代表 | 通过现有重放及良构筛选 | 历史分类器命中类数 |
|---|---:|---:|---:|
| 173 | 102 | 15 | 4 |
| 941 | 89 | 8 | 2 |

## 代表逐条处置

| seed | 编号 | donor | 通过检查次数 | 处置 |
|---:|---|---|---:|---|
| 173 | [1858](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/1858_test.py) | Gradient | 17 | 目标类型违反 Gradient 的标量浮点前置条件；未提供符合条件时仍出错的对照，排除为独立缺陷。 |
| 173 | [283](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/283_test.py) | CallTIRRewrite | 52 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [2049](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/2049_test.py) | Gradient | 34 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [21](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/21_test.py) | AlterOpImpl | 7 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [5835](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/5835_test.py) | StaticPlanBlockMemory | 52 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [4659](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/4659_test.py) | MergeCompositeFunctions | 71 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |
| 173 | [1217](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/1217_test.py) | DeadCodeElimination | 52 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [4655](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/4655_test.py) | MergeCompositeFunctions | 17 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |
| 173 | [4668](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/4668_test.py) | MergeCompositeFunctions | 17 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |
| 173 | [3802](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/3802_test.py) | LegalizeOps | 17 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [4688](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/4688_test.py) | MergeCompositeFunctions | 17 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |
| 173 | [4654](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/4654_test.py) | MergeCompositeFunctions | 17 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |
| 173 | [2180](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/2180_test.py) | LazySetOutput | 80 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [7206](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/7206_test.py) | ConvertToDataflow | 16 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 173 | [8302](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s173/progs/8302_test.py) | LazyGetInput | 99 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [1927](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/1927_test.py) | Gradient | 35 | 目标类型违反 Gradient 的标量浮点前置条件；未提供符合条件时仍出错的对照，排除为独立缺陷。 |
| 941 | [1519](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/1519_test.py) | EliminateCommonSubexpr | 43 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [1375](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/1375_test.py) | DeadCodeElimination | 34 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [2331](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/2331_test.py) | LazySetOutput | 44 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [3444](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/3444_test.py) | LegalizeOps | 2 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [18](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/18_test.py) | AlterOpImpl | 7 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [1184](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/1184_test.py) | ConvertToDataflow | 43 | 待查 pass 前置条件或实际失败阶段，暂不计独立根因。 |
| 941 | [4790](/data1/tzh/new_experiments/seed_repeat_20261206/runs/tvm_OAT_s941/progs/4790_test.py) | MergeCompositeFunctions | 26 | 与既有 OA4 / #20499 的签名及 pass 相符；保留为同族，单个代表与历史对照的因果等同性尚待核验。 |

此表为证据复核进度。历史分类器只用作匹配线索，最终独立根因数尚未结算。
