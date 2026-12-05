# [DLight] `Matmul` rule rejects an empty (zero-extent) matmul at `reindex` because the enclosing scope is not a stage pipeline

### 🐛 Describe the bug

PyTorch's `baddbmm` accepts a zero-length batch dimension: with `x` of shape `(0, 5, 10)`
it returns an empty `(0, 5, 10)` tensor. TVM imports it as `relax.matmul` plus an add, and
the CUDA pipeline runs `dl.ApplyDefaultSchedule(dl.gpu.Matmul(), ...)`
(`python/tvm/relax/backend/cuda/pipeline.py:44-52`). `Matmul.apply` normalizes the generic
matmul to `C[S, I, J] += A[S, I, K] * B[S, J, K]` by reindexing the two reads and the write
(`python/tvm/s_tir/dlight/gpu/matmul.py:565-568`):

```python
reindex_a = sch.reindex(main_block, ("read", 0))
reindex_b = sch.reindex(main_block, ("read", 1))
reindex_c = sch.reindex(main_block, ("write", 0))
```

`ReIndex` resolves the block's scope root with `require_stage_pipeline = true`
(`src/s_tir/schedule/primitive/cache_read_write.cc:2564`), which throws when the scope
root's cached `stage_pipeline` flag is false (`analysis.cc:127-133`):

```
ScheduleError: An error occurred in the schedule primitive 'reindex'.
Error message: The scope s_tir.SBlock#0 is not a stage pipeline.
```

The flag comes from `CheckRegionCoverAndStagePipeline` (`src/s_tir/schedule/state.cc:216-372`).
For the consumer `T_add` block, the produced region of the `matmul` block is analyzed over
the loop nest between them. The batch loop has extent zero, so the lower-bound analysis
(`AnalyzeRegionLowerBound`, `state.cc:76-96`) has no iteration to evaluate and returns
`sym::IntSet::Nothing()`; `ProducerCoversConsumer` rejects a `Nothing` produced interval
outright (`state.cc:115-117`, `if (produced_region[i].IsNothing()) return false;`). An empty
loop is vacuously covered — nothing is written and nothing is read — but the analysis
treats "no iterations" as "does not cover", so the root block is classified as not being a
stage pipeline and the `Matmul` rule's very first schedule primitive aborts.

The consumer is what exposes this: `baddbmm`/`addmm` keep the `T_add` block that reads the
matmul result in the same scope, so the region-cover check runs. A plain `torch.bmm` with a
zero batch gets past `reindex` and instead fails later inside `compute_at` with
`Check failed: (!info.dom.IsNothing())` (reported separately). The failure is a scheduling
crash on a legal, statically shaped program.

```python
import torch
import tvm
from tvm.relax.frontend.torch import from_exported_program


class M(torch.nn.Module):
    def forward(self, x, a, b):
        return torch.baddbmm(x, a, b, beta=1, alpha=1)


x = torch.randn(0, 5, 10, dtype=torch.float32, device="cuda")
a = torch.randn(0, 5, 5, dtype=torch.float32, device="cuda")
b = torch.randn(0, 5, 10, dtype=torch.float32, device="cuda")
ep = torch.export.export(M(), (x, a, b), strict=False)
try:
    tvm.compile(from_exported_program(ep), target="cuda")
except Exception as e:
    lines = str(e).splitlines()
    print(f"{type(e).__name__}: {lines[0]}")
    print([ln for ln in lines if ln.startswith("Error message:")][0])
```

Output:

```
ScheduleError: ScheduleError: An error occurred in the schedule primitive 'reindex'.
Error message: The scope s_tir.SBlock#0 is not a stage pipeline.
```

- Fails: `baddbmm` with a zero batch (`(0, 5, 5) @ (0, 5, 10)`), and with a zero `N`
  (`(2, 5, 5) @ (2, 5, 0)`), float32 and float16, static shapes.
- Passes: the same program with batch 1 or 2, and zero `K` (`(2, 5, 0) @ (2, 0, 10)`, whose
  result is zero-filled but whose iteration space is non-empty).
- Import succeeds; the crash is in schedule application.

Expected: an empty matmul compiles to code that produces the empty tensor. Either
`Matmul.apply` should decline the function when a loop extent is zero (as the other DLight
rules do when they return `None`), or the region-cover analysis should treat an empty
produced region as covering the (necessarily empty) consumed region instead of returning
`false`. The stage-pipeline classification should not fail for a legal empty program.

### Versions

```
TVM 0.28.dev0 (main @ 84657c01, 2026-12-02)
PyTorch 2.16.0.dev20261125+cu132 (torch.export frontend)
CUDA 13.2 (driver 580.95.05), GPU: Tesla T4
Python 3.11.15, Linux x86_64
```
