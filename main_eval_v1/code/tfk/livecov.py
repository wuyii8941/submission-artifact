"""Real-time line+branch coverage of the compiler's Python code (main_eval_v1).

Metric definitions follow cov_v1: coverage.py with branch=True over
torch/{_inductor,_dynamo,_functorch,_decomp,_refs,_prims,fx} of the torch that
is imported (paths derived at runtime from torch.__file__, never hard-coded).
Disk bound: each result carries only the lines/arcs this worker process has not
reported before. A worker runs tasks in increasing task-id order, so the union
of deltas over records with id <= N equals the exact union over those records.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'covdeps'))
import coverage  # noqa: E402  (coverage 7.17.5, the cov_v1 copy)
assert 'covdeps' in coverage.__file__
import torch  # noqa: E402
import torch._inductor.config as icfg  # noqa: E402

# cov_v1 ran with caches disabled so every program's compile path is measured.
icfg.force_disable_caches = True
# In-process compilation (as worker.py and cov_v1). With the parallel compile
# pool, per-program start/stop deltas exceeded a single-session reference by
# 0.14% (async_compile/triton_heuristics); with 1 thread they match exactly.
icfg.compile_threads = 1

TP = os.path.dirname(torch.__file__)
DIRS = ('_inductor', '_dynamo', '_functorch', '_decomp', '_refs', '_prims', 'fx')
INCLUDE = [os.path.join(TP, d, '*') for d in DIRS]


class LiveCov:
    def __init__(self):
        self.cov = coverage.Coverage(data_file=None, branch=True, include=INCLUDE, config_file=False)
        self.seen_l, self.seen_a = {}, {}

    def start(self):
        self.cov.erase()
        self.cov.start()

    def stop_delta(self):
        self.cov.stop()
        d = self.cov.get_data()
        out_l, out_a = {}, {}
        for f in d.measured_files():
            k = os.path.relpath(f, TP)
            sl = self.seen_l.setdefault(k, set())
            sa = self.seen_a.setdefault(k, set())
            nl = set(d.lines(f) or ()) - sl
            na = {tuple(x) for x in (d.arcs(f) or ())} - sa
            if nl:
                sl |= nl
                out_l[k] = sorted(nl)
            if na:
                sa |= na
                out_a[k] = [v for a in sorted(na) for v in a]  # flat pairs
        return {'l': out_l, 'a': out_a}
