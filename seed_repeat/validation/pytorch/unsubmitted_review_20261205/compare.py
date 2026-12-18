"""Compare the remaining suspects with the specific fixes or mechanisms implicated by prior reports."""
import inspect, os, runpy, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess

directory = Path(__file__).resolve().parent

def run_one(case):
    import torch
    upstream = directory / "runs" / case / "positive/example.py"
    if case in ("M59","M60"):
        import torch._inductor.scheduler as scheduler
        from torch._inductor import config
        print("mix_order", config.triton.mix_order_reduction, flush=True)
        method = scheduler.NestedReduction.plan_from_topology.__func__
        def guard(cls, outer, grouped, *args):
            if len(grouped.group[1]) != 2 or len(outer.group[1]) != 2:
                print("declined layout", type(grouped).__name__, str(grouped.group[1]), flush=True)
                return None
            return method(cls, outer, grouped, *args)
        scheduler.NestedReduction.plan_from_topology = classmethod(guard)
    if case == "M52":
        from torch._inductor.index_propagation import TypedExpr
        from torch.utils._sympy.functions import ToFloat
        import sympy
        prior = TypedExpr.__post_init__
        def dump(self):
            try:
                return prior(self)
            except TypeError:
                print("TypedExpr",repr(self.expr),sympy.srepr(self.expr),"dtype",self.dtype,
                      "symbols",str(self.expr.free_symbols),"contains ToFloat",self.expr.has(ToFloat),flush=True)
                raise
        TypedExpr.__post_init__ = dump
    if case == "N02":
        from torch._inductor.fx_passes import joint_graph as jg
        from graphlib import TopologicalSorter, CycleError
        from collections import deque
        old = jg._has_self_referential_shape
        def extended(shapes,node):
            if old(shapes,node):return True
            todo=deque(s for s in shapes if isinstance(s,torch.fx.Node))
            seen=set()
            while todo:
                cur=todo.popleft()
                if cur is node:
                    print("M61 extended guard hit",node,flush=True)
                    return True
                if cur not in seen:
                    seen.add(cur)
                    todo.extend(cur.all_input_nodes)
            return False
        jg._has_self_referential_shape = extended
        fold=jg.constant_fold_uniform_value
        def audit(g,tag):
            nodes=set(g.nodes)
            dangling=[(n.name,i.name) for n in g.nodes for i in n.all_input_nodes if i not in nodes]
            try:
                TopologicalSorter({n:list(n.all_input_nodes) for n in g.nodes}).prepare()
                cycle=False
            except CycleError:
                cycle=True
            print(tag,"dangling",dangling,"cycle",cycle,flush=True)
        def traced(gm):
            audit(gm.graph,"before folding")
            out=fold(gm)
            audit(gm.graph,"after folding")
            return out
        jg.constant_fold_uniform_value=traced
    if case=="N06":
        # Preserve the scalar arithmetic comparison and remove fmod entirely.
        def only_floor(a, ref):
            return torch.div(a, ref.new_full((), -16, dtype=torch.int8), rounding_mode="floor")
        arg=torch.zeros(3,device="cuda",dtype=torch.int8)
        dyn=torch.compile(only_floor,dynamic=True)
        for a in (9,20):
            print("without fmod",a,"eager",only_floor(a,arg).item(),"compiled",dyn(a,arg).item(),flush=True)
        return
    runpy.run_path(str(upstream),run_name="__main__")

def launch(group):
    cases=["M52"] if group=="cpu" else ["M59","M60","N02","N06"]
    if group!="cpu":
        info=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        taken=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines()
        gpus=[l.split(",")[0].strip() for l in info.splitlines() if l.split(",")[1].strip() not in taken and int(l.split(",")[2])<256 and int(l.split(",")[3])==0][:2]
        assert gpus
    else:gpus=[""]
    def lane(i):
        for case in cases[i::len(gpus)]:
            dest=directory/"compare"/case
            dest.mkdir(parents=True,exist_ok=False)
            with tempfile.TemporaryDirectory(prefix="pt_diff_",dir="/data1/tzh/tmp") as temp:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus[i],OMP_NUM_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CXX="/data1/tzh/conda-envs/forkcert/bin/g++")
                for k in ("TMPDIR","XDG_CACHE_HOME","TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH"):
                    loc=Path(temp)/k
                    loc.mkdir()
                    env[k]=str(loc)
                with (dest/"stdout.log").open("x") as so,(dest/"stderr.log").open("x") as se:
                    r=subprocess.run(["/data1/tzh/conda-envs/nightly_latest/bin/python","-I","-B","-u",str(Path(__file__).resolve()),case],env=env,cwd=dest,stdout=so,stderr=se,timeout=150)
                print(case,r.returncode,flush=True)
    with ThreadPoolExecutor(len(gpus)) as p:list(p.map(lane,range(len(gpus))))
if __name__=="__main__":
    if sys.argv[1] in ("gpu","cpu"):launch(sys.argv[1])
    else:run_one(sys.argv[1])
