from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile

out = Path(__file__).resolve().parent
audit = out.parent
project = audit.parents[2]
python = "/data1/tzh/conda-envs/nightly_latest/bin/python"
b2 = audit / "upstream_batch_2/runs"
def example(path):
    return path.read_text()

def cases():
    r = {}
    code = """import torch
def f(x): return torch.var(x, dim=1, correction=2)
x = torch.tensor([[1., 3.], [2., 4.], [3., 5.]], requires_grad=True)
v = f(x)
print("eager", v.tolist(), "gradient", torch.autograd.grad(v.sum(), x)[0].tolist(), flush=True)
print("compiled", torch.compile(f, dynamic=True, fullgraph=True)(x).tolist())
"""
    r["M47"] = (code, code.replace("dynamic=True", "dynamic=False"))
    p = b2 / "reductions_v4/M52"
    r["M52"] = tuple(example(p / f"1130_{k}/example.py") for k in ("positive", "control"))
    for id in ("M59", "M60", "M62"):
        p = b2 / ("reductions_v3/M60/1130_positive" if id == "M60" else f"previous_and_remaining/{id}/1130_retained")
        code = example(p / "example.py")
        control = ("import torch._inductor.config as cfg\ncfg.triton.nested_reduction = False\n" + code) if id != "M62" else code.replace("dynamic=True", "dynamic=False")
        r[id] = (code, control)
    for id in ("N02","N05","N06","N07"):
        p, = (project / "ablation/rootcause/repro_new").glob(f"{id}_*.py")
        code = example(p)
        if id == "N02":
            control = code.replace("if len(sys.argv) > 1 and sys.argv[1] == 'nofold':", "if True:")
        elif id == "N05":
            control = code.replace("torch.signbit(s)", "(s < 0)")
        elif id == "N06":
            control = code.replace("dynamic=True", "dynamic=False")
        else:
            control = code.replace("dtype=torch.int64, device='cuda')", "dtype=torch.float64, device='cuda').round().long()")
        assert code != control
        r[id] = (code,control)
    return r

def run_group(group):
    data = cases()
    if group == "cpu":
        devices = [None,None]
        ids = ["M47","M52"]
    else:
        with_gpus = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines()
        devices = []
        for line in with_gpus.splitlines():
            i,u,mem,use=map(str.strip,line.split(","))
            if u not in busy and int(mem) < 256 and int(use)==0:
                devices.append(i)
        devices = devices[:3]
        assert devices, "No idle GPU"
        ids = ["M59","M60","M62","N02","N05","N06","N07"]
    def lane(ix):
        for id in ids[ix::len(devices)]:
            for mode,src in zip(("positive","control"),data[id]):
                if mode=="control" and id=="M62": assert src!=data[id][0]
                dest = out/"runs"/id/mode
                dest.mkdir(parents=True,exist_ok=False)
                path=dest/"example.py"
                path.write_text(src)
                with tempfile.TemporaryDirectory(dir="/data1/tzh/tmp",prefix="pt_pending_") as temp:
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[ix] or "",OMP_NUM_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CXX="/data1/tzh/conda-envs/forkcert/bin/g++")
                    for k in ["TMPDIR","XDG_CACHE_HOME","TRITON_CACHE_DIR","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR"]:
                        loc=Path(temp)/k.lower()
                        loc.mkdir()
                        env[k]=str(loc)
                    with (dest/"stdout.log").open("x") as so, (dest/"stderr.log").open("x") as se:
                        try:
                            rc=subprocess.run([python,"-B","-I","-u",str(path)],cwd=dest,env=env,stdout=so,stderr=se,timeout=150).returncode
                        except subprocess.TimeoutExpired:
                            rc="timeout"
                (dest/"receipt.json").write_text(json.dumps({"id":id,"mode":mode,"exitcode":rc,"device":devices[ix] or "CPU","sha256":hashlib.sha256(src.encode()).hexdigest()})+"\n")
                print(id,mode,rc,flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool: list(pool.map(lane,range(len(devices))))

if __name__ == "__main__":
    assert sys.argv[1] in ("gpu","cpu")
    run_group(sys.argv[1])
