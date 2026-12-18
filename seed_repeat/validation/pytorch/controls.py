"""Independent single-factor controls on the Nov 30 wheel. No search or generation."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
rc = root.parent
latest = Path("/data1/tzh/conda-envs/nightly_latest/bin/python")
changes = {
    46: ("with torch.inference_mode():", "with torch.no_grad():"),
    47: ("correction=2", "correction=1"),
    48: ("x.contiguous(memory_format=torch.channels_last)", "x.contiguous()"),
    50: ("dynamic=True", "dynamic=False"),
    52: ("dynamic=True", "dynamic=False"),
    53: ("0.4j", "0.4"),
    54: ("torch.take(torch.tan(x), idx)", "torch.take(x, idx)"),
    55: ("dtype=torch.bool", "dtype=torch.float16"),
    56: ("dynamic=True", "dynamic=False"),
    57: ("torch.add(-5,", "torch.add(torch.tensor(-5),"),
    59: ("import torch", "import os\nos.environ['TORCHINDUCTOR_NESTED_REDUCTION']='0'\nimport torch"),
    60: ("import torch", "import os\nos.environ['TORCHINDUCTOR_NESTED_REDUCTION']='0'\nimport torch"),
    61: ("dynamic=True", "dynamic=False"),
    62: ("dynamic=True", "dynamic=False"),
    65: ("torch.complex64", "torch.float32"),
    66: ("torch.complex64", "torch.float32"),
    67: ("torch.ones(3, 10", "torch.ones(1, 10"),
    68: (".transpose(1, 2)", ".transpose(1, 2).contiguous()"),
}


def one(job, gpu):
    tag, code, py = job
    d = root / "controls" / tag
    d.mkdir(parents=True, exist_ok=False)
    script = d / "example.py"
    script.write_text(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_COMPILE_THREADS="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CXX="/data1/tzh/conda-envs/forkcert/bin/g++")
    for key in ("TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        sub = d / key.lower()
        sub.mkdir()
        env[key] = str(sub)
    with (d / "stdout.log").open("x") as out, (d / "stderr.log").open("x") as err:
        p = subprocess.run([py, "-I", "-B", "-u", script], cwd=d, env=env, stdout=out, stderr=err, timeout=150)
    (d / "receipt.json").write_text(json.dumps({"tag":tag,"exitcode":p.returncode,"python":str(py),"gpu":gpu}))
    print(tag,p.returncode,flush=True)


def main():
    jobs = []
    for i, (a,b) in changes.items():
        src = (root / "runs/1130" / f"M{i}" / "example.py").read_text()
        assert a in src
        jobs.append((f"M{i}", src.replace(a,b), latest))
    for i in (45,49,51,58):
        text=(rc / "issue_review_20261204" / f"M{i}/control.py").read_text()
        jobs.append((f"M{i}",text,latest))
    jobs.append(("M63_eager_only", """import torch
from torch.nn.functional import pad
for device in ('cpu', 'cuda'):
    x = torch.ones((1, 1, 3, 3), device=device, dtype=torch.bool)
    out = pad(x, (1, 1, 1, 1))
    print(device, out[0, 0, 0, 0].item(), out[0, 0, 2, 2].item())
""", latest))
    jobs.append(("M64_exact", """import torch
from fractions import Fraction
def scale(t): return t * (t.shape[-1] / 3)
x = torch.ones(101,device='cuda',dtype=torch.float64)
ref=float(Fraction(101,3))
for label, f in [('eager',scale),('static',torch.compile(scale,dynamic=False)),('dynamic',torch.compile(scale,dynamic=True))]:
    y=f(x)
    print(label,y[0].item(),torch.isclose(y,torch.full_like(y,ref)).all().item())
    try: torch.testing.assert_close(y,torch.full_like(y,ref))
    except AssertionError: print('torch.testing.assert_close default: FAIL')
    else: print('torch.testing.assert_close default: PASS')
""", latest))
    collect = """import sys, platform, torch, triton
from torch.utils.collect_env import get_pretty_env_info
print(sys.version, platform.libc_ver(),torch.__version__,torch.version.git_version,triton.__version__)
print(get_pretty_env_info())
"""
    for stamp, py in (("1130",latest),("1125",Path("/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python"))):
        jobs.append(("env_"+stamp, collect, py))
    def lane(i):
        for job in jobs[i::5]: one(job, 8+i)
    with ThreadPoolExecutor(5) as pool: list(pool.map(lane,range(5)))


if __name__ == "__main__": main()
