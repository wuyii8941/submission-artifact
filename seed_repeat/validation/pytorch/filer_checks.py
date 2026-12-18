from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from controls import one, root

linear = """import torch
from torch.nn import functional as F

def resize(x):
    return F.interpolate(x, size=67, mode="linear", align_corners=False)

x = torch.zeros((1, 1, 101), dtype=torch.float64, device="cuda")
x[0, 0, 93] = -48
x[0, 0, 94] = 19
for label, f in [("eager", resize), ("static", torch.compile(resize, dynamic=False)),
                 ("dynamic", torch.compile(resize, dynamic=True))]:
    y = f(x)[0, 0, 62]
    print(label, y.item(), flush=True)
    torch.testing.assert_close(y, torch.zeros_like(y))
"""
public_matmul = (root / "controls/M56_public/example.py").read_text()
if __name__ == "__main__":
    jobs = [(("M64_pixel_" + build, linear, Path("/data1/tzh/conda-envs") / env / "bin/python"), gpu)
            for build, env, gpu in [("1130","nightly_latest",14), ("1125","main_eval_cu132_1125",15)]]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda job: one(*job), jobs))
    one(("M56_public_1125", public_matmul, Path("/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python")), 15)
