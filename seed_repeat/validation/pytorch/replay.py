"""Independent replay of the active issue drafts in per-build, per-process directories."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RC = ROOT.parent
T = Path("/data1/tzh")
BUILDS = {"1130": "nightly_latest", "1125": "main_eval_cu132_1125"}


def run(job, gpu):
    build, source, tag = job
    folder = ROOT / "runs" / build / tag
    folder.mkdir(parents=True, exist_ok=False)
    md = source.read_bytes()
    code, = re.findall(r"^```python\n(.*?)^```", md.decode(), re.M | re.S)
    fname = folder / "example.py"
    fname.write_text(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_COMPILE_THREADS="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CXX=str(T / "conda-envs/forkcert/bin/g++"))
    for key in ["TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"]:
        sub = folder / key.lower()
        sub.mkdir()
        env[key] = str(sub)
    py = T / "conda-envs" / BUILDS[build] / "bin/python"
    before = time.monotonic()
    with (folder / "stdout.log").open("x") as out, (folder / "stderr.log").open("x") as err:
        try:
            process = subprocess.run([py, "-I", "-B", "-u", fname], cwd=folder, env=env, stdout=out, stderr=err, timeout=180)
            exitcode = process.returncode
        except subprocess.TimeoutExpired:
            exitcode = "timeout"
    receipt = dict(build=build, executable=str(py), tag=tag, source=str(source),
                   draft_sha256=hashlib.sha256(md).hexdigest(), script_sha256=hashlib.sha256(fname.read_bytes()).hexdigest(),
                   exitcode=exitcode, wall_seconds=round(time.monotonic()-before,2), gpu=gpu)
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(build, tag, exitcode, flush=True)


def main():
    jobs = []
    for build in BUILDS:
        for source in sorted((RC / "issue_drafts").glob("M*.md")):
            if source.stem != "M63":
                jobs.append((build, source, source.stem))
        for source in sorted((RC / "issue_review_20261204").glob("M*/ISSUE.md")):
            if source.parent.name in {"M45","M49","M51","M58"}:
                jobs.append((build, source, source.parent.name + "_revised"))
    def lane(index):
        for job in jobs[index::6]:
            run(job, 8 + index)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(lane, range(6)))


if __name__ == "__main__":
    main()
