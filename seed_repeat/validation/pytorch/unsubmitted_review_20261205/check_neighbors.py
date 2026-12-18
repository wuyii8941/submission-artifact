"""Bounded, isolated comparisons against nearby public reports."""
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent


def execute(case):
    src = (root / "runs" / case[:3] / "positive/example.py").read_text()
    if case in ("M59", "M60"):
        from torch._inductor import config
        config.triton.mix_order_reduction = False
        print("mix_order_reduction", config.triton.mix_order_reduction, flush=True)
    elif case == "N02":
        src = src.replace("except Exception as e:", "except Exception as e:\n    raise")
    elif case == "N02_order":
        from torch._inductor.fx_passes import joint_graph as jg
        fold = jg.constant_fold_uniform_value
        def bad_edges(graph):
            order = {node: pos for pos, node in enumerate(graph.nodes)}
            return [(node.name, dep.name) for node in graph.nodes for dep in node.all_input_nodes
                    if order[dep] >= order[node]]
        def ordered(gm):
            before = bad_edges(gm.graph)
            result = fold(gm)
            after = bad_edges(gm.graph)
            print("forward references before / after folding", before, after, flush=True)
            if after:
                jg.stable_topological_sort(gm.graph)
                gm.graph.lint()
                gm.recompile()
            return result
        jg.constant_fold_uniform_value = ordered
    elif case == "N06_printer":
        from torch._inductor.codegen.triton import TritonPrinter
        original = TritonPrinter._print_ModularIndexing
        def trace(self, expr):
            code = original(self, expr)
            print("ModularIndexing", expr, code, flush=True)
            return code
        TritonPrinter._print_ModularIndexing = trace
    exec(compile(src, str(root / "runs" / case / "positive/example.py"), "exec"), {})


def run(extra=False):
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True).splitlines()
    devices = []
    for line in inventory.splitlines():
        index, uuid, mem, utilization = map(str.strip, line.split(","))
        if uuid not in busy and int(mem) < 256 and int(utilization) == 0:
            devices.append(index)
    assert devices, "No idle GPU"
    devices = devices[:2]
    cases = ["N02_order", "N06_printer"] if extra else ["M59", "M60", "N02", "N06"]

    def lane(index):
        for case in cases[index::len(devices)]:
            dest = root / "neighbors" / case
            dest.mkdir(parents=True, exist_ok=False)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index], OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1",
                       CXX="/data1/tzh/conda-envs/forkcert/bin/g++")
            for key in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                loc = dest / "cache" / key
                loc.mkdir(parents=True)
                env[key] = str(loc)
            if case == "N06":
                env["TORCH_LOGS"] = "output_code"
            with (dest / "stdout.log").open("x") as stdout, (dest / "stderr.log").open("x") as stderr:
                result = subprocess.run(["/data1/tzh/conda-envs/nightly_latest/bin/python", "-I", "-B", "-u",
                                         str(Path(__file__).resolve()), case], env=env, cwd=dest,
                                        stdout=stdout, stderr=stderr, timeout=150)
            print(case, result.returncode, flush=True)

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(lane, range(len(devices))))


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "more":
        run(extra=len(sys.argv) > 1)
    else:
        execute(sys.argv[1])
