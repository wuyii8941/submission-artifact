"""Measure the frozen CUDA Relax pass scope in one isolated GCC coverage profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistic(block, label):
    match = re.search(rf"^{label}:([\d.]+)% of (\d+)$", block, re.MULTILINE)
    if not match:
        raise ValueError(f"missing {label} in gcov output")
    percent, total = match.groups()
    # gcov rounds to two decimals. For these denominators the count is unique.
    if int(total) >= 10000:
        raise ValueError("denominator too large for exact percentage inversion")
    return round(float(percent) * int(total) / 100), int(total)


def measure(source_root, profile, gcov):
    scope = json.loads(Path(__file__).with_name("cuda_relax_scope.json").read_text())
    for path, expected in scope["anchors"].items():
        if digest(source_root / path) != expected:
            raise ValueError(f"pipeline differs from frozen scope: {path}")
    objects = profile / "CMakeFiles/tvm_compiler.dir"
    if not next(objects.rglob("*.gcda"), None):
        raise ValueError("profile has no execution counters")
    counts = []
    for name, expected in scope["files"].items():
        relative = Path("src/relax/transform") / name
        if digest(source_root / relative) != scope["source_sha256"][name]:
            raise ValueError(f"source differs from frozen scope: {name}")
        note = objects / relative.with_suffix(".cc.gcno")
        if not note.is_file():
            raise ValueError(f"missing coverage note for {name}")
        result = subprocess.run([gcov, "-n", "-b", str(note)], capture_output=True,
                                text=True, check=True, env={**os.environ, "LC_ALL": "C"})
        # A missing data file contributes zero hits, provided its static
        # note supplies the expected denominator. Reject corrupt profiles.
        diagnostics = result.stderr.strip().splitlines()
        missing = not note.with_suffix(".gcda").exists()
        if any("cannot open data file, assuming not executed" not in line or not missing
               for line in diagnostics):
            raise ValueError(f"{name}: {result.stderr.strip()}")
        sections = re.split(r"^File '([^']+)'$", result.stdout, flags=re.MULTILINE)
        blocks = [block for path, block in zip(sections[1::2], sections[2::2])
                  if Path(path).parts[-len(relative.parts):] == relative.parts]
        if len(blocks) != 1:
            raise ValueError(f"expected one gcov entry for {relative}")
        line_hits, lines = statistic(blocks[0], "Lines executed")
        branch_hits, branches = statistic(blocks[0], "Taken at least once")
        if [lines, branches] != expected or (missing and (line_hits or branch_hits)):
            raise ValueError(f"coverage inventory mismatch for {name}")
        counts.append((line_hits, lines, branch_hits, branches))
    return dict(zip(("lines_hit", "lines_total", "branches_taken", "branches_total"), map(sum, zip(*counts))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="TVM source checkout")
    parser.add_argument("--profile", type=Path, required=True, help="per-run build tree with .gcno and .gcda")
    parser.add_argument("--gcov", default="gcov", help="gcov matching the instrumented compiler")
    args = parser.parse_args()
    print(json.dumps(measure(args.source.resolve(), args.profile.resolve(), args.gcov)))
