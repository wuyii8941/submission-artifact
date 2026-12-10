"""Print the archived TVM treatment with this checkout's runtime paths."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("tvm_ours", "tvm_torchfuzz"))
    parser.add_argument("--tvm-home", required=True, type=Path,
                        help="TVM source tree with python/ and build/lib/")
    parser.add_argument("--preload", type=Path, help="optional toolchain libstdc++.so.6")
    args = parser.parse_args()
    home = args.tvm_home.resolve()
    if not (home / "python/tvm").is_dir() or not (home / "build/lib").is_dir():
        parser.error("--tvm-home must contain a built TVM checkout")
    arms = Path(__file__).resolve().parent / "code/arms"
    config = json.loads((arms / (args.method + ".json")).read_text())
    env = config["worker_env"]
    env.pop("LD_PRELOAD", None)
    if args.preload:
        env["LD_PRELOAD"] = str(args.preload.resolve(strict=True))
    env["TFK_TVM_HOME"] = str(home)
    env["TVM_TIRX_LIBRARY_PATH"] = str(home / "build/lib")
    # Use the active environment for ml_dtypes. The worker accepts an extra
    # dependency directory; its original fallback points to the lab checkout.
    env["TFK_TVM_PYDEPS"] = str(arms.parent / "pydeps")
    if "TFK_OPINFO_KEYS" in env:
        keys = arms / "opinfo_keys_tvm.json"
        if hashlib.sha256(keys.read_bytes()).hexdigest() != "c9adac31837355ffeff7930144b8b9f58cb89072e8380ddfb3d7de48c3b412c3":
            parser.error("OpInfo allowlist differs from the archived TVM treatment")
        env["TFK_OPINFO_KEYS"] = str(keys)
    json.dump(config, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
