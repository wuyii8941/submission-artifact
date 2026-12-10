# DeepOpFuzz on TVM

This port tests forward compiler correctness on CUDA. PyTorch supplies generated programs, example inputs and the eager reference. The compiler under test is Apache TVM at `84657c01e5d3672cfd299bd3d5c77bff3888a1a9`.

## Execution and feedback

| Stage | Operation and recorded evidence |
|---|---|
| Generate | The scheduler selects a program seed, static or dynamic export, a value distribution and shape conditions. DeepOpFuzz allocates draws between TorchFuzz and OpInfo using recent kernel novelty, with a floor for each source. TorchFuzz uses its own fixed arm configuration. |
| Check the domain | The worker evaluates the original program eagerly and requires a tensor output. The current worker checks BF16 applicability on pre-SM80 GPUs. It attempts an FP64 eager reference when the program permits one. |
| Import and compile | The worker binds Python scalar arguments, calls `torch.export.export`, imports the exported program into Relax and compiles with the default CUDA pipeline. The result records the first failing stage. |
| Observe and compare | A pass instrument maps PrimFuncs to names. The DLight hook records the first applicable scheduling rule, operation-pattern hint and available iteration extents. The worker loads the compiled module and compares its forward output with eager on the same inputs. |
| Schedule the next program | DeepOpFuzz reuses seeds with rare signatures and probes adjacent shape ranges where the observed scheduling rule changes. Per-program records retain the stage, output comparison and observed kernels. |
| Review and measure | The repeat analysis checks candidate status, stage and normalized failure in two replay rounds. A classifier match nominates cases for mechanism review. Source evidence or a controlled reproduction supports a reviewed root. Coverage is computed separately. |

OATest takes a different entry point. It generates Relax programs and pass sequences directly. Its review uses representative replay and pass-input well-formedness. Each pass can impose further input requirements.

## Worker provenance

| Use | File in this artifact | SHA-256 |
|---|---|---|
| Current TVM worker | `code/tfk/worker_tvm.py` | `2db78e1107498bb3a8b95e016cef2bce2e0c34ea8ce62e061445985b80a88cbe` |
| TorchFuzz and DeepOpFuzz repeat snapshots, seeds 173173 and 941941 | `code/tfk/worker_tvm.py.pilot_v1` | `37b39e1a298a1222c27bd4506764b888dbf3240f09c191a19b90b4b76a60b376` |

All four repeat manifests match the second row. Their other 13 Python worker-package files match `code/tfk/` byte for byte. The current revision adds the BF16 hardware check and retains the head of long compiler diagnostics. Interpret historical candidate counts using the worker recorded in each run manifest.

## Preparing a treatment on another machine

Use a CUDA-enabled build of the pinned TVM revision, the matching TVM FFI runtime, and a Python environment containing the campaign's PyTorch nightly (`2.16.0.dev20261125+cu132`), NumPy and `ml_dtypes`. From the repository root, set `TFK_TVM_HOME` to the built source checkout and `RUN_ROOT` to a writable directory. The following command emits the DeepOpFuzz treatment with paths for this installation.

```sh
mkdir -p "$RUN_ROOT"
python tvm_port/prepare_arm.py tvm_ours --tvm-home "$TFK_TVM_HOME" > "$RUN_ROOT/arm.json"
```

Use `tvm_torchfuzz` for the baseline. If the TVM build requires a specific C++ runtime, pass `--preload /path/to/libstdc++.so.6`. The helper preserves sampling, mutation, feedback and the operator pool. The DeepOpFuzz arm also uses the 429-entry OpInfo allowlist packaged in `code/arms/opinfo_keys_tvm.json`. The existing campaign entry point accepts this relocated configuration and snapshots the worker package into the output directory. For a short check on one available GPU, use a fresh output directory and the Python interpreter for that environment.

```sh
python tvm_port/code/tfk/campaign.py --arm "$RUN_ROOT/arm.json" \
  --python "$(command -v python)" --cxx "$(command -v c++)" --gpus 0 \
  --per-gpu 1 --seed 173173 --seconds 300 --max-programs 1 \
  --out "$RUN_ROOT/tvm-check"
```

Inspect `manifest.json` for the treatment and code hashes and `results/hour*.jsonl` for the program outcome. A single generated program can stop at an earlier stage. This command uses the current worker. For byte-identical repeat reproduction, use a separate copy of `code/` and replace that copy's `tfk/worker_tvm.py` with its `worker_tvm.py.pilot_v1` before invoking its campaign entry point.

## Coverage

The campaign's per-program TVM K2 field (`observed.k2`) stores normalized PrimFunc name and scheduling rule. The scheduler also has a signature including the operation-pattern hint. Name the field used when comparing methods.

For source coverage, the fixed scope contains the 15 complete C++ translation units under `src/relax/transform` implementing Relax transforms explicitly listed in the default CUDA pipeline. The denominator includes 3,653 executable lines and 10,128 GCC branch directions. The file list, pipeline and source fingerprints, and two VM transforms outside the selected directory are recorded in [the scope manifest](coverage/cuda_relax_scope.json). This scope was fixed on December 7, after seed 2026 and after the repeats had started.

To read one isolated GCC profile, provide the source tree, a profile directory containing the instrumented build's `.gcno` files and the run's `.gcda` counters, and the matching gcov executable (GCC 13.4.0 for the archived runs).

```sh
python tvm_port/coverage/cuda_relax.py --source "$TFK_TVM_HOME" \
  --profile "$PROFILE_BUILD" --gcov "$GCOV"
```

The reader checks source hashes and per-file denominators. Lines count if executed and branches count if taken at least once. A measured profile retains zero-hit files in its denominator. A missing profile yields no measurement. The OATest repeats have no gcov recording. As a cross-check, DeepOpFuzz seed 173173 gives 2,266/3,653 lines and 2,666/10,128 branch directions.
