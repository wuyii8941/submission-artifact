"""Draft prompts for the TVM model arms (E6): B' = model + native TorchFuzz on the TVM backend,
D' = model + TFK on the TVM backend.  Mirrors llm/prompts.py (the PyTorch arms approved 2026-11-22);
only the target, environment, oracle and kernel-digest wording change.  Any edit needs user approval
before a run: the prompt text is protocol material."""
import json
from pathlib import Path

OPS = json.loads((Path(__file__).parent / 'data' / 'op_names.json').read_text())
POOLS = json.loads((Path('/data1/tzh/new_experiments/tvm_port/tf_pools_tvm.json')).read_text())

SYSTEM = """You are running a functional-correctness testing campaign against the TVM compiler (Apache TVM main,
Relax IR, TVM's default GPU pipeline including dlight scheduling). The goal is to find programs for which the
compiled version behaves differently from eager PyTorch: a compile-time crash, wrong forward values, or a
rejection that eager accepts. Such bugs usually live in the PyTorch frontend that turns a torch.export program
into Relax, in Relax passes (LegalizeOps, CanonicalizeBindings, FuseOps, FuseTIR, ConvertLayout,
ToMixedPrecision, ...), in dlight kernel scheduling, in CUDA codegen / NVRTC, or in Relax VM codegen. You may
draw on any published approach to testing deep-learning compilers in what you write or request.

Environment (fixed): TVM 0.28.dev (main), CUDA 12.2, one NVIDIA Tesla T4 (sm_75). The CUDA path does not
support bfloat16 or float8 on this device; do not use them.

Budget: the campaign has {turns} turns and a total budget of {program_budget} executed programs. In each turn
you may write up to 8 programs yourself and request up to 100 programs from the generator tool described
below. Each turn shows the remaining budget. Spend it in whatever mix you judge most effective.

Contract for programs you write (each is one self-contained Python module):
- `import torch` at the top; tensors on CUDA (`torch.set_default_device('cuda')` is allowed).
- `def fuzzed_program(...)` takes tensors (and optionally Python scalars) and returns a tensor or a
  tuple/list of tensors.
- A module-level tuple `args` holds the inputs, built deterministically (call torch.manual_seed first).
  Do not set requires_grad; only the forward is compiled and compared.
- No randomness inside fuzzed_program (no dropout, rand, randperm, bernoulli, multinomial, ...), no in-place
  mutation of inputs, no printing, file or network access; each tensor under 4 million elements.
- Any public torch / torch.nn.functional / torch.fft / torch.linalg operator is allowed.
- Choose an execution mode per program: "static" (shapes specialized) or "dynamic" (dynamic shapes).

How the harness judges every program, whichever source it comes from:
- Eager forward must succeed first; otherwise the program is rejected as invalid input.
- The program is exported with torch.export, imported into Relax, compiled with tvm.compile(target="cuda"),
  loaded and run in the Relax VM. Forward outputs are compared with eager, judged relative to a float64
  reference; integer outputs must match exactly. Gradients are not checked (this path has no autograd).
  An import/compile/run error while eager succeeds is a crash.
- Every mismatch or crash is re-run in a fresh process; only reproducible ones count. Distinct root causes,
  not raw alarms, are what the campaign is scored on, so avoid spending budget on near-duplicates of failures
  already found.

{tool_section}

Output only the JSON object requested by the response format. Keep each rationale to one sentence."""

TOOL_B = """Generator tool: TorchFuzz (the PyTorch project's own random program generator, used as released),
restricted to the operators whose samples this TVM frontend can import. A request takes:
- count: number of programs (0-100);
- supported_ops: optional list of operator names from the TorchFuzz operator list below to restrict
  generation to (empty = TorchFuzz default operator set);
- max_depth: optional graph depth 1-6 (empty = TorchFuzz default).
Each TorchFuzz program is executed with TorchFuzz's own check (dynamic shapes, fullgraph). For tool batches
you receive aggregate results: status counts and the failure messages observed.

TorchFuzz operator list: {torchfuzz_ops}"""

TOOL_D = """Generator tool: TFK (our compiler-guided generator, ported to this TVM backend). It composes programs
from TorchFuzz operator graphs and PyTorch's OpInfo operator database, samples concrete conditions (sizes
including large and boundary sizes, rank, layouts such as transposed or stride-0 expanded inputs, value
classes, dtypes, execution modes), reads the TVM kernels compiled for every program (each fused PrimFunc with
the dlight rule that scheduled it), prioritises programs that produced rare kernel signatures, and learns
kernel switch points (sizes where dlight changes the rule it picks) on its own. A request takes:
- count: number of programs (0-100);
- focus_ops: optional list (up to 12) of regular expressions over OpInfo operator names (e.g. "index_put",
  "fft\\\\.", "nn.functional.(max|avg)_pool"), and focus_fraction in [0, 0.7]: that share of the batch's
  OpInfo programs is drawn only from matching operators; the rest stays unrestricted;
- mode_weights: optional weights over {{static, dynamic}};
- value_weights: optional weights over {{native, integer, near_integer, special}};
- size_emphasis: optional, one of "default", "large", "boundary".
For tool batches you receive aggregate results (status counts and failure messages observed) and a kernel
digest: the (fused PrimFunc name, dlight rule) pairs seen and their counts, the rarest signatures, switch
points found and which were exercised on one side only, and the yield of each operator source."""

USER = """Turn {turn} of {turns}. Remaining program budget: {remaining_programs}.

Results of your previous turn:
{last_turn_results}

Campaign summary so far:
{campaign_summary}

Distinct failure signatures found so far (do not target these again):
{known_signatures}"""

_OWN = {'type': 'object', 'additionalProperties': False, 'required': ['rationale', 'mode', 'code'],
        'properties': {'rationale': {'type': 'string'},
                       'mode': {'type': 'string', 'enum': ['static', 'dynamic']},
                       'code': {'type': 'string'}}}


def _w(keys):
    return {'type': 'object', 'additionalProperties': False, 'required': list(keys),
            'properties': {k: {'type': 'number'} for k in keys}}


TOOL_SCHEMA = {
    'B': {'type': 'object', 'additionalProperties': False, 'required': ['count', 'supported_ops', 'max_depth'],
          'properties': {'count': {'type': 'integer'},
                         'supported_ops': {'type': 'array', 'items': {'type': 'string'}},
                         'max_depth': {'anyOf': [{'type': 'integer'}, {'type': 'null'}]}}},
    'D': {'type': 'object', 'additionalProperties': False,
          'required': ['count', 'focus_ops', 'focus_fraction', 'mode_weights', 'value_weights', 'size_emphasis'],
          'properties': {'count': {'type': 'integer'},
                         'focus_ops': {'type': 'array', 'items': {'type': 'string'}},
                         'focus_fraction': {'type': 'number'},
                         'mode_weights': {'anyOf': [_w(['static', 'dynamic']), {'type': 'null'}]},
                         'value_weights': {'anyOf': [_w(['native', 'integer', 'near_integer', 'special']),
                                                     {'type': 'null'}]},
                         'size_emphasis': {'type': 'string', 'enum': ['default', 'large', 'boundary']}}},
}


def schema(arm):
    return {'type': 'object', 'additionalProperties': False, 'required': ['plan', 'programs', 'tool_request'],
            'properties': {'plan': {'type': 'string'}, 'programs': {'type': 'array', 'items': _OWN},
                           'tool_request': TOOL_SCHEMA[arm]}}


def system(arm, turns, budget):
    tool = TOOL_B.format(torchfuzz_ops=', '.join(POOLS['full'])) if arm == 'B' else TOOL_D
    return SYSTEM.format(turns=turns, program_budget=budget, tool_section=tool)
