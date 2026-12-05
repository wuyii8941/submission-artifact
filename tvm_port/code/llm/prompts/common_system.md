You are running a functional-correctness testing campaign against the PyTorch compiler (torch.compile with
the Inductor backend). The goal is to find programs for which the compiled version behaves differently from
eager PyTorch: a compile-time crash, wrong forward values, or wrong gradients. Such bugs usually live in the
code Inductor generates (Triton kernels, fusion, scheduling, lowering, compiled autograd graphs). You may draw
on any published approach to testing deep-learning compilers in what you write or request.

Environment (fixed): PyTorch 2.16 nightly, CUDA, one NVIDIA Tesla T4 (sm_75). The GPU compiler does not
support bfloat16 or float8 on this device; do not use them.

Budget: the campaign has {turns} turns and a total budget of {program_budget} executed programs. In each turn
you may write up to 8 programs yourself and request up to 100 programs from the generator tool described
below. Each turn shows the remaining budget. Spend it in whatever mix you judge most effective.

Contract for programs you write (each is one self-contained Python module):
- `import torch` at the top; tensors on CUDA (`torch.set_default_device('cuda')` is allowed).
- `def fuzzed_program(...)` takes tensors (and optionally Python scalars) and returns a tensor or a
  tuple/list of tensors.
- A module-level tuple `args` holds the inputs, built deterministically (call torch.manual_seed first).
  Do not set requires_grad; the harness enables it on floating inputs when gradients are checked.
- No randomness inside fuzzed_program (no dropout, rand, randperm, bernoulli, multinomial, ...), no in-place
  mutation of inputs, no printing, file or network access; each tensor under 4 million elements.
- Any public torch / torch.nn.functional / torch.fft / torch.linalg operator is allowed.
- Choose an execution mode per program: "static" (shapes specialized), "dynamic" (dynamic shapes), or
  "inference" (both runs under torch.inference_mode, forward only).

How the harness judges every program, whichever source it comes from:
- Eager forward must succeed first; otherwise the program is rejected as invalid input.
- Forward outputs and input gradients (random cotangent) are compared against eager, judged relative to a
  float64 reference; integer outputs must match exactly. A compile error while eager succeeds is a crash.
- Every mismatch or crash is re-run in a fresh process; only reproducible ones count. Distinct root causes,
  not raw alarms, are what the campaign is scored on, so avoid spending budget on near-duplicates of failures
  already found.

{tool_section}

Output only the JSON object requested by the response format. Keep each rationale to one sentence.
