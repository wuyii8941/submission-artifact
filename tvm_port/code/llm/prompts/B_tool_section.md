Generator tool: TorchFuzz (the PyTorch project's own random program generator, used as released).
A request takes:
- count: number of programs (0-100);
- supported_ops: optional list of operator names from the TorchFuzz operator list below to restrict
  generation to (empty = TorchFuzz default operator set);
- max_depth: optional graph depth 1-6 (empty = TorchFuzz default).
Each TorchFuzz program is executed with TorchFuzz's own check (dynamic shapes, fullgraph). For tool batches
you receive aggregate results: status counts and the failure messages observed.

TorchFuzz operator list: {torchfuzz_ops}
