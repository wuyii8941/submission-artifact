Generator tool: TFK (our compiler-guided generator). It composes programs from TorchFuzz operator graphs and
PyTorch's OpInfo operator database, samples concrete conditions (sizes including large and boundary sizes,
rank, layouts such as transposed or stride-0 expanded inputs, value classes, dtypes, execution modes),
reads the kernels Inductor generates for every program, prioritises programs that produced rare kernel
signatures, and learns kernel switch points (sizes where Inductor changes kernel kind) on its own.
A request takes:
- count: number of programs (0-100);
- focus_ops: optional list (up to 12) of regular expressions over OpInfo operator names (e.g. "index_put",
  "fft\\.", "nn.functional.(max|avg)_pool"), and focus_fraction in [0, 0.7]: that share of the batch's
  OpInfo programs is drawn only from matching operators; the rest stays unrestricted;
- mode_weights: optional weights over {static, dynamic, inference, inference_inside, no_grad_inside};
- value_weights: optional weights over {native, integer, near_integer, special};
- size_emphasis: optional, one of "default", "large", "boundary".
For tool batches you receive aggregate results (status counts and failure messages observed) and a kernel
digest: kernel kinds seen and their counts, newly seen fused kernels, the rarest kernel signatures, switch
points found and which were exercised on one side only, and the yield of each operator source.
