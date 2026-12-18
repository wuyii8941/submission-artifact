# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, = args
        args.clear()
        assert_size_stride(arg0_1, (4, 2, 3), (6, 3, 1), 'input')
        # Topologically Sorted Source Nodes: [pow_1], Original ATen: [aten.pow]
        buf0 = torch.ops.aten.pow.Scalar(2, arg0_1)
        assert_tensor_metadata(buf0, (4, 2, 3), (6, 3, 1), torch.int64, 'torch.ops.aten.pow.Scalar')
        # buffer buf0 (op: torch.ops.aten.pow.Scalar) is assumed to be not aligned
        del arg0_1
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((4, 2, 3), (6, 3, 1), device='cpu', dtype=torch.int64)
    return [arg0_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
