# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((10, ), (1, 10)), ((1, ), (10, 1)), 'input')
        # Topologically Sorted Source Nodes: [masked_select], Original ATen: [aten.masked_select]
        buf0 = torch.ops.aten.masked_select.default(arg0_1, arg1_1)
        u0 = buf0.size(0)
        assert_tensor_metadata(buf0, (u0, ), (1, ), torch.float32, 'torch.ops.aten.masked_select.default')
        # buffer buf0 (op: torch.ops.aten.masked_select.default) is assumed to be not aligned
        del arg0_1
        del arg1_1
        if not (u0 >= 0):
            raise RuntimeError('u0 >= 0')
        buf1 = None
        if not (u0 <= 10):
            raise RuntimeError('u0 <= 10')
        buf2 = None
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((10, ), (1, ), device='cpu', dtype=torch.float32)
    arg1_1 = rand_strided((1, 10), (10, 1), device='cpu', dtype=torch.bool)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
