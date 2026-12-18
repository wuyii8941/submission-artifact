# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided

assert_size_stride = torch._C._dynamo.guards.assert_size_stride
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor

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
        assert_size_stride(arg1_1, (), (), 'input')
        u0 = arg1_1.item()
        buf0 = None
        del arg1_1
        if not (u0 >= -1):
            raise RuntimeError('u0 >= -1')
        buf1 = None
        if not (u0 <= 0):
            raise RuntimeError('u0 <= 0')
        buf2 = None
        if not (u0 < 1 and 0 < 2 + u0):
            raise RuntimeError('(u0 < 1) & (0 < u0 + 2)')
        buf3 = None
        u1 = 0 + 1 * (u0 + 1 if u0 < 0 else u0)
        return (reinterpret_tensor(arg0_1, (), (), u1), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((), (), device='cpu', dtype=torch.float32)
    arg1_1 = rand_strided((), (), device='cpu', dtype=torch.int64)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
