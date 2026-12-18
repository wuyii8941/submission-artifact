# AOT ID: ['0_backward']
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
        tangents_1, = args
        args.clear()
        assert_size_stride(tangents_1, (5, 5), (5, 1), 'input')
        # Topologically Sorted Source Nodes: [mul_1], Original ATen: [aten.mul]
        buf0 = torch.ops.aten.mul.Scalar(tangents_1, 0.4)
        assert_tensor_metadata(buf0, (5, 5), (5, 1), torch.complex64, 'torch.ops.aten.mul.Scalar')
        # buffer buf0 (op: torch.ops.aten.mul.Scalar) is assumed to be not aligned
        # Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
        buf2 = torch.ops.aten.sum.dim_IntList(buf0, [0], True)
        assert_tensor_metadata(buf2, (1, 5), (5, 1), torch.complex64, 'torch.ops.aten.sum.dim_IntList')
        # buffer buf2 (op: torch.ops.aten.sum.dim_IntList) is assumed to be not aligned
        del buf0
        # Topologically Sorted Source Nodes: [view_6], Original ATen: [aten.view]
        buf3 = torch.ops.aten.reshape.default(buf2, [5])
        assert_tensor_metadata(buf3, (5, ), (1, ), torch.complex64, 'torch.ops.aten.reshape.default')
        # buffer buf3 (op: torch.ops.aten.reshape.default) is assumed to be not aligned
        # Topologically Sorted Source Nodes: [mul_2], Original ATen: [aten.mul]
        buf1 = torch.ops.aten.mul.Scalar(tangents_1, 0.6)
        assert_tensor_metadata(buf1, (5, 5), (5, 1), torch.complex64, 'torch.ops.aten.mul.Scalar')
        # buffer buf1 (op: torch.ops.aten.mul.Scalar) is assumed to be not aligned
        del tangents_1
        return (buf1, buf3, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    tangents_1 = rand_strided((5, 5), (5, 1), device='cpu', dtype=torch.complex64)
    return [tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
