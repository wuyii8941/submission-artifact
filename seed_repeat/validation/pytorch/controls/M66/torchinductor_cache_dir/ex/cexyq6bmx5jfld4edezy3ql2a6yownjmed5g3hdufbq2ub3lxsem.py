# AOT ID: ['0_forward']
import torch
from torch import device, empty_strided
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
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
        primals_1, primals_2 = args
        args.clear()
        assert_size_stride_grouped((primals_1, primals_2), ((2, 3, 3), (2, 3, 3)), ((9, 3, 1), (9, 3, 1)), 'input')
        # Topologically Sorted Source Nodes: [linalg_solve_triangular], Original ATen: [aten.linalg_solve_triangular]
        buf0 = torch.ops.aten.linalg_solve_triangular.default(primals_1, primals_2, upper=False)
        assert_tensor_metadata(buf0, (2, 3, 3), (9, 1, 3), torch.float32, 'torch.ops.aten.linalg_solve_triangular.default')
        # buffer buf0 (op: torch.ops.aten.linalg_solve_triangular.default) is assumed to be not aligned
        del primals_2
        return (buf0, reinterpret_tensor(primals_1, (2, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf0, (2, 3, 3), (9, 3, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 3, 3), (9, 3, 1), device='cpu', dtype=torch.float32)
    primals_2 = rand_strided((2, 3, 3), (9, 3, 1), device='cpu', dtype=torch.float32)
    return [primals_1, primals_2]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
