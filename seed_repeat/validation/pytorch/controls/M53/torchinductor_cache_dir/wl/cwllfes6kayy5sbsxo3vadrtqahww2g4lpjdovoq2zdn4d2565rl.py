# AOT ID: ['0_forward']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


cpp_fused_lerp_0 = async_compile.cpp_pybinding(['const float*', 'const float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       const float* in_ptr1,
                       float* out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(50L); x0+=static_cast<int64_t>(16L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0) && x0 < static_cast<int64_t>(48L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(16));
                    auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(16));
                    auto tmp2 = tmp0 + tmp1;
                    tmp2.store(out_ptr0 + static_cast<int64_t>(x0));
                }
                if(C10_UNLIKELY(x0 >= static_cast<int64_t>(48L) && x0 < static_cast<int64_t>(50L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                    auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                    auto tmp2 = tmp0 + tmp1;
                    tmp2.store(out_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(2L));
                }
            }
        }
    }
    inductor_cpu_integer_div_error_flag = nullptr;
    inductor_cpu_throw_if_integer_div_error(inductor_cpu_integer_div_error);
}
''')


async_compile.wait(globals())
del async_compile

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
        assert_size_stride_grouped((primals_2, primals_1), ((5, ), (5, 5)), ((1, ), (5, 1)), 'input')
        # Topologically Sorted Source Nodes: [lerp], Original ATen: [aten.lerp]
        buf0 = torch.ops.aten.sub.Tensor(primals_2, primals_1)
        assert_tensor_metadata(buf0, (5, 5), (5, 1), torch.complex64, 'torch.ops.aten.sub.Tensor')
        # buffer buf0 (op: torch.ops.aten.sub.Tensor) is assumed to be not aligned
        del primals_2
        # Topologically Sorted Source Nodes: [lerp], Original ATen: [aten.lerp]
        buf1 = torch.ops.aten.mul.Tensor(buf0, 0.4)
        assert_tensor_metadata(buf1, (5, 5), (5, 1), torch.complex64, 'torch.ops.aten.mul.Tensor')
        # buffer buf1 (op: torch.ops.aten.mul.Tensor) is assumed to be not aligned
        del buf0
        # Topologically Sorted Source Nodes: [lerp], Original ATen: [aten.lerp]
        buf2 = torch.ops.aten.view.dtype(primals_1, torch.float32)
        assert_tensor_metadata(buf2, (5, 10), (10, 1), torch.float32, 'torch.ops.aten.view.dtype')
        # buffer buf2 (op: torch.ops.aten.view.dtype) is assumed to be not aligned
        # Topologically Sorted Source Nodes: [lerp], Original ATen: [aten.lerp]
        buf3 = torch.ops.aten.view.dtype(buf1, torch.float32)
        assert_tensor_metadata(buf3, (5, 10), (10, 1), torch.float32, 'torch.ops.aten.view.dtype')
        # buffer buf3 (op: torch.ops.aten.view.dtype) is assumed to be not aligned
        buf4 = empty_strided_cpu((5, 5, 2), (10, 2, 1), torch.float32)
        cpp_fused_lerp_0(buf2, buf3, buf4)
        del buf1
        del buf2
        del buf3
        del primals_1
        # Topologically Sorted Source Nodes: [lerp], Original ATen: [aten.lerp]
        buf5 = torch.ops.aten.view.dtype(reinterpret_tensor(buf4, (5, 10), (10, 1), 0), torch.complex64)
        assert_tensor_metadata(buf5, (5, 5), (5, 1), torch.complex64, 'torch.ops.aten.view.dtype')
        assert_alignment(buf5, 16, 'torch.ops.aten.view.dtype')
        return (buf5, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((5, 5), (5, 1), device='cpu', dtype=torch.complex64)
    primals_2 = rand_strided((5, ), (1, ), device='cpu', dtype=torch.complex64)
    return [primals_1, primals_2]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
