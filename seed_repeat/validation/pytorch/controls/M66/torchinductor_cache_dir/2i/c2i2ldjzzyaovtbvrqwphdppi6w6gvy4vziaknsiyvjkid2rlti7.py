# AOT ID: ['0_backward']
import torch
from torch import device, empty_strided
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.runtime_utils import assert_tensor_metadata

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
async_compile = AsyncCompile()


cpp_fused_neg_tril_0 = async_compile.cpp_pybinding(['float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(float* in_out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            #pragma GCC ivdep
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(3L); x1+=static_cast<int64_t>(1L))
            {
                #pragma GCC ivdep
                for(int64_t x2=static_cast<int64_t>(0L); x2<static_cast<int64_t>(3L); x2+=static_cast<int64_t>(1L))
                {
                    {
                        {
                            auto tmp4 = in_out_ptr0[static_cast<int64_t>(x2 + 3L*x1 + 9L*x0)];
                            auto tmp0 = x2 + ((-1L)*x1);
                            auto tmp1 = c10::convert<int64_t>(tmp0);
                            auto tmp2 = static_cast<int64_t>(0);
                            auto tmp3 = tmp1 <= tmp2;
                            auto tmp5 = decltype(tmp4)(-tmp4);
                            auto tmp6 = static_cast<float>(0.0);
                            auto tmp7 = tmp3 ? tmp5 : tmp6;
                            in_out_ptr0[static_cast<int64_t>(x2 + 3L*x1 + 9L*x0)] = tmp7;
                        }
                    }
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
        permute, expand_1, tangents_1 = args
        args.clear()
        assert_size_stride_grouped((permute, tangents_1), ((2, 3, 3), (2, 3, 3)), ((9, 1, 3), (9, 1, 3)), 'input')
        # Topologically Sorted Source Nodes: [linalg_solve_triangular_1], Original ATen: [aten.linalg_solve_triangular]
        buf0 = torch.ops.aten.linalg_solve_triangular.default(permute, tangents_1, upper=True)
        assert_tensor_metadata(buf0, (2, 3, 3), (9, 1, 3), torch.float32, 'torch.ops.aten.linalg_solve_triangular.default')
        # buffer buf0 (op: torch.ops.aten.linalg_solve_triangular.default) is assumed to be not aligned
        del permute
        del tangents_1
        assert_size_stride(expand_1, (2, 3, 3), (9, 3, 1), 'input')
        buf1 = empty_strided_cpu((2, 3, 3), (9, 3, 1), torch.float32)
        # Topologically Sorted Source Nodes: [bmm], Original ATen: [aten.bmm]
        extern_kernels.bmm(buf0, expand_1, out=buf1)
        del expand_1
        buf2 = buf1; del buf1  # reuse
        cpp_fused_neg_tril_0(buf2)
        return (buf2, buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    permute = rand_strided((2, 3, 3), (9, 1, 3), device='cpu', dtype=torch.float32)
    expand_1 = rand_strided((2, 3, 3), (9, 3, 1), device='cpu', dtype=torch.float32)
    tangents_1 = rand_strided((2, 3, 3), (9, 1, 3), device='cpu', dtype=torch.float32)
    return [permute, expand_1, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
