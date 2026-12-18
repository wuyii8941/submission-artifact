# AOT ID: ['0_inference']
import torch
from torch import device, empty_strided
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.async_compile import AsyncCompile

assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


cpp_fused_clone_div_permute_transpose_0 = async_compile.cpp_pybinding(['const float*', 'const float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       const float* in_ptr1,
                       float* out_ptr0,
                       float* out_ptr1)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            #pragma GCC ivdep
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(16L); x1+=static_cast<int64_t>(1L))
            {
                #pragma GCC ivdep
                for(int64_t x2=static_cast<int64_t>(0L); x2<static_cast<int64_t>(4L); x2+=static_cast<int64_t>(1L))
                {
                    for(int64_t x3=static_cast<int64_t>(0L); x3<static_cast<int64_t>(64L); x3+=static_cast<int64_t>(16L))
                    {
                        {
                            if(C10_LIKELY(x3 >= static_cast<int64_t>(0) && x3 < static_cast<int64_t>(64L)))
                            {
                                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x3 + 64L*x1 + 1024L*x2 + 4096L*x0), static_cast<int64_t>(16));
                                auto tmp1 = static_cast<float>(0.03125);
                                auto tmp2 = at::vec::Vectorized<float>(tmp1);
                                auto tmp3 = tmp0 / tmp2;
                                tmp3.store(out_ptr0 + static_cast<int64_t>(x3 + 64L*x2 + 256L*x1 + 4096L*x0));
                            }
                        }
                    }
                }
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(1024L); x1+=static_cast<int64_t>(16L))
            {
                for(int64_t x2=static_cast<int64_t>(0L); x2<static_cast<int64_t>(4L); x2+=static_cast<int64_t>(16L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(1024L) && x2 >= static_cast<int64_t>(0L) && x2 < static_cast<int64_t>(4L)))
                        {
                            alignas(std::max(std::size_t(16), alignof(float))) float tmp0[16*16];
                            transpose_mxn<float,static_cast<int64_t>(4L),static_cast<int64_t>(16),false>(in_ptr1 + static_cast<int64_t>(x1 + 1024L*x2 + 4096L*x0), static_cast<int64_t>(1024L), tmp0, static_cast<int64_t>(4L));
                            for (long x1_inner = 0; x1_inner < static_cast<int64_t>(16); x1_inner++)
                            {
                                auto tmp1 = at::vec::Vectorized<float>::loadu(tmp0 + static_cast<int64_t>(4L*x1_inner), static_cast<int64_t>(4L));
                                tmp1.store(out_ptr1 + static_cast<int64_t>(x2 + 4L*x1 + 4L*x1_inner + 4096L*x0), static_cast<int64_t>(4L));
                            }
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


cpp_fused__softmax__to_copy_clone_permute_view_1 = async_compile.cpp_pybinding(['const float*', 'const at::Half*', 'float*', 'at::Half*', 'at::Half*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       const at::Half* in_ptr1,
                       float* out_ptr0,
                       at::Half* out_ptr1,
                       at::Half* out_ptr2)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
        {
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(4L); x1+=static_cast<int64_t>(16L))
            {
                {
                    if(C10_LIKELY(x1 >= static_cast<int64_t>(0L) && x1 < static_cast<int64_t>(4L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 4L*x0), static_cast<int64_t>(4L));
                        auto tmp1 = in_ptr0[static_cast<int64_t>(4L*x0)];
                        auto tmp2 = in_ptr0[static_cast<int64_t>(1L + 4L*x0)];
                        auto tmp4 = in_ptr0[static_cast<int64_t>(2L + 4L*x0)];
                        auto tmp6 = in_ptr0[static_cast<int64_t>(3L + 4L*x0)];
                        auto tmp3 = max_propagate_nan(tmp1, tmp2);
                        auto tmp5 = max_propagate_nan(tmp3, tmp4);
                        auto tmp7 = max_propagate_nan(tmp5, tmp6);
                        auto tmp8 = at::vec::Vectorized<float>(tmp7);
                        auto tmp9 = tmp0 - tmp8;
                        auto tmp10 = tmp9.exp();
                        tmp10.store(out_ptr0 + static_cast<int64_t>(x1 + 4L*x0), static_cast<int64_t>(4L));
                    }
                }
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(128L); x0+=static_cast<int64_t>(1L))
        {
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(4L); x1+=static_cast<int64_t>(16L))
            {
                {
                    if(C10_LIKELY(x1 >= static_cast<int64_t>(0L) && x1 < static_cast<int64_t>(4L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x1 + 4L*x0), static_cast<int64_t>(4L));
                        auto tmp1 = out_ptr0[static_cast<int64_t>(4L*x0)];
                        auto tmp2 = out_ptr0[static_cast<int64_t>(1L + 4L*x0)];
                        auto tmp4 = out_ptr0[static_cast<int64_t>(2L + 4L*x0)];
                        auto tmp6 = out_ptr0[static_cast<int64_t>(3L + 4L*x0)];
                        auto tmp3 = float(tmp1 + tmp2);
                        auto tmp5 = float(tmp3 + tmp4);
                        auto tmp7 = float(tmp5 + tmp6);
                        auto tmp8 = at::vec::Vectorized<float>(tmp7);
                        auto tmp9 = tmp0 / tmp8;
                        auto tmp10 = at::vec::convert<at::Half>(tmp9);
                        tmp10.store(out_ptr1 + static_cast<int64_t>(x1 + 4L*x0), static_cast<int64_t>(4L));
                    }
                }
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            #pragma GCC ivdep
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(16L); x1+=static_cast<int64_t>(1L))
            {
                #pragma GCC ivdep
                for(int64_t x2=static_cast<int64_t>(0L); x2<static_cast<int64_t>(4L); x2+=static_cast<int64_t>(1L))
                {
                    for(int64_t x3=static_cast<int64_t>(0L); x3<static_cast<int64_t>(16L); x3+=static_cast<int64_t>(16L))
                    {
                        {
                            if(C10_LIKELY(x3 >= static_cast<int64_t>(0) && x3 < static_cast<int64_t>(16L)))
                            {
                                auto tmp0 = at::vec::Vectorized<at::Half>::loadu(in_ptr1 + static_cast<int64_t>(x3 + 16L*x1 + 256L*x2 + 1024L*x0), static_cast<int64_t>(16));
                                tmp0.store(out_ptr2 + static_cast<int64_t>(x3 + 16L*x2 + 64L*x1 + 1024L*x0), static_cast<int64_t>(16));
                            }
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
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        assert_size_stride(arg0_1, (2, 4, 16, 64), (4096, 1024, 64, 1), 'input')
        buf0 = empty_strided_cpu((2, 16, 4, 64), (4096, 256, 64, 1), torch.float32)
        assert_size_stride(arg1_1, (2, 4, 16, 64), (4096, 1024, 64, 1), 'input')
        buf1 = empty_strided_cpu((2, 16, 64, 4), (4096, 256, 4, 1), torch.float32)
        cpp_fused_clone_div_permute_transpose_0(arg0_1, arg1_1, buf0, buf1)
        del arg0_1
        del arg1_1
        buf2 = empty_strided_cpu((32, 4, 4), (16, 4, 1), torch.float32)
        # Topologically Sorted Source Nodes: [q, truediv, matmul, k, transpose], Original ATen: [aten.permute, aten.div, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf0, (32, 4, 64), (256, 64, 1), 0), reinterpret_tensor(buf1, (32, 64, 4), (256, 4, 1), 0), out=buf2)
        del buf0
        del buf1
        buf3 = empty_strided_cpu((2, 16, 4, 4), (256, 16, 4, 1), torch.float32)
        buf4 = empty_strided_cpu((2, 16, 4, 4), (256, 16, 4, 1), torch.float16)
        assert_size_stride(arg2_1, (2, 4, 16, 16), (1024, 256, 16, 1), 'input')
        buf5 = empty_strided_cpu((2, 16, 4, 16), (1024, 64, 16, 1), torch.float16)
        cpp_fused__softmax__to_copy_clone_permute_view_1(buf2, arg2_1, buf3, buf4, buf5)
        del arg2_1
        del buf2
        del buf3
        buf6 = empty_strided_cpu((32, 4, 16), (64, 16, 1), torch.float16)
        # Topologically Sorted Source Nodes: [softmax, w, matmul_1, v], Original ATen: [aten._softmax, aten._to_copy, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.bmm]
        extern_kernels.bmm(reinterpret_tensor(buf4, (32, 4, 4), (16, 4, 1), 0), reinterpret_tensor(buf5, (32, 4, 16), (64, 16, 1), 0), out=buf6)
        return (reinterpret_tensor(buf6, (2, 4, 16, 16), (1024, 16, 64, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 4, 16, 64), (4096, 1024, 64, 1), device='cpu', dtype=torch.float32)
    arg1_1 = rand_strided((2, 4, 16, 64), (4096, 1024, 64, 1), device='cpu', dtype=torch.float32)
    arg2_1 = rand_strided((2, 4, 16, 16), (1024, 256, 16, 1), device='cpu', dtype=torch.float16)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
