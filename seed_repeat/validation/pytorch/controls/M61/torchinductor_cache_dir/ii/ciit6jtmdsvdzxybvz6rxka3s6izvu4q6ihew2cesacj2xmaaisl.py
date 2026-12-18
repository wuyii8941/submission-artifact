# AOT ID: ['0_backward']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile

assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


cpp_fused_gather_slice_backward_view_0 = async_compile.cpp_pybinding(['const int64_t*', 'const float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const int64_t* in_ptr0,
                       const float* in_ptr1,
                       float* out_ptr0)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(6L); x0+=static_cast<int64_t>(1L))
        {
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(9L); x1+=static_cast<int64_t>(16L))
            {
                {
                    if(C10_LIKELY(x1 >= static_cast<int64_t>(0L) && x1 < static_cast<int64_t>(9L)))
                    {
                        auto tmp0 = at::vec::VectorizedN<int64_t,2>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 9L*x0), static_cast<int64_t>(9L));
                        auto tmp1 =
                        [&]
                        {
                            __at_align__ std::array<int64_t, 16> tmpbuf;
                            tmp0.store(tmpbuf.data(), static_cast<int64_t>(9L));
                            return tmpbuf;
                        }
                        ()
                        ;
                        auto tmp2 =
                        [&]
                        {
                            __at_align__ std::array<int64_t, 16> tmpbuf;
                            #pragma GCC unroll 16
                            for (long x1_inner = 0; x1_inner < static_cast<int64_t>(9L); x1_inner++)
                            {
                                tmpbuf[x1_inner] = static_cast<int64_t>(tmp1[x1_inner]);
                            }
                            return at::vec::VectorizedN<int64_t,2>::loadu(tmpbuf.data(), static_cast<int64_t>(9L));
                        }
                        ()
                        ;
                        TORCH_CHECK((at::vec::VecMask<int64_t,2>::set(at::vec::VecMask<int64_t,2>::from(1), (at::vec::VecMask<int64_t,2>((at::vec::VectorizedN<int64_t,2>(0) <= tmp2) & (tmp2 < at::vec::VectorizedN<int64_t,2>(36L)))), static_cast<int64_t>(9L))).all_masked(), "index out of bounds: 0 <= tmp2 < 36L");
                        auto tmp4 =
                        [&]
                        {
                            __at_align__ std::array<int64_t, 16> tmpbuf;
                            #pragma GCC unroll 16
                            for (long x1_inner = 0; x1_inner < static_cast<int64_t>(9L); x1_inner++)
                            {
                                tmpbuf[x1_inner] = static_cast<int64_t>(36L*x0 + ((static_cast<int64_t>(tmp1[x1_inner]) % static_cast<int64_t>(36L))));
                            }
                            return at::vec::VectorizedN<int64_t,2>::loadu(tmpbuf.data(), static_cast<int64_t>(9L));
                        }
                        ()
                        ;
                        auto tmp5 = static_cast<int64_t>(1);
                        auto tmp6 = at::vec::VectorizedN<int64_t,2>(tmp5);
                        auto tmp7 = at::vec::VecMask<int64_t,2>(tmp4 < tmp6);
                        auto tmp8 = [&]
                        {
                            auto tmp9 = in_ptr1[static_cast<int64_t>(0L)];
                            return tmp9;
                        }
                        ;
                        auto tmp12 =
                        [&]
                        {
                            if (tmp7.all_zero())
                            {
                                return at::vec::Vectorized<float>(static_cast<float>(0.0));
                            }
                            else
                            {
                                auto tmp10 = at::vec::Vectorized<float>(tmp8());
                                auto tmp11 = at::vec::Vectorized<float>(static_cast<float>(0.0));
                                return decltype(tmp10)::blendv(tmp11, tmp10, inductor_vec_mask_cast<float,1>(tmp7));
                            }
                        }
                        ()
                        ;
                        auto tmp13 = static_cast<float>(0.0);
                        auto tmp14 = at::vec::Vectorized<float>(tmp13);
                        auto tmp15 = decltype(tmp12)::blendv(tmp14, tmp12, inductor_vec_mask_cast<float,1>(tmp7));
                        tmp15.store(out_ptr0 + static_cast<int64_t>(x1 + 9L*x0), static_cast<int64_t>(9L));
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
        primals_2, tangents_1 = args
        args.clear()
        assert_size_stride_grouped((primals_2, tangents_1), ((2, 3, 3, 3), (1, )), ((27, 9, 3, 1), (1, )), 'input')
        buf0 = empty_strided_cpu((2, 3, 9), (27, 9, 1), torch.float32)
        cpp_fused_gather_slice_backward_view_0(primals_2, tangents_1, buf0)
        del primals_2
        del tangents_1
        return (reinterpret_tensor(buf0, (2, 3, 3, 3), (27, 9, 3, 1), 0), None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_2 = rand_strided((2, 3, 3, 3), (27, 9, 3, 1), device='cpu', dtype=torch.int64)
    tangents_1 = rand_strided((1, ), (1, ), device='cpu', dtype=torch.float32)
    return [primals_2, tangents_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
