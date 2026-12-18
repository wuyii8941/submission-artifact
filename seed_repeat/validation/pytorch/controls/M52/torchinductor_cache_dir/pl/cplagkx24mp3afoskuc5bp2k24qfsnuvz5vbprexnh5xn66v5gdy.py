# AOT ID: ['0_backward']
import torch
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile

assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
async_compile = AsyncCompile()


cpp_fused_add_div_expand_mean_mul_native_group_norm_native_group_norm_backward_sub_view_0 = async_compile.cpp_pybinding(['const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'const float*', 'float*', 'float*', 'float*', 'float*', 'float*', 'float*', 'float*', 'float*'], r'''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void  kernel(const float* in_ptr0,
                       const float* in_ptr1,
                       const float* in_ptr2,
                       const float* in_ptr3,
                       const float* in_ptr4,
                       const float* in_ptr5,
                       const float* in_ptr6,
                       float* out_ptr0,
                       float* out_ptr1,
                       float* out_ptr2,
                       float* out_ptr3,
                       float* out_ptr4,
                       float* out_ptr5,
                       float* out_ptr6,
                       float* out_ptr7)
{
    std::atomic<int> inductor_cpu_integer_div_error{0};
    inductor_cpu_integer_div_error_flag = &inductor_cpu_integer_div_error;
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(12L); x0+=static_cast<int64_t>(1L))
        {
            {
                float tmp_acc0 = 0;
                at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                float tmp_acc1 = 0;
                at::vec::Vectorized<float> tmp_acc1_vec = at::vec::Vectorized<float>(0);
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(15L); x1+=static_cast<int64_t>(16L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0L) && x1 < static_cast<int64_t>(15L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x1 + 15L*x0), static_cast<int64_t>(15L));
                            auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 15L*x0), static_cast<int64_t>(15L));
                            auto tmp2 = tmp0 * tmp1;
                            tmp_acc0_vec = sum_masked_reduce(tmp_acc0_vec, tmp2, static_cast<int64_t>(15L));
                            tmp_acc1_vec = sum_masked_reduce(tmp_acc1_vec, tmp0, static_cast<int64_t>(15L));
                        }
                    }
                }
                tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                out_ptr0[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
                tmp_acc1 = tmp_acc1 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc1_vec);
                out_ptr1[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc1);
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            #pragma GCC ivdep
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(2L); x1+=static_cast<int64_t>(1L))
            {
                {
                    {
                        auto tmp0 = out_ptr1[static_cast<int64_t>(3L*x1 + 6L*x0)];
                        auto tmp1 = in_ptr2[static_cast<int64_t>(3L*x1)];
                        auto tmp3 = out_ptr1[static_cast<int64_t>(1L + 3L*x1 + 6L*x0)];
                        auto tmp4 = in_ptr2[static_cast<int64_t>(1L + 3L*x1)];
                        auto tmp7 = out_ptr1[static_cast<int64_t>(2L + 3L*x1 + 6L*x0)];
                        auto tmp8 = in_ptr2[static_cast<int64_t>(2L + 3L*x1)];
                        auto tmp11 = out_ptr0[static_cast<int64_t>(3L*x1 + 6L*x0)];
                        auto tmp13 = out_ptr0[static_cast<int64_t>(1L + 3L*x1 + 6L*x0)];
                        auto tmp16 = out_ptr0[static_cast<int64_t>(2L + 3L*x1 + 6L*x0)];
                        auto tmp20 = in_ptr3[static_cast<int64_t>(x1 + 2L*x0)];
                        auto tmp25 = in_ptr4[static_cast<int64_t>(x1 + 2L*x0)];
                        auto tmp2 = float(tmp0 * tmp1);
                        auto tmp5 = float(tmp3 * tmp4);
                        auto tmp6 = float(tmp2 + tmp5);
                        auto tmp9 = float(tmp7 * tmp8);
                        auto tmp10 = float(tmp6 + tmp9);
                        auto tmp12 = float(tmp11 * tmp1);
                        auto tmp14 = float(tmp13 * tmp4);
                        auto tmp15 = float(tmp12 + tmp14);
                        auto tmp17 = float(tmp16 * tmp8);
                        auto tmp18 = float(tmp15 + tmp17);
                        auto tmp19 = decltype(tmp18)(-tmp18);
                        auto tmp21 = float(tmp10 * tmp20);
                        auto tmp22 = static_cast<float>(1.0);
                        auto tmp23 = float(tmp22 * tmp21);
                        auto tmp24 = float(tmp19 + tmp23);
                        auto tmp26 = float(tmp24 * tmp25);
                        auto tmp27 = float(tmp26 * tmp25);
                        auto tmp28 = float(tmp27 * tmp25);
                        auto tmp29 = static_cast<float>(0.022222222222222223);
                        auto tmp30 = float(tmp28 * tmp29);
                        out_ptr2[static_cast<int64_t>(x1 + 2L*x0)] = tmp10;
                        out_ptr3[static_cast<int64_t>(x1 + 2L*x0)] = tmp30;
                    }
                }
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(3L); x1+=static_cast<int64_t>(16L))
            {
                {
                    if(C10_LIKELY(x1 >= static_cast<int64_t>(0L) && x1 < static_cast<int64_t>(3L)))
                    {
                        auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(x1 + 3L*x0), static_cast<int64_t>(3L));
                        auto tmp1 = at::vec::Vectorized<float>::loadu(out_ptr1 + static_cast<int64_t>(x1 + 3L*x0), static_cast<int64_t>(3L));
                        auto tmp2 = in_ptr3[static_cast<int64_t>(x0)];
                        auto tmp6 = in_ptr4[static_cast<int64_t>(x0)];
                        auto tmp9 = at::vec::Vectorized<float>::loadu(out_ptr0 + static_cast<int64_t>(6L + x1 + 3L*x0), static_cast<int64_t>(3L));
                        auto tmp10 = at::vec::Vectorized<float>::loadu(out_ptr1 + static_cast<int64_t>(6L + x1 + 3L*x0), static_cast<int64_t>(3L));
                        auto tmp11 = in_ptr3[static_cast<int64_t>(2L + x0)];
                        auto tmp15 = in_ptr4[static_cast<int64_t>(2L + x0)];
                        auto tmp3 = at::vec::Vectorized<float>(tmp2);
                        auto tmp4 = tmp1 * tmp3;
                        auto tmp5 = tmp0 - tmp4;
                        auto tmp7 = at::vec::Vectorized<float>(tmp6);
                        auto tmp8 = tmp5 * tmp7;
                        auto tmp12 = at::vec::Vectorized<float>(tmp11);
                        auto tmp13 = tmp10 * tmp12;
                        auto tmp14 = tmp9 - tmp13;
                        auto tmp16 = at::vec::Vectorized<float>(tmp15);
                        auto tmp17 = tmp14 * tmp16;
                        auto tmp18 = tmp8 + tmp17;
                        tmp18.store(out_ptr4 + static_cast<int64_t>(x1 + 3L*x0), static_cast<int64_t>(3L));
                    }
                }
            }
        }
    }
    {
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(6L); x0+=static_cast<int64_t>(16L))
        {
            {
                if(C10_LIKELY(x0 >= static_cast<int64_t>(0L) && x0 < static_cast<int64_t>(6L)))
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr1 + static_cast<int64_t>(x0), static_cast<int64_t>(6L));
                    auto tmp1 = at::vec::Vectorized<float>::loadu(out_ptr1 + static_cast<int64_t>(6L + x0), static_cast<int64_t>(6L));
                    auto tmp2 = tmp0 + tmp1;
                    tmp2.store(out_ptr5 + static_cast<int64_t>(x0), static_cast<int64_t>(6L));
                }
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(4L); x0+=static_cast<int64_t>(1L))
        {
            {
                float tmp_acc0 = 0;
                at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(45L); x1+=static_cast<int64_t>(16L))
                {
                    {
                        if(C10_LIKELY(x1 >= static_cast<int64_t>(0) && x1 < static_cast<int64_t>(32L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 45L*x0), static_cast<int64_t>(16));
                            tmp_acc0_vec = tmp_acc0_vec + tmp0;
                        }
                        if(C10_UNLIKELY(x1 >= static_cast<int64_t>(32L) && x1 < static_cast<int64_t>(45L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x1 + 45L*x0), static_cast<int64_t>(13L));
                            tmp_acc0_vec = sum_masked_reduce(tmp_acc0_vec, tmp0, static_cast<int64_t>(13L));
                        }
                    }
                }
                tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec);
                out_ptr6[static_cast<int64_t>(x0)] = static_cast<float>(tmp_acc0);
            }
        }
    }
    {
        #pragma GCC ivdep
        for(int64_t x0=static_cast<int64_t>(0L); x0<static_cast<int64_t>(2L); x0+=static_cast<int64_t>(1L))
        {
            #pragma GCC ivdep
            for(int64_t x1=static_cast<int64_t>(0L); x1<static_cast<int64_t>(6L); x1+=static_cast<int64_t>(1L))
            {
                for(int64_t x2=static_cast<int64_t>(0L); x2<static_cast<int64_t>(15L); x2+=static_cast<int64_t>(16L))
                {
                    {
                        if(C10_LIKELY(x2 >= static_cast<int64_t>(0L) && x2 < static_cast<int64_t>(15L)))
                        {
                            auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x2 + 15L*x1 + 90L*x0), static_cast<int64_t>(15L));
                            auto tmp1 = in_ptr4[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp2 = in_ptr2[static_cast<int64_t>(x1)];
                            auto tmp6 = at::vec::Vectorized<float>::loadu(in_ptr1 + static_cast<int64_t>(x2 + 15L*x1 + 90L*x0), static_cast<int64_t>(15L));
                            auto tmp7 = out_ptr3[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp12 = in_ptr3[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp14 = out_ptr2[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp25 = in_ptr5[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp29 = out_ptr6[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp36 = in_ptr6[static_cast<int64_t>(2L*x0 + (c10::div_floor_integer(static_cast<int64_t>(x1), static_cast<int64_t>(3L))))];
                            auto tmp3 = float(tmp1 * tmp2);
                            auto tmp4 = at::vec::Vectorized<float>(tmp3);
                            auto tmp5 = tmp0 * tmp4;
                            auto tmp8 = at::vec::Vectorized<float>(tmp7);
                            auto tmp9 = tmp6 * tmp8;
                            auto tmp10 = tmp5 + tmp9;
                            auto tmp11 = decltype(tmp7)(-tmp7);
                            auto tmp13 = float(tmp11 * tmp12);
                            auto tmp15 = float(tmp14 * tmp1);
                            auto tmp16 = static_cast<float>(0.022222222222222223);
                            auto tmp17 = float(tmp15 * tmp16);
                            auto tmp18 = float(tmp13 - tmp17);
                            auto tmp19 = at::vec::Vectorized<float>(tmp18);
                            auto tmp20 = tmp10 + tmp19;
                            auto tmp21 = static_cast<float>(-0.5);
                            auto tmp22 = float(tmp1 * tmp21);
                            auto tmp23 = float(tmp22 * tmp1);
                            auto tmp24 = float(tmp23 * tmp1);
                            auto tmp26 = float(tmp24 * tmp25);
                            auto tmp27 = static_cast<float>(0.044444444444444446);
                            auto tmp28 = float(tmp26 * tmp27);
                            auto tmp30 = static_cast<float>(45.0);
                            auto tmp31 = tmp29 / tmp30;
                            auto tmp32 = at::vec::Vectorized<float>(tmp31);
                            auto tmp33 = tmp6 - tmp32;
                            auto tmp34 = at::vec::Vectorized<float>(tmp28);
                            auto tmp35 = tmp34 * tmp33;
                            auto tmp37 = tmp36 / tmp30;
                            auto tmp38 = at::vec::Vectorized<float>(tmp37);
                            auto tmp39 = tmp35 + tmp38;
                            auto tmp40 = tmp20 + tmp39;
                            tmp40.store(out_ptr7 + static_cast<int64_t>(x2 + 15L*x1 + 90L*x0), static_cast<int64_t>(15L));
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
        primals_1, primals_2, squeeze, squeeze_1, tangents_1, tangents_2, tangents_3 = args
        args.clear()
        assert_size_stride_grouped((tangents_1, primals_1), ((2, 6, 5, 3), (2, 6, 5, 3)), ((90, 15, 3, 1), (90, 15, 3, 1)), 'input')
        buf0 = empty_strided_cpu((2, 6), (6, 1), torch.float32)
        buf1 = empty_strided_cpu((2, 6), (6, 1), torch.float32)
        assert_size_stride_grouped((primals_2, squeeze, squeeze_1), ((6, ), (2, 2), (2, 2)), ((1, ), (2, 1), (2, 1)), 'input')
        buf2 = empty_strided_cpu((2, 2), (2, 1), torch.float32)
        buf3 = empty_strided_cpu((2, 2), (2, 1), torch.float32)
        buf4 = empty_strided_cpu((2, 3), (3, 1), torch.float32)
        buf5 = empty_strided_cpu((6, ), (1, ), torch.float32)
        buf6 = empty_strided_cpu((2, 2, 1), (2, 1, 4), torch.float32)
        assert_size_stride_grouped((tangents_3, tangents_2), ((2, 2), (2, 2)), ((2, 1), (2, 1)), 'input')
        buf7 = empty_strided_cpu((2, 6, 5, 3), (90, 15, 3, 1), torch.float32)
        cpp_fused_add_div_expand_mean_mul_native_group_norm_native_group_norm_backward_sub_view_0(tangents_1, primals_1, primals_2, squeeze, squeeze_1, tangents_3, tangents_2, buf0, buf1, buf2, buf3, buf4, buf5, buf6, buf7)
        del buf0
        del buf1
        del buf2
        del buf3
        del buf6
        del primals_1
        del primals_2
        del squeeze
        del squeeze_1
        del tangents_1
        del tangents_2
        del tangents_3
        return (buf7, reinterpret_tensor(buf4, (6, ), (1, ), 0), buf5, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 6, 5, 3), (90, 15, 3, 1), device='cpu', dtype=torch.float32)
    primals_2 = rand_strided((6, ), (1, ), device='cpu', dtype=torch.float32)
    squeeze = rand_strided((2, 2), (2, 1), device='cpu', dtype=torch.float32)
    squeeze_1 = rand_strided((2, 2), (2, 1), device='cpu', dtype=torch.float32)
    tangents_1 = rand_strided((2, 6, 5, 3), (90, 15, 3, 1), device='cpu', dtype=torch.float32)
    tangents_2 = rand_strided((2, 2), (2, 1), device='cpu', dtype=torch.float32)
    tangents_3 = rand_strided((2, 2), (2, 1), device='cpu', dtype=torch.float32)
    return [primals_1, primals_2, squeeze, squeeze_1, tangents_1, tangents_2, tangents_3]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cpu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
