# Wrong gradient when a compiled function returns an overlapping view of an intermediate tensor
# (unfold with step < size, or as_strided with overlapping elements). Also with backend="aot_eager".
# The grad_output for the overlapping positions is not summed: the result depends on which overlapping
# element is written last (it changes with the memory layout of grad_output).
# Fails: CPU and CUDA, aot_eager and inductor. Passes: returning .clone() of the view; non-overlapping windows;
# the same view taken directly of the input (no intermediate).
import torch

def f(x):
    return (x * 2).unfold(0, 2, 1)   # rows [y0, y1], [y1, y2], [y2, y3] with y = 2 * x

def g(x):
    return torch.as_strided(x * 2, (2, 2), (1, 1))   # rows [y0, y1], [y1, y2]

for fn, go in [(f, torch.tensor([[1., 10.], [100., 1000.], [10000., 100000.]])), (g, torch.tensor([[1., 10.], [100., 1000.]]))]:
    x = torch.zeros(4, requires_grad=True)
    g_eager, = torch.autograd.grad(fn(x), x, go)
    for backend in ["aot_eager", "inductor"]:
        torch._dynamo.reset()
        g_comp, = torch.autograd.grad(torch.compile(fn, backend=backend)(x), x, go)
        print(f"{fn.__name__}: eager grad {g_eager.tolist()}  compiled ({backend}) grad {g_comp.tolist()}")
