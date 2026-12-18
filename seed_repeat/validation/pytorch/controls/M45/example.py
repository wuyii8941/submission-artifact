import torch
def f(x):
    return (2 * x).unfold(0, 2, 1).clone()
x=torch.zeros(3, requires_grad=True)
for fn in (f,torch.compile(f,backend='aot_eager')):
    print(torch.autograd.grad(fn(x),x,torch.tensor([[1.,2.],[3.,4.]]))[0].tolist())
