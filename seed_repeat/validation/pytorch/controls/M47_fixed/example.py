import torch
x=torch.tensor([[1.,3.]],requires_grad=True)
y=x.var(dim=1,correction=2)
print('eager',y,torch.autograd.grad(y.sum(),x))
print('constant reference',torch.ones(1,2).var(dim=1,correction=2))
