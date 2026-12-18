import torch
def one():
    return torch.fmod(torch.full((1,),3,device='cuda').cummax(0).values,-10)
def direct():
    return torch.fmod(torch.full((1,),3,device='cuda'),-10)
def positive():
    return torch.fmod(torch.full((1,),3,device='cuda').cummax(0).values,10)
for f in (one,direct,positive):
    print(f.__name__,f().tolist(),torch.compile(f)().tolist())
