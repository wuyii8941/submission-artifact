import torch
from fractions import Fraction
def scale(t): return t * (t.shape[-1] / 3)
x = torch.ones(101,device='cuda',dtype=torch.float64)
ref=float(Fraction(101,3))
for label, f in [('eager',scale),('static',torch.compile(scale,dynamic=False)),('dynamic',torch.compile(scale,dynamic=True))]:
    y=f(x)
    print(label,y[0].item(),torch.isclose(y,torch.full_like(y,ref)).all().item())
    try: torch.testing.assert_close(y,torch.full_like(y,ref))
    except AssertionError: print('torch.testing.assert_close default: FAIL')
    else: print('torch.testing.assert_close default: PASS')
