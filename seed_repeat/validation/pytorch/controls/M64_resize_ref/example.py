import torch
import torch.nn.functional as F

def scale(t):
    return t * (t.shape[-1] / 3)

def resize(t):
    return F.interpolate(t, size=67, mode="linear", align_corners=False)

torch.manual_seed(0)
x = torch.randn(1, 1, 101, dtype=torch.float64, device="cuda") * 10
from fractions import Fraction
def point(row,j):
    source = Fraction((2*j+1)*101, 2*67)-Fraction(1,2)
    left = max(0,min(100,source.numerator//source.denominator))
    right=min(left+1,100)
    alpha=max(Fraction(0), source-left)
    return float((1-alpha)*Fraction.from_float(row[left])+alpha*Fraction.from_float(row[right]))
row=x.detach().cpu().flatten().tolist()
ref=torch.tensor([point(row,j) for j in range(67)],device='cuda',dtype=torch.float64).view(1,1,67)
for name,fn in [('eager',resize),('static',torch.compile(resize,dynamic=False)),('dynamic',torch.compile(resize,dynamic=True))]:
    y=fn(x)
    print(name, 'max_abs', (ref-y).abs().max().item(), 'n',y.numel())
    try: torch.testing.assert_close(y,ref)
    except AssertionError as exc: print(str(exc))
    else: print('default assert_close: PASS')
