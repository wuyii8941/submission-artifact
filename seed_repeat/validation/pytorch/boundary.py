"""Targeted checks for claims that the original minimal examples do not decide."""
from concurrent.futures import ThreadPoolExecutor

from controls import latest, one, root


src = lambda i: (root / "runs/1130" / f"M{i}/example.py").read_text()
scale = src(64).split("for fn in (scale, resize):")[0]
jobs = {
    "M56_public": src(56).replace("torch.add(s, torch.matmul(a, b))","torch.matmul(a, b) + s"),
    "M57_public": src(57).replace("torch.add(-5, torch.mul(torch.div(a, b), c))","torch.add(torch.mul(torch.div(a, b), c), -5)"),
    "M52_eager_grad": src(52).replace("torch.compile(fn, dynamic=True, fullgraph=True)(x, w, b)", "fn(x,w,b)").replace('print("compiled backward ok:", x.grad.shape)', 'print("eager finite grads", [bool(g.grad.isfinite().all()) for g in (x,w,b)])'),
    "M47_fixed": """import torch
x=torch.tensor([[1.,3.]],requires_grad=True)
y=x.var(dim=1,correction=2)
print('eager',y,torch.autograd.grad(y.sum(),x))
print('constant reference',torch.ones(1,2).var(dim=1,correction=2))
""",
    "M67_backend_eager": src(67).replace("torch.compile(fn, fullgraph=True)","torch.compile(fn, backend='eager', fullgraph=True)"),
    "M64_resize_ref": scale + """from fractions import Fraction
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
""",
}
if __name__ == "__main__":
    items=list(jobs.items())
    def worker(i):
        for tag, code in items[i::3]: one((tag,code,latest), 8+i)
    with ThreadPoolExecutor(3) as pool: list(pool.map(worker, range(3)))
