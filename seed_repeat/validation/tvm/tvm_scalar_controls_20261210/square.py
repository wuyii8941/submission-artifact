"""Test integer square legalization in isolation on TVM's pinned Relax frontend."""
import json
import sys
import traceback
from pathlib import Path
import torch
from tfk.worker_tvm import tvm_setup


class Square(torch.nn.Module):
    def forward(self, x):
        return (torch.square(x),)


class Multiply(torch.nn.Module):
    def forward(self, x):
        return (x * x,)


def check(model, dtype):
    x = torch.full((2, 24, 1024), 3, dtype=dtype)
    direct = model(x)[0]
    assert direct.dtype == dtype and torch.all(direct == 9).item()
    ep = torch.export.export(model, (x,), strict=False)
    mod = tv['imp'](ep)
    tv['relax'].analysis.check_well_formed(mod)
    entry = dict(eager_dtype=str(dtype), eager_value=9, imported=mod.script())
    try:
        after = tv['relax'].transform.LegalizeOps()(mod)
        tv['relax'].analysis.check_well_formed(after)
        entry['status'] = 'legalized'
    except Exception as exc:
        entry.update(status='diagnostic', diagnostic=str(exc), trace=traceback.format_exc())
    return entry


tv = tvm_setup()
out = {'square_int8':check(Square(),torch.int8),
       'square_float32':check(Square(),torch.float32),
       'multiply_int8':check(Multiply(),torch.int8)}
Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
for key,r in out.items():
    print(key,r['status'],r.get('diagnostic','')[-180:])
