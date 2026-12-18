"""CPU control for the tensor exponent in supplemental TVM DeepOpFuzz case 64."""
import json
import sys
import traceback
from pathlib import Path

import torch
from tfk.worker_tvm import tvm_setup


class Power(torch.nn.Module):
    def forward(self, base, exponent):
        return (torch.pow(base, torch.abs(exponent)),)


def measure(dtype, shape, base, exponent):
    inputs = (torch.full(shape, base, dtype=dtype), torch.full(shape, exponent, dtype=dtype))
    model = Power()
    eager = model(*inputs)[0]
    program = torch.export.export(model, inputs, strict=False)
    mod = tv['imp'](program)
    tv['relax'].analysis.check_well_formed(mod)
    result = dict(input_dtype=str(dtype), shape=shape, eager_dtype=str(eager.dtype),
                  eager_value=eager.flatten()[0].item(), imported=mod.script())
    try:
        legalized = tv['relax'].transform.LegalizeOps()(mod)
        tv['relax'].analysis.check_well_formed(legalized)
        result['outcome'] = 'legalized'
    except Exception as exc:
        result.update(outcome='diagnostic', message=str(exc), traceback=traceback.format_exc())
    return result


tv = tvm_setup()
# The source case computes square(3) and constructs a tensor exponent of 42.
out = {'original_operands':measure(torch.int8, (2,24,1024), 9, 42),
       'one_integer':measure(torch.int8,(1,),3,2),
       'one_float':measure(torch.float32,(1,),3,2)}
Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
for key,v in out.items():
    print(key,v['outcome'],v.get('message','')[-180:])
