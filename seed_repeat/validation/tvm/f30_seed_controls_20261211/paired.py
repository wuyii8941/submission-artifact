"""Paired replay of the ordinary masked reduction candidates on each seed."""
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parents[2]
group, index, mode = sys.argv[1:]
out = Path(__file__).resolve().parent
d = here/'analysis'/group

def record(path):
    with path.open() as f:
        rows = [r for line in f if str((r:=json.loads(line)).get('id',r.get('task',{}).get('id'))) == index]
    assert len(rows) == 1
    return rows[0]

raw = record(d/'results/alerts.jsonl')
task = record(d/'tasks.jsonl')['task']
archive = [record(d/f'round{i}.jsonl') for i in (1,2)]
error = raw['error']
assert raw['stage'] == 'tvm_compile' and error.endswith('can only hash CPU tensor')
assert 'VMCodeGen' in raw['traceback'] and 'HashTensor' in raw['traceback']
assert all(r['stage']==raw['stage'] and r['error']==error for r in archive)
assert task['source'] == raw['source'] and task['params']['value_kind'] == 'native'
assert hashlib.sha256(task['source'].encode()).hexdigest() == raw['meta']['source_sha256']
assert raw['meta']['key'] in ('op:masked.sum:', 'op:masked.std:')
assert len(task['source']) < 600 and task['source'].count('_S.op(')==1
sys.path.insert(0,str(here/'runs'/group/'code'))
from tfk import worker_tvm
from tvm.relax.frontend.torch.exported_program_translator import ExportedProgramImporter
convert = ExportedProgramImporter._convert_pytorch_tensor_to_tvm
observed = []
def checked(value):
    observed.append(dict(device=str(value.device), dtype=str(value.dtype), shape=list(value.shape)))
    return convert(value.cpu() if mode=='host_constant' and value.is_cuda else value)
ExportedProgramImporter._convert_pytorch_tensor_to_tvm = staticmethod(checked)
row = worker_tvm.run_task(task)
proof = dict(group=group, case_id=index, correction=mode, observations=observed,
             source_sha256=raw['meta']['source_sha256'], oracle={k:row[k] for k in
             ('status','stage','error','traceback','forward','t_compile','t_total') if k in row})
(out/f'{group}_{index}_{mode}.json').write_text(json.dumps(proof,indent=2)+'\n')
print(mode, row.get('status'), row.get('stage'), str(row.get('error',''))[:220], observed,flush=True)

