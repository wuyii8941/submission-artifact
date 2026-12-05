"""WhiteFox corpus -> tfk program contract (fuzzed_program + args).

Sampling rule (fixed in PROTOCOL.md): list every *.py under
WhiteFox/starcoder-generated/torch-inductor-generated, sort by relative path,
random.Random(2026).shuffle, take the first N.  Rank r runs in mode
no_grad_inside + func.train(False) (WhiteFox default oracle) when r is even,
static + func.train(True) (WhiteFox test_ad option) when r is odd.

Input extraction reuses WhiteFox's own CodeParser.split_func_tensor unchanged.
main_eval_v1: converts newly generated programs (--corpus DIR, files <opt>-<j>.py
or <opt>/<file>.py), sorted order, no shuffling/sampling; rank parity rule unchanged.
Usage: python -I wf_convert_new.py --corpus DIR --out tasks.jsonl
"""
import argparse, hashlib, json, random, sys, io, contextlib
from pathlib import Path

WF = Path('/data1/tzh/WhiteFox')
sys.path.insert(0, str(WF / 'torch-exec'))
sys.path.append('/data1/tzh/new_experiments/main_eval_v1/code/wfdeps')  # frozen copy of tfk_v1/baselines_v1/pydeps (2026-11-26)
import torch  # noqa
import template_exec as te  # noqa

te.DEVICE = 'cuda'
PARSER = te.CodeParser(lib_name='torch')


def listing(corpus):
    files = sorted(str(p.relative_to(corpus)) for p in corpus.rglob('*.py'))
    return files, list(files)


def convert(code, rank):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        class_code, inputs, init = PARSER.split_func_tensor(code)
    if not inputs:  # WhiteFox default when no input is found
        inputs = ['input_tensor']
        init += PARSER.input_init_code('input_tensor')
    train = rank % 2 == 1
    params = ', '.join(f'_a{i}' for i in range(len(inputs)))
    src = (PARSER.imports + "\ntorch.manual_seed(420)\n"  # WhiteFox SEED
           + class_code + "\n" + init + "\n"
           + f"func.train({train})\n"
           + f"def fuzzed_program({params}):\n    return func({params})\n\n"
           + "args = tuple(_x.to('cuda') if torch.is_tensor(_x) else _x for _x in [" + ', '.join(inputs) + "])\n")
    return src, ('static' if train else 'no_grad_inside')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--n', type=int, default=10**9)
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=None)
    a = ap.parse_args()
    CORPUS = Path(a.corpus).resolve()
    files, order = listing(CORPUS)
    man = {'corpus': str(CORPUS), 'n_files': len(files),
           'listing_sha256': hashlib.sha256('\n'.join(files).encode()).hexdigest(), 'seed': 2026, 'n': a.n, 'start': a.start, 'end': a.end}
    stats = {'ok': 0, 'convert_failed': 0}
    with open(a.out, 'w') as f:
        for rank, rel in enumerate(order[:a.n]):
            if rank < a.start or (a.end is not None and rank >= a.end):
                continue
            code = (CORPUS / rel).read_text()
            opt = rel.split('/')[-2] if '/' in rel else rel.rsplit('-', 1)[0]
            rec = {'rank': rank, 'file': rel, 'opt': opt, 'step': 'step1',
                   'orig_sha256': hashlib.sha256(code.encode()).hexdigest()}
            try:
                src, mode = convert(code, rank)
                compile(src, rel, 'exec')
                rec.update(source=src, mode=mode, status='ok')
                stats['ok'] += 1
            except Exception as e:
                rec.update(status='convert_failed', error=f'{type(e).__name__}: {e}'[:300],
                           mode='static' if rank % 2 else 'no_grad_inside')
                stats['convert_failed'] += 1
            f.write(json.dumps(rec) + '\n')
    man['stats'] = stats
    Path(a.out + '.manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man))


if __name__ == '__main__':
    main()
