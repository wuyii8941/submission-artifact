"""OATest-Inductor (our port): generator-side differential oracle, port of OATest ORT/test_ort.py.
Persistent worker: reads JSON lines {"id", "source"} on stdin, writes {"id", "ok", "err"} on stdout.
Verdict: eager (no optimisation, analogue of ORT_DISABLE_ALL) vs torch.compile (Inductor default,
analogue of opt_level=99); np.testing.assert_allclose(atol=1e-3, rtol=1e-3); on "Mismatched elements"
the eager run is repeated and the failure is dropped if eager itself is non-deterministic.
Skip rules of run_fuzz_ort.single_task (NOT_IMPLEMENTED etc.) are mapped to eager failures (= invalid seed).
"""
import json, sys, traceback
import numpy as np
import torch


def to_np(x):
    if isinstance(x, torch.Tensor):
        x = x.detach()
        if x.is_complex():
            return torch.view_as_real(x.resolve_conj()).cpu().numpy()
        if x.dtype in (torch.bfloat16, torch.float16):
            x = x.float()
        return x.cpu().numpy()
    return np.asarray(x)


def flat(o):
    if isinstance(o, (list, tuple)):
        r = []
        for x in o:
            r += flat(x)
        return r
    return [o]


def check(source):
    ns = {}
    exec(compile(source, '<oat>', 'exec'), ns)
    fn, args = ns['fuzzed_program'], ns['args']
    torch._dynamo.reset()
    try:
        with torch.no_grad():
            r1 = [to_np(x) for x in flat(fn(*args))]
    except Exception as e:
        return False, 'EAGER ' + f'{type(e).__name__}: {e}'[:300]
    try:
        cf = torch.compile(fn)
        with torch.no_grad():
            r2 = [to_np(x) for x in flat(cf(*args))]
    except Exception as e:
        return False, 'COMPILED ' + f'{type(e).__name__}: {e}'[:300]
    try:
        for a, b in zip(r1, r2):
            np.testing.assert_allclose(a, b, atol=1e-3, rtol=1e-3)
    except Exception as e:
        if 'Mismatched elements' in str(e):
            with torch.no_grad():
                r3 = [to_np(x) for x in flat(fn(*args))]
            for a, b in zip(r1, r3):
                if not np.allclose(a, b, atol=1e-3, rtol=1e-3, equal_nan=True):
                    return True, 'random'  # randomness: not a bug (artifact passes it)
        return False, 'MISMATCH ' + str(e)[:300]
    return True, ''


def main():
    for line in sys.stdin:
        req = json.loads(line)
        try:
            ok, err = check(req['source'])
        except Exception as e:
            ok, err = False, 'HARNESS ' + f'{type(e).__name__}: {e}'[:300]
        sys.stdout.write(json.dumps({'id': req['id'], 'ok': ok, 'err': err}) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
