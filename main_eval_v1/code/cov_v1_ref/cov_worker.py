"""Coverage replay worker: one JSON task per stdin line -> one JSON result line on stdout.
Reuses tfk.worker.run_task unchanged; only the program execution is inside coverage."""
import json, os, signal, sys, time
sys.path.insert(0, '/data1/tzh/new_experiments/tfk_v1/cov_v1/pydeps')
sys.path.insert(1, '/data1/tzh/new_experiments/tfk_v1')
import coverage  # noqa: E402
assert 'pydeps' in coverage.__file__
import torch  # noqa: E402
import torch._inductor.config as icfg  # noqa: E402
icfg.force_disable_caches = True
from tfk import worker, generate, observe  # noqa: E402

TP = os.path.dirname(torch.__file__)
INCLUDE = [os.path.join(TP, d, '*') for d in ('_inductor', '_dynamo', '_functorch', '_decomp', '_refs', '_prims', 'fx')]


class Timeout(BaseException):
    pass


def _alarm(*_):
    raise Timeout('per-program timeout')


def main():
    recycle = int(sys.argv[1]); tlimit = int(sys.argv[2])
    generate.setup(); observe.install()
    signal.signal(signal.SIGALRM, _alarm)
    out = sys.stdout; sys.stdout = sys.stderr
    out.write(json.dumps({'ready': True, 'pid': os.getpid(), 'torch': torch.__version__}) + '\n'); out.flush()
    done = 0
    for line in sys.stdin:
        t = json.loads(line)
        task = {'id': t['id'], 'seed': t['seed'], 'mode': t['mode'], 'params': t['params']}
        src = t['source']
        res = {'arm': t['arm'], 'rank': t['rank'], 'id': t['id']}
        if src is None:  # campaign record lacks source (timeout/gen_failed): regenerate outside coverage
            try:
                pool = t['op_pool']
                generate.TfkTemplate.OPS = {'full': generate.full_op_pool, 'torchfuzz_default': generate.torchfuzz_default_pool}[pool]()
                src, _ = generate.generate(t['seed'], t['params']); res['regenerated'] = True
            except Exception as e:
                res.update(status='gen_failed', error=str(e)[:300], lines={}, arcs={})
                done += 1; res['exit'] = done >= recycle
                out.write(json.dumps(res) + '\n'); out.flush()
                if res['exit']: break
                continue
        task['source'] = src
        torch._dynamo.reset()
        cov = coverage.Coverage(data_file=None, branch=True, include=INCLUDE, config_file=False)
        t0 = time.time(); r = None
        signal.alarm(tlimit)
        cov.start()
        try:
            r = worker.run_task(task)
        except Timeout:
            res['status'] = 'timeout'
        except BaseException as e:
            res['status'] = 'harness_exc'; res['error'] = f'{type(e).__name__}: {e}'[:300]
        finally:
            cov.stop(); signal.alarm(0)
        res['t'] = time.time() - t0
        if r is not None:
            res['status'] = r.get('status'); res['error'] = (r.get('error') or '')[:300]
        d = cov.get_data()
        lines, arcs = {}, {}
        for f in d.measured_files():
            k = os.path.relpath(f, TP)
            lines[k] = sorted(d.lines(f) or [])
            arcs[k] = sorted(d.arcs(f) or [])
        res['lines'] = lines; res['arcs'] = arcs
        done += 1
        err = res.get('error', '') or ''
        fatal = res['status'] in ('candidate_crash', 'timeout', 'harness_exc') or any(
            m in err for m in ('CUDA error', 'illegal memory access', 'INTERNAL ASSERT', 'AcceleratorError', 'cuFFT error', 'CUBLAS_STATUS'))
        res['exit'] = bool(fatal or done >= recycle)
        out.write(json.dumps(res) + '\n'); out.flush()
        if res['exit']:
            break


if __name__ == '__main__':
    main()
