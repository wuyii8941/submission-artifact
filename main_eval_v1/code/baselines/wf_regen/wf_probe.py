"""WhiteFox trigger probe (feedback-loop execution on the target nightly).

Persistent process: one JSON request per stdin line {"id", "code", "opt"}; one JSON reply per line
{"id", "status", "hits", "opts", "triggered", "t"}.  Device fixed per process (--device cpu|cuda).

Per program, as WhiteFox torch-exec (template_exec.py + torch_utils.test_jit_oracle, default oracle):
  WhiteFox CodeParser.split_func_tensor (DEVICE=<device>), torch.manual_seed(420), func.train(False),
  torch.no_grad(): eager call, then torch.compile(func) (inductor) call; trigger log collected
  during compilation (wf_trigger).  Env as run_torch.py: TORCHINDUCTOR_PERMUTE_FUSION=1.
Nightly adaptations (logged in PLAN 偏差记录):
  * CPU probe sets inductor config.freezing=True: on the nightly the mkldnn conv/linear pointwise
    fusions (unary/binary/binary_unary) and fuse_conv_bn only run under freezing (weight prepack
    moved into freezing passes), whereas the WhiteFox-era torch ran them in plain no_grad CPU mode.
  * Compilation is stopped right after the FX passes (GraphLowering.run raises) - the trigger log is
    complete by then, and codegen/run is skipped to save time; the formal execution of every program
    happens separately in the shared tfk worker (oracle, live coverage, K2).
"""
import argparse, io, contextlib, json, os, signal, sys, time

os.environ.setdefault('TORCHINDUCTOR_PERMUTE_FUSION', '1')
os.environ.setdefault('TORCHINDUCTOR_FX_GRAPH_CACHE', '0')
os.environ.setdefault('TORCHINDUCTOR_AUTOGRAD_CACHE', '0')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/data1/tzh/WhiteFox/torch-exec')
sys.path.append('/data1/tzh/new_experiments/main_eval_v1/code/wfdeps')  # frozen copy of tfk_v1/baselines_v1/pydeps (2026-11-26)
import wf_trigger  # noqa
torch = wf_trigger.install()
import template_exec as te  # noqa
from torch._inductor import graph as _ig  # noqa


class _Stop(Exception):
    pass


class _TO(Exception):
    pass


def _stop_run(self, *a, **k):
    raise _Stop('wf_probe: stop after FX passes')


_ig.GraphLowering.run = _stop_run
torch._dynamo.config.suppress_errors = True
PARSER = te.CodeParser(lib_name='torch')


def build(code, device):
    te.DEVICE = device
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        class_code, inputs, init = PARSER.split_func_tensor(code)
    if not inputs:
        inputs = ['input_tensor']
        init += PARSER.input_init_code('input_tensor')
    return (PARSER.imports + "\ntorch.manual_seed(420)\n" + class_code + "\n" + init + "\nfunc.train(False)\n"
            + "args = [(_x.to('%s') if torch.is_tensor(_x) else _x) for _x in [%s]]\n" % (device, ', '.join(inputs)))


def probe(req, device):
    wf_trigger.HITS.clear()
    res = {'id': req['id']}
    t0 = time.time()
    signal.alarm(int(req.get('timeout', 60)))
    try:
        src = build(req['code'], device)
        ns = {}
        torch._dynamo.reset()
        exec(compile(src, '<wf>', 'exec'), ns)
        func, args = ns['func'], ns['args']
        with torch.no_grad():
            try:
                func(*args)
            except Exception as e:
                res['status'] = 'eager_fail'; res['error'] = f'{type(e).__name__}: {e}'[:200]
                raise _Stop()
            try:
                torch.compile(func)(*args)
            except Exception:
                pass
        res.setdefault('status', 'ok')
    except _Stop:
        pass
    except _TO:
        res['status'] = 'timeout'
    except BaseException as e:  # noqa
        if isinstance(e, KeyboardInterrupt):
            raise
        res.setdefault('status', 'build_fail'); res['error'] = f'{type(e).__name__}: {e}'[:200]
    finally:
        signal.alarm(0)
    opts = sorted(wf_trigger.triggered_opts(wf_trigger.HITS))
    res.update(hits=sorted({n for h in wf_trigger.HITS for n in h if wf_trigger.opt_of(n)}), opts=opts,
               triggered=req.get('opt') in opts, t=time.time() - t0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', required=True, choices=['cpu', 'cuda'])
    ap.add_argument('--recycle', type=int, default=200)
    a = ap.parse_args()
    if a.device == 'cpu':
        torch._inductor.config.freezing = True
        torch.set_num_threads(1)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    out = sys.stdout
    sys.stdout = sys.stderr
    out.write(json.dumps({'ready': True, 'device': a.device, 'torch': torch.__version__}) + '\n'); out.flush()
    n = 0
    for line in sys.stdin:
        res = probe(json.loads(line), a.device)
        out.write(json.dumps(res) + '\n'); out.flush()
        n += 1
        if res['status'] == 'timeout' or n >= a.recycle:
            break


if __name__ == '__main__':
    main()
