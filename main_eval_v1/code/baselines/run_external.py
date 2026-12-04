"""Feed a fixed list of external programs (tasks.jsonl from a baseline converter)
through the unchanged tfk Campaign/worker (same oracle as arms A-D).

Usage: python -I run_external.py --tasks T.jsonl --out DIR --gpus 0,1 --per-gpu 2
       [--start 0 --count N] --seconds 86400
"""
import argparse, json, sys, threading, time
from pathlib import Path

ROOT = Path('/data1/tzh/new_experiments/main_eval_v1/code')
sys.path.insert(0, str(ROOT))
from tfk import campaign  # noqa
import select  # noqa


def _readline_json(p, timeout):
    """Like Campaign._readline, but skips non-JSON stdout noise (e.g. device-side
    assert text printed by CUDA), which otherwise kills the slot thread (deviation D9)."""
    end = time.time() + timeout
    while True:
        r, _, _ = select.select([p.stdout], [], [], max(0.0, end - time.time()))
        if not r:
            return None
        line = p.stdout.readline()
        if not line:
            return None
        try:
            json.loads(line)
            return line
        except ValueError:
            continue


campaign.Campaign._readline = staticmethod(_readline_json)


class ListScheduler:
    def __init__(self, tasks):
        self.tasks, self.i, self.lock = tasks, 0, threading.Lock()
        self.max_programs = 0
        self.pool, self.boundaries, self.switch_catalog, self.hits = [], set(), set(), {}

    def next_task(self):
        with self.lock:
            if self.i >= len(self.tasks):
                return None
            t = self.tasks[self.i]; self.i += 1
            return t

    def finished(self):
        return self.i >= len(self.tasks)

    def observe(self, task, res):
        return {}

    def snapshot(self):
        return {'issued': self.i, 'total': len(self.tasks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpus', required=True, type=lambda s: [int(x) for x in s.split(',')])
    ap.add_argument('--per-gpu', type=int, default=2)
    ap.add_argument('--seconds', type=float, default=86400)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=0)
    ap.add_argument('--python', default='/data1/tzh/conda-envs/main_eval_1125/bin/python')
    ap.add_argument('--task-timeout', type=float, default=180)
    ap.add_argument('--recycle', type=int, default=300)
    ap.add_argument('--cxx', default='/data1/tzh/conda-envs/forkcert/bin/g++')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--cov', action='store_true')
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.tasks)]
    recs = recs[a.start:a.start + a.count] if a.count else recs[a.start:]
    tasks = []
    for r in recs:
        if r.get('status') != 'ok':  # conversion failures are counted as invalid, not executed
            continue
        tasks.append({'id': r['rank'], 'seed': a.seed * 1000000 + r['rank'], 'mode': r['mode'], 'source': r['source'],
                      'baseline': {k: r[k] for k in r if k not in ('source', 'mode', 'status')}})
    arm = {'name': 'external:' + Path(a.tasks).name, 'n_tasks': len(tasks), 'op_pool': 'full'}
    a.max_programs = 0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    a.arm = str(Path(a.out) / 'arm.json')
    Path(a.arm).write_text(json.dumps(arm, indent=1))
    campaign.prepare(a, arm, extra={'tasks_file': str(Path(a.tasks).resolve()), 'start': a.start,
                                    'count': a.count, 'n_tasks': len(tasks)})
    campaign.Campaign(a, arm, scheduler=ListScheduler(tasks)).run()


if __name__ == '__main__':
    main()
