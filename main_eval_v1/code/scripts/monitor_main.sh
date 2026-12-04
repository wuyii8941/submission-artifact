#!/bin/bash
# main_eval_v1 hourly monitor (read-only; never kills or restarts anything). Appends to RUNS/monitor.log:
# per run: alive/exit (real PID from <job>.pid), results lines (executed programs), status counts of the
# last heartbeat, minutes since last result/heartbeat (stall flag > 60 min), OAT/WF generation progress,
# LLM turns/cost/outages (outages.jsonl); plus launch_all state, GPU memory/util/processes, disk usage.
# Start (after launch_all.sh), detached:
#   setsid nohup bash /data1/tzh/new_experiments/main_eval_v1/code/scripts/monitor_main.sh > /dev/null 2>&1 < /dev/null &
# Usage: monitor_main.sh [RUNS_DIR] [INTERVAL_S]   (defaults: main_eval_v1/runs, 3600)
set -u
R=${1:-/data1/tzh/new_experiments/main_eval_v1/runs}
IV=${2:-3600}
export TMPDIR=/data1/tzh/tmp
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
LOG=$R/monitor.log
echo $$ > $R/monitor.pid
snap() {
  echo "===== $(date '+%F %T') ====="
  if kill -0 "$(cat $R/launch_all.pid 2>/dev/null)" 2>/dev/null; then echo "launch_all: running"; else echo "launch_all: NOT running"; fi
  grep -E 'START|DONE|SKIP|PHASE|ALL_DONE' $R/launch_all.log 2>/dev/null | tail -3 | sed 's/::.*//'
  $P -I - "$R" <<'PY'
import json, os, sys, time, glob
from pathlib import Path
R = Path(sys.argv[1]); now = time.time()
def nlines(fs):
    n = 0
    for f in fs:
        with open(f, 'rb') as h:
            n += sum(1 for _ in h)
    return n
def tail_json(f):
    try:
        with open(f, 'rb') as h:
            h.seek(0, 2); h.seek(max(0, h.tell() - 65536)); ls = h.read().splitlines()
        return json.loads(ls[-1]) if ls else None
    except Exception:
        return None
tot_cost = 0.0
jobs = sorted({p.stem for p in R.glob('*.pid')} | {p.name for p in R.glob('*_s20*') if p.is_dir()}
              - {'launch_all', 'monitor'})
for job in jobs:
    d = R / job
    pid = R / (job + '.pid')
    if not pid.exists() and job.startswith('WF_s'):
        pid = R / 'WF_regen.pid'   # WF exec runs are children of job_wf_regen.sh
    try:
        alive = os.path.exists(f'/proc/{int(pid.read_text().strip())}')
    except Exception:
        alive = False
    parts = [f'{job:10s}', 'RUN ' if alive else 'EXIT']
    if job == 'WF_regen':
        for st in sorted(d.glob('gen/seed*/state.json')):
            try:
                s = json.loads(st.read_text()); parts.append(f"{st.parent.name}: step {s.get('step')} gen {s.get('generated')}")
            except Exception:
                parts.append(f'{st.parent.name}: state unreadable')
        print(' | '.join(parts)); continue
    res = sorted(d.glob('results/*.jsonl'))
    parts.append(f'executed {nlines(res)}')
    g = d / 'prep' / 'gen.log'
    if g.exists():
        t = g.read_text(errors='replace').strip().splitlines()
        parts.append('oat_gen ' + (t[-1][:90] if t else '-'))
    hb = tail_json(d / 'heartbeat.jsonl') if (d / 'heartbeat.jsonl').exists() else None
    if hb:
        parts.append('counts ' + json.dumps(hb.get('counts', {}), separators=(',', ':')))
    newest = max([f.stat().st_mtime for f in res + [d / 'heartbeat.jsonl'] if f.exists()] or [0])
    if newest:
        age = (now - newest) / 60
        parts.append(f'last write {age:.0f} min ago' + (' STALL?' if alive and age > 60 else ''))
    if (d / 'turns.jsonl').exists():
        tj = tail_json(d / 'turns.jsonl') or {}
        c = tj.get('cum_cost') or 0; tot_cost += c
        parts.append(f"turn {tj.get('turn')} cost ${c:.2f}")
    if (d / 'outages.jsonl').exists():
        ev = [json.loads(l) for l in open(d / 'outages.jsonl') if l.strip()]
        st = [e for e in ev if e.get('event') == 'start']; en = [e for e in ev if e.get('event') == 'end']
        parts.append(f"outages {len(st)} ({sum(e.get('duration_s', 0) for e in en)/60:.0f} min)" +
                     (' OPEN' if len(st) > len(en) else ''))
    if (d / 'controller_final.json').exists():
        parts.append('final ' + (d / 'controller_final.json').read_text().replace('\n', ' ')[:120])
    print(' | '.join(parts))
print(f'LLM cost total ${tot_cost:.2f}')
PY
  echo "-- GPUs (idx, mem MiB, util %)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | paste -sd' ' | sed 's/, /:/g'
  echo "-- GPU processes of other users"
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader 2>/dev/null | while IFS=', ' read p u m; do
    o=$(ps -o user= -p $p 2>/dev/null); [ -n "$o" ] && [ "$o" != tzh ] && echo "  pid $p user $o mem $m"; done
  echo "-- disk"
  df -h /data1 /home 2>/dev/null | tail -n +2
  du -sh $R 2>/dev/null
}
while true; do
  snap >> $LOG 2>&1
  sleep $IV
done
