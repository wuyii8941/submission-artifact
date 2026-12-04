#!/bin/bash
# Usage: postproc.sh <root> <hours>   — replay, triage, minimize, gates for arms A-D
cd /data1/tzh/new_experiments/tfk_v1; R0=$1; H=$2
P=/data1/tzh/conda-envs/forkcert/bin/python; export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg
i=0; for a in A B C D; do $P -I tfk/replay.py --campaign $R0/$a --python $P --gpus $i --per-gpu 2 > $R0/$a.replay.log 2>&1 & i=$((i+1)); done; wait
for a in A B C D; do $P -I tfk/triage.py --campaign $R0/$a > $R0/$a.triage.log 2>&1; done
M='import sys,runpy;sys.path.insert(0,"/data1/tzh/new_experiments/tfk_v1");sys.argv[0]="minimize";runpy.run_module("tfk.minimize",run_name="__main__")'
i=0; for a in A B C D; do $P -I -c "$M" --campaign $R0/$a --python $P --gpu $i > $R0/$a.min.log 2>&1 & i=$((i+1)); done; wait
date; $P -I analysis/final.py --root $R0 --gates --hours $H > $R0/gates.json
$P -I -c "
import json;d=json.load(open('$R0/gates.json'))
for a,g in d['gates'].items():
  for k,v in g.items(): print(a,k,v['pass'],v['detail'])
print('all_pass',d['all_pass'])"
