#!/bin/bash
# wait for B/D resumes, build primary20k, postprocess on GPUs 4-7 (A/C still own 0-3, 8-11)
cd /data1/tzh/new_experiments/tfk_v1; R=run24h_20261123; P=/data1/tzh/conda-envs/forkcert/bin/python
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg
for a in B D; do p=$(cat $R/${a}_resume.pid); while kill -0 $p 2>/dev/null; do sleep 120; done; done
O=$R/primary20k; mkdir -p $O; L=$O/postproc.out; date > $L
$P -I scripts/build_primary.py $R >> $L 2>&1
G=(4 5 6 7)
i=0; for a in A B C D; do $P -I tfk/replay.py --campaign $O/$a --python $P --gpus ${G[$i]} --per-gpu 2 > $O/$a.replay.log 2>&1 & i=$((i+1)); done; wait
for a in A B C D; do $P -I tfk/triage.py --campaign $O/$a > $O/$a.triage.log 2>&1; done
M='import sys,runpy;sys.path.insert(0,"/data1/tzh/new_experiments/tfk_v1");sys.argv[0]="minimize";runpy.run_module("tfk.minimize",run_name="__main__")'
i=0; for a in A B C D; do $P -I -c "$M" --campaign $O/$a --python $P --gpu ${G[$i]} > $O/$a.min.log 2>&1 & i=$((i+1)); done; wait
for a in A B C D; do $P -I tfk/triage.py --campaign $O/$a > $O/$a.triage2.log 2>&1; done
$P -I analysis/final.py --root $O > $O/final_stdout.json 2>&1
echo POSTPROC_DONE $(date) >> $L
