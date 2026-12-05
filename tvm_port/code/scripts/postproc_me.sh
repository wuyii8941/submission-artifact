#!/bin/bash
# Usage: postproc_me.sh <root> <gpu-list> <arm...>  — replay, triage, minimize on main_eval_v1 code + target nightly
cd /data1/tzh/new_experiments/main_eval_v1/code; R0=$1; IFS=, read -ra G <<< "$2"; shift 2; ARMS="$@"
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python; export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels
i=0; for a in $ARMS; do $P -I tfk/replay.py --campaign $R0/$a --python $P --gpus ${G[$i]} --per-gpu 2 > $R0/$a.replay.log 2>&1 & i=$((i+1)); done; wait
for a in $ARMS; do $P -I tfk/triage.py --campaign $R0/$a > $R0/$a.triage.log 2>&1; done
M='import sys,runpy;sys.path.insert(0,"/data1/tzh/new_experiments/main_eval_v1/code");sys.argv[0]="minimize";runpy.run_module("tfk.minimize",run_name="__main__")'
i=0; for a in $ARMS; do $P -I -c "$M" --campaign $R0/$a --python $P --gpu ${G[$i]} > $R0/$a.min.log 2>&1 & i=$((i+1)); done; wait
echo POSTPROC_DONE; date
