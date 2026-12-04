#!/bin/bash
# 2026-11-28: launch_all.sh only starts a job on a GPU with NO compute process; by the time the queue
# reached B_s2028 and D_s*, every GPU already hosted our own workers, so they could never start.
# Start them manually on shared GPUs (T4 15 GiB; each run's 2 workers use < 2 GiB). Same commands,
# budgets and seeds as launch_all.sh; launch_all.sh will SKIP these once runs/<job>/ exists.
set -u
ME=/data1/tzh/new_experiments/main_eval_v1; C=$ME/code; R=$ME/runs
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels PYTHONUNBUFFERED=1
export http_proxy=http://127.0.0.1:27891 https_proxy=http://127.0.0.1:27891 HTTPS_PROXY=http://127.0.0.1:27891 HTTP_PROXY=http://127.0.0.1:27891
start() { job=$1; g=$2; arm=${job%_s*}; seed=${job##*_s}; out=$R/$job
  [ -e "$out" ] && { echo "SKIP $job exists"; return; }
  mkdir -p "$out"
  ( cd $C && setsid nohup bash -c "echo \$\$ > $out.pid; exec $P -I llm/controller.py --arm $arm --python $P --gpus $g --per-gpu 2 --seconds 2000000 --seed $seed --budget 100000 --turns 1500 --cost-cap 120 --min-turn-interval 150 --out $out --cov" > $out.log 2>&1 < /dev/null & )
  sleep 3; echo "START $job gpus=$g pid=$(cat $out.pid 2>/dev/null)"; }
start B_s2028 12,13
start D_s2026 14,15
start D_s2027 6,7
start D_s2028 8,9
