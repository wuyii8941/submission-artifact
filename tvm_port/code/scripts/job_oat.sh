#!/bin/bash
# main_eval_v1 OATest-Inductor (faithful) job: generate 100,000 programs (gen_oatest.py, driver seed SEED,
# oracle slots 3 per GPU on GPUS (user decision 2026-11-26; was 2)), then execute them through the shared worker (--cov), 2 workers/GPU.
# Usage: job_oat.sh SEED GPUS(comma) OUTDIR
# Smoke overrides (default = formal): OAT_N (programs, 100000), OAT_CACHE (oracle cache root).
set -u
SEED=$1; GPUS=$2; OUT=$3
C=/data1/tzh/new_experiments/main_eval_v1/code
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels PYTHONUNBUFFERED=1  # review fix: CUDA JIT / NVRTC caches defaulted to /home (100% full); 2026-11-26 fix: PYTHONUNBUFFERED was inside this comment
PREP=$OUT/prep; mkdir -p $PREP
SLOTS=$(echo $GPUS | tr ',' '\n' | sed 'p;p' | paste -sd,)   # each GPU 3 times (user decision 2026-11-26: 6 slots >= batch 5)
if ! grep -q '^DONE' $PREP/gen.log 2>/dev/null; then
  $P -I -W ignore $C/baselines/gen_oatest.py --out $PREP/tasks.jsonl --n ${OAT_N:-100000} --seed $SEED --gpus $SLOTS \
    --cache ${OAT_CACHE:-/data1/tzh/cache/main_eval_v1}/oat_gen_s$SEED > $PREP/gen.log 2>&1 || { echo "OAT_GEN_FAIL $(date)"; exit 1; }
fi
echo "OAT_GEN_DONE $(date)"
cd $C
exec $P -I scripts/run_external.py --tasks $PREP/tasks.jsonl --out $OUT --gpus $GPUS --per-gpu 2 \
  --python $P --seed $SEED --seconds 2000000 --cov
