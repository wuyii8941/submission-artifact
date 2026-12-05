#!/bin/bash
# main_eval_v1 WhiteFox arm, option (b) (user decision 2026-11-26): regenerate with WhiteFox's own
# feedback loop (StarCoder-GPTQ, requirement descriptions re-summarized on the nightly (whitefox/req_new, 79 described, 78 targeted: fuse_conv_bn dropped), Thompson sampling, trigger
# instrumentation on the target nightly), 100,000 GENERATED programs per seed, seeds independent.
# Phase 2 of launch_all.sh: uses all 16 GPUs, started only after every phase-1 run has exited.
#   Stage 1 (generation): 3 chains concurrently; vLLM servers on GPUs 0-14 (1 per GPU, shared pool),
#           trigger probes on GPU 15 (6 CUDA probe procs) + 16 CPU probe procs.
#   Stage 2 (execution, per seed): wf_convert_regen.py (generation order) then run_external.py --cov,
#           2 workers/GPU; GPUs 0-5 -> s2026, 6-10 -> s2027, 11-15 -> s2028, run concurrently.
# Usage: job_wf_regen.sh OUTROOT   (outputs OUTROOT/gen/seedS, OUTROOT/../WF_sS)
# Smoke overrides (unset = formal): WF_BUDGET (100000), WF_SEEDS ("2026 2027 2028"), WF_GEN_GPUS (0..14),
#   WF_PROBE_GPUS (15), WF_CUDA_PROBES (6), WF_CPU_PROBES (16), WF_MAX_STEPS (0 = until budget),
#   WF_EXEC_GPUS ("2026=0,1,2,3,4,5 2027=6,7,8,9,10 2028=11,12,13,14,15").
set -u
OUT=$1
C=/data1/tzh/new_experiments/main_eval_v1/code
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels PYTHONUNBUFFERED=1  # review fix: CUDA JIT / NVRTC caches defaulted to /home (100% full); 2026-11-26 fix: PYTHONUNBUFFERED was inside this comment
mkdir -p $OUT
R=$(dirname $OUT)
BUD=${WF_BUDGET:-100000}
SEEDS=${WF_SEEDS:-2026}   # 2026-11-28 user: seeds 2027/2028 abandoned
done_gen() { for s in $SEEDS; do
  $P -I -c "import json,sys;sys.exit(0 if json.load(open('$OUT/gen/seed$s/state.json'))['generated']>=$BUD else 1)" 2>/dev/null || return 1; done; }
if ! done_gen; then   # resumable: wf_feedback restarts each chain from its last completed step
  $P -I $C/baselines/wf_regen/wf_feedback.py --seeds $(echo $SEEDS | tr ' ' ,) --out $OUT/gen --budget $BUD \
    --gen-gpus ${WF_GEN_GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14} --probe-gpus ${WF_PROBE_GPUS:-15} \
    --cuda-probes-per-gpu ${WF_CUDA_PROBES:-6} --cpu-probes ${WF_CPU_PROBES:-16} --max-steps ${WF_MAX_STEPS:-0} \
    --shard ${WF_SHARD:-11} >> $OUT/gen.log 2>&1
  [ "${WF_MAX_STEPS:-0}" = 0 ] && { done_gen || { echo "WF_GEN_FAIL $(date)"; exit 1; }; }
fi
echo "WF_GEN_DONE $(date)"
declare -A G=([2026]=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 [2027]=6,7,8,9,10 [2028]=11,12,13,14,15)   # s2026 now uses all GPUs
for kv in ${WF_EXEC_GPUS:-}; do G[${kv%%=*}]=${kv#*=}; done
pids=()
for s in $SEEDS; do
  (
    E=$R/WF_s$s; mkdir -p $OUT/prep
    [ -s $OUT/prep/tasks_s$s.jsonl.manifest.json ] || CUDA_VISIBLE_DEVICES="" $P -I $C/baselines/wf_regen/wf_convert_regen.py \
       --run $OUT/gen/seed$s --out $OUT/prep/tasks_s$s.jsonl --jobs 32 --mem-gb 16 > $OUT/prep/convert_s$s.log 2>&1
    # 2026-12-01: never execute a truncated task list (the first conversion was OOM-killed mid-file)
    [ -s $OUT/prep/tasks_s$s.jsonl.manifest.json ] || { echo "WF_CONVERT_FAIL s$s $(date)"; exit 1; }
    [ -e $E ] && { echo "SKIP exec s$s (exists)"; exit 0; }
    cd $C && exec $P -I scripts/run_external.py --tasks $OUT/prep/tasks_s$s.jsonl --out $E --gpus ${G[$s]} \
       --per-gpu 2 --python $P --seed $s --seconds 2000000 --cov > $R/WF_s$s.log 2>&1
  ) &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "WF_EXEC_DONE rc=$rc $(date)"; exit $rc
