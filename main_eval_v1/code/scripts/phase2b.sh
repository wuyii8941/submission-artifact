#!/bin/bash
# 2026-11-29 20:30 WhiteFox restart after vLLM OOM (gen servers shared GPUs 7/9/10 with post-processing).
# Uses only GPUs free of post-processing: gen 0-6,9,11; probes 12; exec 0-6,9,11,12,13. Resumes from step 1.
ME=/data1/tzh/new_experiments/main_eval_v1; C=$ME/code; R=$ME/runs; A=$ME/analysis; L=$R/phase2.log
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels PYTHONUNBUFFERED=1
echo $$ > $R/phase2.pid; echo "$(date '+%F %T') RESTART_WF (phase2b)" >> $L
cd $C && WF_BUDGET=100000 WF_SHARD=6 WF_GEN_GPUS=0,1,2,3,4,5,6,7,8,9,10,11,13,14 WF_PROBE_GPUS=12 WF_EXEC_GPUS="2026=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14" \
  bash scripts/job_wf_regen.sh $R/WF_regen >> $R/WF_regen.log 2>&1
rc=$?; echo "$(date '+%F %T') WF_DONE rc=$rc" >> $L; [ $rc = 0 ] || exit 1
ln -sfn $R/WF_s2026 $A/WF
( cd $C && bash scripts/postproc_me.sh $A 13 WF > $A/WF.postproc.out 2>&1 )
echo "$(date '+%F %T') WF_POSTPROC_DONE" >> $L
