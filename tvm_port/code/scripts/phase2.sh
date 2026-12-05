#!/bin/bash
# 2026-11-29 replaces launch_all.sh phase 2 (which waits for all 16 GPUs idle and would be blocked by
# post-processing/diagnosis). Seed 2026 only. GPUs 14,15 stay reserved for post-processing/diagnosis.
ME=/data1/tzh/new_experiments/main_eval_v1; C=$ME/code; R=$ME/runs; A=$ME/analysis; L=$R/phase2.log
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
export TMPDIR=/data1/tzh/tmp XDG_CACHE_HOME=/data1/tzh/cache/xdg CUDA_CACHE_PATH=/data1/tzh/cache/nv_compute PYTORCH_KERNEL_CACHE_PATH=/data1/tzh/cache/torch_kernels PYTHONUNBUFFERED=1
echo $$ > $R/launch_all.pid; echo $$ > $R/phase2.pid
log(){ echo "$(date '+%F %T') $*" >> $L; }
log start
# 1) wait for OATest execution (gpu_alloc exits when all its shards are done)
while kill -0 $(cat $R/gpu_alloc.pid) 2>/dev/null || pgrep -u tzh -f "run_external.py --tasks $R/OAT_s2026" >/dev/null; do sleep 300; done
log OAT_EXEC_DONE
# 2) merge OATest results (union by task id, first occurrence wins)
mkdir -p $A/OAT/results; $P -I - <<'PY' >> $L 2>&1
import json,glob,shutil
from pathlib import Path
R=Path('/data1/tzh/new_experiments/main_eval_v1/runs'); O=Path('/data1/tzh/new_experiments/main_eval_v1/analysis/OAT')
dirs=[R/'OAT_s2026']+sorted(Path(p) for p in glob.glob(str(R/'OAT_s2026_x*_g*')) if Path(p).is_dir())
man=next((d/'manifest.json' for d in dirs if (d/'manifest.json').exists()),None); shutil.copy(man,O/'manifest.json')
seen=set(); n=dup=0
with open(O/'results'/'all.jsonl','w') as f:
    for d in dirs:
        for fn in sorted(glob.glob(str(d/'results'/'*.jsonl'))):
            for l in open(fn):
                try: r=json.loads(l)
                except Exception: continue
                i=(r.get('task') or {}).get('id',r.get('id'))
                if i in seen: dup+=1; continue
                seen.add(i); f.write(l); n+=1
print('OAT merged',n,'dups dropped',dup,'from',len(dirs),'dirs')
PY
ln -sfn $R/OAT_s2026/prep/tasks.jsonl $A/OAT/tasks.jsonl
# 3) OATest post-processing on GPU 14 (background)
( cd $C && bash scripts/postproc_me.sh $A 14 OAT > $A/OAT.postproc.out 2>&1; log OAT_POSTPROC_DONE ) &
# 4) WhiteFox on GPUs 0-13 (generation 0-12, probes 13; execution 0-13)
log START_WF
cd $C && WF_BUDGET=100000 WF_GEN_GPUS=0,1,2,3,4,5,6,7,8,9,10,11,12 WF_PROBE_GPUS=13 WF_EXEC_GPUS="2026=0,1,2,3,4,5,6,7,8,9,10,11,12,13" \
  bash scripts/job_wf_regen.sh $R/WF_regen >> $R/WF_regen.log 2>&1
log WF_DONE rc=$?
# 5) WhiteFox post-processing on GPU 15
ln -sfn $R/WF_s2026 $A/WF; ln -sfn $R/WF_regen/prep/tasks_s2026.jsonl $A/WF/../WF.tasks.jsonl
( cd $C && bash scripts/postproc_me.sh $A 15 WF > $A/WF.postproc.out 2>&1 )
log WF_POSTPROC_DONE; log ALL_DONE
