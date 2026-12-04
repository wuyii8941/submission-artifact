#!/bin/bash
# Added 2026-11-27 15:35: OATest oracle workers are long-lived, so their compile caches in /dev/shm grow
# without the per-worker reset that campaign workers have. Every 15 min, if /dev/shm/tzh_main_eval exceeds
# 30 GB, delete cache files not touched for 60 min (regenerable; Inductor caching is disabled anyway).
S=/dev/shm/tzh_main_eval; L=/data1/tzh/new_experiments/main_eval_v1/runs/shm_guard.log
echo $$ > /data1/tzh/new_experiments/main_eval_v1/runs/shm_prune.pid
while true; do
  used=$(du -s --block-size=1G $S 2>/dev/null | cut -f1)
  if [ "${used:-0}" -gt 30 ]; then
    find $S -type f -amin +60 -mmin +60 -delete 2>/dev/null
    find $S -mindepth 3 -type d -empty -delete 2>/dev/null
    echo "$(date '+%F %T') prune: ${used}G -> $(du -s --block-size=1G $S | cut -f1)G" >> $L
  fi
  sleep 900
done
