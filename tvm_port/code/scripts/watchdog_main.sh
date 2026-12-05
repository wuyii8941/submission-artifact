#!/bin/bash
# Detached watchdog for the main run (added 2026-11-26 after launch; not part of the frozen experiment logic).
# Every 10 min: GPU memory overload -> kill the offending tzh tfk.worker (campaign respawns it);
# /data1 free < 200 GB -> delete regenerable compile caches under runs/*/cache; log alerts.
R=/data1/tzh/new_experiments/main_eval_v1/runs; L=$R/watchdog.log
export TMPDIR=/data1/tzh/tmp
echo $$ > $R/watchdog.pid
declare -A hot
while true; do
  ts=$(date '+%F %T')
  # GPU memory: T4 has 15360 MiB; >14800 means near OOM
  while IFS=, read -r uuid pid mem; do
    pid=$(echo $pid); mem=$(echo $mem | tr -dc 0-9)
    [ -z "$pid" ] && continue
    owner=$(ps -o user= -p $pid 2>/dev/null | tr -d ' ')
    [ "$owner" = "tzh" ] || continue
    if [ "${mem:-0}" -gt 14000 ]; then
      hot[$pid]=$(( ${hot[$pid]:-0} + 1 ))
      if [ ${hot[$pid]} -ge 3 ] && ps -o cmd= -p $pid | grep -q "tfk.worker"; then
        echo "$ts KILL worker $pid using ${mem}MiB for 30 min" >> $L; kill $pid; unset hot[$pid]
      fi
    else unset hot[$pid]; fi
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null)
  free=$(df --output=avail -BG /data1 | tail -1 | tr -dc 0-9)
  if [ "${free:-9999}" -lt 200 ]; then
    echo "$ts LOW DISK ${free}G: clearing compile caches" >> $L
    find $R -maxdepth 4 -type d -path '*/cache/slot*' -mmin +60 -exec rm -rf {}/ind {}/tri \; 2>/dev/null
  fi
  for o in $R/*/outages.jsonl; do
    [ -f "$o" ] || continue
    last=$(tail -1 "$o"); echo "$last" | grep -q '"start"' && [ $(( $(date +%s) - $(stat -c %Y "$o") )) -gt 3600 ] && echo "$ts ALERT outage >1h in $o" >> $L
  done
  ps -p $(cat $R/launch_all.pid) >/dev/null 2>&1 || { [ -f $R/launch_all.log ] && grep -q "ALL_DONE\|PHASE2_DONE" $R/launch_all.log && echo "$ts launch finished; watchdog exit" >> $L && exit 0; echo "$ts ALERT launch_all not running" >> $L; }
  sleep 600
done
