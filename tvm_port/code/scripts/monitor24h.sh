#!/bin/bash
# Stop-rule monitor (PREREG). Logs every 30 min to $R/monitor.log; records (does not auto-kill) breaches.
cd /data1/tzh/new_experiments/tfk_v1; R=$1
while :; do
  alive=0; line="$(date '+%F %T')"
  for a in A B C D; do p=$(cat $R/$a.pid); if kill -0 $p 2>/dev/null; then alive=$((alive+1)); s=up; else s=done; fi
    n=$(ls $R/$a/results 2>/dev/null | wc -l); t=$( [ -f $R/$a/turns.jsonl ] && wc -l < $R/$a/turns.jsonl || echo -)
    line="$line | $a $s prog=$n turns=$t"; done
  free=$(df -BG --output=avail /data1 | tail -1 | tr -dc 0-9); line="$line | free=${free}G gpu_mem_max=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)MiB"
  [ "$free" -lt 50 ] && line="$line STOPRULE_DISK"
  echo "$line" >> $R/monitor.log
  [ $alive -eq 0 ] && { echo "ALL_DONE $(date)" >> $R/monitor.log; exit 0; }
  sleep 1800
done
