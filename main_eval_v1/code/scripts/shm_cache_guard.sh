#!/bin/bash
# Added 2026-11-27 (deviation, timing only): /data1 is a rotational HDD; per-worker compile caches
# (many tiny files) saturated it (IO pressure full ~91%). Keep regenerable compile caches in RAM (/dev/shm).
# Every 2 min: any run dir whose cache/ is a real dir gets it moved to <run>/cache.disk and replaced by a
# symlink into /dev/shm (slot subdirs pre-created). Old cache.disk dirs are deleted with idle I/O priority.
R=/data1/tzh/new_experiments/main_eval_v1/runs; S=/dev/shm/tzh_main_eval; L=$R/shm_guard.log
echo $$ > $R/shm_guard.pid; mkdir -p $S
while true; do
  for c in $R/*/cache; do
    [ -d "$c" ] && [ ! -L "$c" ] || continue
    X=$(basename $(dirname $c)); mkdir -p $S/$X
    for sl in $c/slot*; do [ -d "$sl" ] && mkdir -p $S/$X/$(basename $sl)/{ind,tri,tmp,xdg}; done
    mv $c $c.disk && ln -s $S/$X $c && echo "$(date '+%F %T') swapped $X" >> $L
  done
  for d in $R/*/cache.disk /data1/tzh/cache/main_eval_v1/*.disk; do
    [ -d "$d" ] && { ionice -c3 nice -n19 rm -rf "$d" && echo "$(date '+%F %T') removed $d" >> $L; }
  done
  df -h /dev/shm | tail -1 | awk -v t="$(date '+%F %T')" '{print t" shm "$3" used"}' >> $L
  sleep 120
done
