#!/bin/bash
cd /data1/tzh/new_experiments/tfk_v1; R=$1
for a in A B C D; do p=$(cat $R/$a.pid); while kill -0 $p 2>/dev/null; do sleep 300; done; done
date > $R/postproc.out; scripts/postproc.sh $R 24 >> $R/postproc.out 2>&1; echo POSTPROC_DONE $(date) >> $R/postproc.out
