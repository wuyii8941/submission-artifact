#!/bin/bash
# Coverage / K2 analysis for finished seed-2026 arms (CPU only; added 2026-11-29).
ME=/data1/tzh/new_experiments/main_eval_v1; R=$ME/runs; O=$ME/analysis/cov; mkdir -p $O
P=/data1/tzh/conda-envs/main_eval_cu132_1125/bin/python
TR=$($P -I -c 'import torch,os;print(os.path.dirname(torch.__file__))')
export TMPDIR=/data1/tzh/tmp PYTHONPATH=$ME/code/covdeps
cd $ME/code
$P analysis/cov_k2.py --run $R/A_s2026 --torch-root $TR --out $O/A.json > $O/A.log 2>&1 &
$P analysis/cov_k2.py --run $R/C_s2026 --torch-root $TR --out $O/C.json > $O/C.log 2>&1 &
$P analysis/cov_k2.py --run $R/B_s2026 --run $R/B_s2026_r2 --torch-root $TR --out $O/B.json > $O/B.log 2>&1 &
$P analysis/cov_k2.py --run $R/D_s2026 --run $R/D_s2026_r2 --torch-root $TR --out $O/D.json > $O/D.log 2>&1 &
wait
echo COV_DONE $(date) >> $O/status.txt
