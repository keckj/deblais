#!/bin/bash
# Replay every DOTmark pair at one thread with the instrumented build of instr.sh (diag/venv3)
# and record which solves enter the marginal recovery. Each solve stops after two minutes.
# Submit after instr.sh: oarsub -l /core=64,walltime=3:00:00 ./diag/sweep.sh
set -u
cd ~/dotmark-cpu-121
out=diag/out/$OAR_JOB_ID; mkdir -p $out/cases
export OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false
cores=($(diag/venv3/bin/python -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
diag/venv3/bin/python -c "
import itertools, os
for g in sorted(os.listdir('data/Data')):
    ids = sorted({int(f.split('_')[1][:-4]) for f in os.listdir(f'data/Data/{g}') if f.startswith('data32_')})
    for n in (32, 64, 128, 256, 512):
        for a, b in itertools.combinations(ids, 2):
            print(n, g, a, b)
" > $out/cases.txt
one() {
  tag=$2-$1-$3-$4
  timeout 120 taskset -c ${cores[$SLOT]} diag/venv3/bin/python diag/solve.py $1 $2 $3 $4 1 > $out/cases/$tag.out 2> $out/cases/$tag.err
  echo "$tag exit $? $(grep -c 'recoverGeometricMasses\] enter' $out/cases/$tag.err) $(grep -o '^seconds [0-9.]*' $out/cases/$tag.out)"
}
export -f one; export out
export CORES="${cores[*]}"
cat $out/cases.txt | xargs -P ${#cores[@]} --process-slot-var=SLOT -L 1 bash -c 'cores=($CORES); one "$@"' _ > $out/summary.txt
