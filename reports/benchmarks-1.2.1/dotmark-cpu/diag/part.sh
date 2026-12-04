#!/bin/bash
# Same diagnosis as job.sh on part of a node: the cases at THREADS threads,
# each pinned to its own block of the allocated cores.
# Submit: oarsub -l /core=3,walltime=4:00:00 "./diag/part.sh 1" (or /core=48 and 16).
set -u
threads=$1
cd ~/dotmark-cpu-121
out=diag/out/$OAR_JOB_ID; mkdir -p $out
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false
(
  flock 9
  if ! diag/venv/bin/python -c "import deblais" 2>/dev/null; then
    CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) CXXFLAGS="-g -DDEBLAIS_LEVEL_STATS -DDEBLAIS_DD_STATS" \
      diag/venv/bin/pip install -q --no-build-isolation ./diag/src \
      --config-settings=cmake.define.DEBLAIS_PYTHON_MAX_DIM=2 > $out/build.log 2>&1 || { cat $out/build.log; exit 1; }
  fi
) 9> diag/build.lock || exit 1
{ hostname; lscpu | grep "Model name"; diag/venv/bin/python -c "import deblais; print(deblais.__version__, deblais.__file__)"; } > $out/version.txt
cores=($(diag/venv/bin/python -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
cases=("MicroscopyImages 1002 1008" "MicroscopyImages 1005 1006" "MicroscopyImages 1001 1002")
pids=()
for k in "${!cases[@]}"; do
  set -- ${cases[$k]}
  list=$(IFS=,; echo "${cores[*]:$((k * threads)):$threads}")
  OMP_NUM_THREADS=$threads taskset -c $list diag/venv/bin/python diag/solve.py 512 "$@" $threads \
    > $out/$1-$2-$3-$threads.out 2> $out/$1-$2-$3-$threads.err &
  pids+=($!)
done
# Sample the native stacks of the running solves every five minutes.
while sleep 300; do
  alive=0
  for k in "${!pids[@]}"; do
    kill -0 ${pids[$k]} 2>/dev/null || continue
    alive=1
    set -- ${cases[$k]}
    { echo "== $(date +%T)"; diag/venv/bin/py-spy dump --native --pid ${pids[$k]} 2>&1 | head -n 200; } >> $out/$1-$2-$3-$threads.stack
  done
  [ $alive = 1 ] || break
done
wait
