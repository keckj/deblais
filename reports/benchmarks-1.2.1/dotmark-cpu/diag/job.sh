#!/bin/bash
# Diagnose the slow DOTmark pairs of deblais 1.2.1 on one EPYC 9655 node.
#OAR --project PROJECT
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=4:00:00
#OAR --name deblais-diag
#OAR -O diag/out/job.%jobid%.out
#OAR -E diag/out/job.%jobid%.err
set -u
cd ~/dotmark-cpu-121
out=diag/out/$OAR_JOB_ID; mkdir -p $out
# Build deblais 1.2.1 with its level and sweep statistics, for two-dimensional grids only.
if ! diag/venv/bin/python -c "import deblais" 2>/dev/null; then
  CMAKE_BUILD_PARALLEL_LEVEL=32 CXXFLAGS="-g -DDEBLAIS_LEVEL_STATS -DDEBLAIS_DD_STATS" \
    diag/venv/bin/pip install -q --no-build-isolation ./diag/src \
    --config-settings=cmake.define.DEBLAIS_PYTHON_MAX_DIM=2 > $out/build.log 2>&1 || { cat $out/build.log; exit 1; }
fi
diag/venv/bin/python -c "import deblais; print(deblais.__version__, deblais.__file__)" > $out/version.txt
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false
# Each solve has its own NUMA domain (24 cores): domain k holds cores 24k to 24k+23.
cases=(
  "MicroscopyImages 1002 1008 1"
  "MicroscopyImages 1002 1008 16"
  "MicroscopyImages 1005 1006 1"
  "MicroscopyImages 1005 1006 16"
  "MicroscopyImages 1001 1002 1"
  "MicroscopyImages 1001 1002 16"
)
pids=()
for k in "${!cases[@]}"; do
  set -- ${cases[$k]}
  first=$((24 * k + 8)); last=$((first + $4 - 1))
  tag=$1-$2-$3-$4
  OMP_NUM_THREADS=$4 timeout 13800 taskset -c $first-$last diag/venv/bin/python diag/solve.py 512 "$@" \
    > $out/$tag.out 2> $out/$tag.err &
  pids+=($!)
done
# Sample the native stacks of the running solves every five minutes.
while sleep 300; do
  alive=0
  for k in "${!pids[@]}"; do
    child=$(pgrep -P ${pids[$k]} -f solve.py || true)
    [ -n "$child" ] || continue
    alive=1
    set -- ${cases[$k]}
    { echo "== $(date +%T)"; diag/venv/bin/py-spy dump --native --pid $child 2>&1 | head -n 200; } >> $out/$1-$2-$3-$4.stack
  done
  [ $alive = 1 ] || break
done
wait
