#!/bin/bash
# Build deblais 1.2.1 with prints on the marginal restoration path (diag/instr.patch),
# then solve three MicroscopyImages pairs at 1, 2, 4, 8 and 16 threads, 15 minutes each at most.
# Submit: oarsub -l /core=32,walltime=2:00:00 ./diag/instr.sh (ARCH, THREADS and PAIRS override the defaults)
set -u
cd ~/dotmark-cpu-121
out=diag/out/$OAR_JOB_ID; mkdir -p $out
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false
# diag/deblais-1.2.1.tar.gz: git archive --prefix=src/ v1.2.1 | gzip
rm -rf diag/instr3 diag/venv3 && mkdir diag/instr3 && tar xzf diag/deblais-1.2.1.tar.gz -C diag/instr3
patch -d diag/instr3/src -p1 < diag/instr.patch
cp -a diag/venv diag/venv3 && sed -i "s|diag/venv\b|diag/venv3|g" diag/venv3/bin/activate
diag/venv3/bin/python -m pip uninstall -q -y deblais
CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) CMAKE_ARGS="-DDEBLAIS_ARCH=${ARCH:-x86-64-v3}" CXXFLAGS="-g -DDEBLAIS_LEVEL_STATS" \
  diag/venv3/bin/python -m pip install -q --no-build-isolation ./diag/instr3/src \
  --config-settings=cmake.define.DEBLAIS_PYTHON_MAX_DIM=2 > $out/build.log 2>&1 || { cat $out/build.log; exit 1; }
diag/venv3/bin/python -c "import deblais; print(deblais.__version__, deblais.__file__)" > $out/version.txt
cores=($(diag/venv3/bin/python -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
for pair in ${PAIRS:-1002-1008 1005-1006 1001-1002}; do
  pair=${pair/-/ }
  set -- $pair
  next=0
  for t in ${THREADS:-1 2 4 8 16}; do
    list=$(IFS=,; echo "${cores[*]:$next:$t}"); next=$((next + t))
    OMP_NUM_THREADS=$t timeout 900 taskset -c $list diag/venv3/bin/python diag/solve.py 512 MicroscopyImages $1 $2 $t \
      > $out/$1-$2-$t.out 2> $out/$1-$2-$t.err &
  done
  wait
done
