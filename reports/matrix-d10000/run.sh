#!/bin/bash
set -eu
cd "$(dirname "$0")"
family=$1
case "$family" in uniform|random) ;; *) exit 2 ;; esac
out="$PWD/results/$OAR_JOB_ID"
mkdir -p "$out"
{ hostname; LC_ALL=C lscpu; g++ --version; grep Cpus_allowed_list /proc/self/status; } > "$out/machine.txt"
blas="$PWD/blas/usr"
lib="$blas/lib/x86_64-linux-gnu/openblas-pthread"
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp -Iinclude -I"$blas/include/x86_64-linux-gnu/openblas-pthread" bench.cpp -L"$lib" -Wl,-rpath,"$lib" -l:libopenblas.so.0 -o "$out/bench"
export OPENBLAS_NUM_THREADS=16 OMP_PROC_BIND=false OMP_NUM_THREADS=16 OMP_DYNAMIC=FALSE
python3 - <<'PY' > "$out/lanes"
import os, subprocess
sockets = {}
for row in subprocess.check_output(["lscpu","-p=CPU,SOCKET,CORE"],text=True).splitlines():
    if row.startswith("#"): continue
    cpu,socket,core=map(int,row.split(","))
    if cpu in os.sched_getaffinity(0): sockets.setdefault(socket,{}).setdefault(core,cpu)
cores=sorted(next(group.values() for group in sockets.values() if len(group)>=48))
for start in (0,16,32):
    print(",".join(map(str,cores[start:start+16])))
PY
mapfile -t pin < "$out/lanes"
run_seed() {
  local seed=$1 mask=$2
  echo 'n,masses,seed,build_s,solve_s,total_s,cost,marginal_error,dual_gap,dual_violation,build_cpu_per_wall' > "$out/seed-$seed.csv"
  for n in 1000 1250 2500 5000 10000; do
    echo "$(date -Is) $n begin" >> "$out/progress-$seed"
    taskset -c "$mask" "$out/bench" "$n" "$family" "$seed" >> "$out/seed-$seed.csv"
    echo "$(date -Is) $n complete" >> "$out/progress-$seed"
  done
  if [[ $family == uniform ]]; then
    taskset -c "$mask" "$out/bench" 100000 csr "$seed" >> "$out/seed-$seed.csv"
  fi
}
for seed in 1 2 3; do run_seed "$seed" "${pin[seed-1]}" & jobs[$seed]=$!; done
result=0
for seed in 1 2 3; do wait "${jobs[seed]}" || result=1; done
exit "$result"
