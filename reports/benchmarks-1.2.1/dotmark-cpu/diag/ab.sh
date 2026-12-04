#!/bin/bash
#OAR -n deblais-ab
#OAR --project PROJECT
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=00:45:00
#OAR -O diag/out/ab.%jobid%.out
#OAR -E diag/out/ab.%jobid%.err
# Same cases and pinning as the campaign, alternating the 1.2.1 and 1.2.2 wheels
# (venv121/ and venv/) to separate the wheel from the node in the 16-thread times.
cd ~/dotmark-cpu-121
hostname
cpus16=$(python3 - <<'PY'
import subprocess, collections
rows = [l.split(",") for l in subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True).splitlines() if not l.startswith("#")]
seen, dom = set(), collections.defaultdict(list)
for cpu, core, sock, node in rows:
    if (sock, core) not in seen:
        seen.add((sock, core)); dom[node].append(int(cpu))
first = next(c for c in dom.values() if len(c) >= 16)
c = first[8:24] if len(first) >= 24 else first[:16]
print(",".join(map(str, c)))
PY
)
cpu1=${cpus16%%,*}
echo "cpus16 $cpus16 cpu1 $cpu1"
for rep in 1 2 3; do
  for n in 32 64 128; do
    for g in ClassicImages WhiteNoise MicroscopyImages; do
      for t in 16 1; do
        if [ $t = 16 ]; then c=$cpus16; else c=$cpu1; fi
        for v in venv121 venv; do
          r=$(env OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false \
              taskset -c $c $v/bin/python diag/ab.py $n $g 1001 1002 $t)
          echo "$n $g $t $r"
        done
      done
    done
  done
done
