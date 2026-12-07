#!/bin/bash
# One whole AMD EPYC 9655 node.
#OAR -n memory-123
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=0:40:00
#OAR -O logs/job.%jobid%.out
#OAR -E logs/job.%jobid%.err
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
{ echo "host $(hostname)"; lscpu; free -g; uname -r; g++ --version | head -1; } > logs/machine-$OAR_JOB_ID.txt 2>&1 || true
exec python3 run.py
