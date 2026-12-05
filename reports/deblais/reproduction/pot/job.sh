#!/bin/bash
# One whole AMD EPYC 9655 node per job; the jobs share the queue of run.py.
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=16:00:00
#OAR -O logs/job.%jobid%.out
#OAR -E logs/job.%jobid%.err
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
{ echo "host $(hostname)"; lscpu; free -g; uname -r; g++ --version | head -1; venv/bin/python --version; } > logs/machine-$OAR_JOB_ID.txt 2>&1 || true
exec python3 run.py
