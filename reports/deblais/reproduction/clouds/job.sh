#!/bin/bash
#OAR -n clouds-123
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=48:00:00
#OAR -O logs/job.%jobid%.out
#OAR -E logs/job.%jobid%.err
cd "$(dirname "$(readlink -f "$0")")"
exec python3 -u run.py
