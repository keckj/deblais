#!/bin/bash
# One exclusive AMD EPYC 9655 node per job; all jobs share the queue in this directory.
#OAR --project PROJECT
#OAR -p cpumodel='AMD EPYC 9655'
#OAR -l /nodes=1,walltime=08:00:00
#OAR -O logs/job.%jobid%.out
#OAR -E logs/job.%jobid%.err
set -euo pipefail
cd ~/dotmark-cpu-121
start=$(date +%s)
# DOTMARK_MINUTES: walltime of a job submitted with another -l walltime (default 8 h)
deadline=$((start + ${DOTMARK_MINUTES:-480}*60 - 600))
# A missing tool must not stop the job: the description is informative.
{
    echo "host $(hostname)"; lscpu; lscpu -p=CPU,CORE,SOCKET,NODE; free -g; uname -r
    g++ --version | head -1
    venv/bin/python -c "import deblais, numpy; print(deblais.__version__, numpy.__version__)"
    sha256sum wheel/*.whl
} > logs/machine-$OAR_JOB_ID.txt 2>&1 || true
# The external binaries are built once, on a node of the same model.
( flock -x 9; [ -x src/MatryoshkaIIO/bin/iio ] || bash cpu/build.sh > logs/build.log 2>&1 ) 9>logs/build.lock
exec venv/bin/python cpu/campaign.py --deadline "$deadline" "$@"
