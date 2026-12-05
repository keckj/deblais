"""The lazy exact solver of POT on an instance of ../bonneel/instance.h.

    python pot.py N SEED shared|distinct WRITER

WRITER is the program built from instance.cpp. The time is that of the
complete ot.solve_sample(..., lazy=True) call, from the coordinates and
masses to the sparse plan. solve_sample does not pass n_threads to this
solver, which runs on one thread; the process is bound to one core.
Prints one line that starts with RESULT, followed by a JSON record.
"""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

n, seed, family, writer = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
first = min(os.sched_getaffinity(0))
siblings = set()
for part in Path(f'/sys/devices/system/cpu/cpu{first}/topology/thread_siblings_list').read_text().strip().split(','):
    low, _, high = part.partition('-')
    siblings.update(range(int(low), int(high or low) + 1))
os.sched_setaffinity(0, siblings)

import numpy as np

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, 'instance.bin')
    written = subprocess.run([writer, str(n), str(seed), family, path], check=True, capture_output=True, text=True).stdout
    data = np.fromfile(path, dtype=np.float64)
assert data.size == 6 * n and f' n={n}' in written, written
h = 1469598103934665603
for byte in data.tobytes():  # FNV-1a, as in instance.h
    h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
instance = f'{h:016x}'
assert f'instance={instance} ' in written, (instance, written)
x = np.ascontiguousarray(data[:2 * n].reshape(n, 2))
y = np.ascontiguousarray(data[2 * n:4 * n].reshape(n, 2))
a = data[4 * n:5 * n].copy()
b = data[5 * n:].copy()
del data


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


start = time.perf_counter()
import ot
import scipy

import_seconds = time.perf_counter() - start
baseline = peak()
LIMIT = 10**15  # pivots: never reached, the default of 100 000 is
start = time.perf_counter()
result = ot.solve_sample(x, y, a, b, metric='sqeuclidean', lazy=True, max_iter=LIMIT)
seconds = time.perf_counter() - start
after = peak()

# Not timed: the plan against the marginals, and its cost from the coordinates.
plan = result.sparse_plan.tocoo()
i, j, flow = np.asarray(plan.row), np.asarray(plan.col), np.asarray(plan.data, dtype=np.float64)
marginal = max(float(np.abs(np.bincount(i, weights=flow, minlength=n) - a).max()),
               float(np.abs(np.bincount(j, weights=flow, minlength=n) - b).max()))
difference = x[i] - y[j]
plan_cost = float(np.sum(flow * (difference * difference).sum(axis=1)))
status = str(result.status)
record = dict(pot=ot.__version__, numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
              family=family, n=n, seed=seed, threads=1, cpus_bound=sorted(siblings), instance=instance, seconds=seconds,
              cost=float(result.value), plan_cost=plan_cost, support=int(flow.size), negative_flows=int((flow < 0).sum()),
              marginal_error=marginal, import_seconds=import_seconds, baseline_maxrss_kb=baseline, maxrss_kb=after,
              pot_status=status, solver_status='optimal' if status == 'Converged' else 'stopped')
print('RESULT', json.dumps(record))
sys.exit(0 if status == 'Converged' else 1)
