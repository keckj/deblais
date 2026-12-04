"""Solve one DOTmark pair with the instrumented deblais 1.2.1 build and print its statistics.

Run from the campaign directory: diag/venv/bin/python diag/solve.py N GROUP FIRST SECOND THREADS
The solver statistics (DEBLAIS_LEVEL_STATS, DEBLAIS_DD_STATS) go to stderr.
"""
import os
import sys
import time

import numpy as np
import deblais

n, group, first, second, threads = sys.argv[1:]
n, threads = int(n), int(threads)
a, b = [np.fromfile(f"data/Data/{group}/data{n}_{i}.bin", dtype=np.int64) for i in (first, second)]
total = int(a.sum())
aa, bb = (a / total).reshape(n, n), (b / total).reshape(n, n)
print(f"pid {os.getpid()} cpus {sorted(os.sched_getaffinity(0))} nonzero {np.count_nonzero(a)} {np.count_nonzero(b)}", flush=True)
t = time.perf_counter()
p = deblais.solve_grid(aa, bb, spacing=1 / n, threads=threads)
print(f"seconds {time.perf_counter() - t:.3f} status {p.status} cost {p.cost!r} arcs {len(p.mass)}", flush=True)
print(p.stats, flush=True)
