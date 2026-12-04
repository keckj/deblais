"""Time one DOTmark solve with whichever deblais the interpreter imports, like ../one.py.

Run: VENV/bin/python diag/ab.py N GROUP FIRST SECOND THREADS
Prints the version and the wall time of the solve_grid call.
"""
import sys
import time

import numpy as np
import deblais

n, group, first, second, threads = sys.argv[1:]
n, threads = int(n), int(threads)
a, b = [np.fromfile(f"data/Data/{group}/data{n}_{i}.bin", dtype=np.int64) for i in (first, second)]
total = int(a.sum())
aa, bb = (a / total).reshape(n, n), (b / total).reshape(n, n)
t = time.perf_counter()
p = deblais.solve_grid(aa, bb, spacing=1 / n, threads=threads)
print(deblais.__version__, time.perf_counter() - t, p.status, flush=True)
