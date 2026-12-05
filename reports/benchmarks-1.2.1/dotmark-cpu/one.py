"""Child process for one DOTmark solve. The campaign sets the CPU affinity before imports.

Usage: python one.py METHOD N CLASS FIRST SECOND THREADS
Prints one JSON object on its last line.
"""
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path.cwd()
method, n, group, first, second, threads = sys.argv[1:]
n, threads = int(n), int(threads)
inputs = [ROOT / f"data/Data/{group}/data{n}_{i}.bin" for i in (first, second)]
a, b = [np.fromfile(f, dtype=np.int64) for f in inputs]
assert len(a) == n * n and len(b) == n * n
assert len(os.sched_getaffinity(0)) == threads, os.sched_getaffinity(0)
assert a.sum() == b.sum() and a.sum() > 0 and a.min() >= 0 and b.min() >= 0
total = int(a.sum())
# An address-space bound keeps the dense solvers from taking the node down.
bound = int(os.environ["DOTMARK_MEMORY_BYTES"])
resource.setrlimit(resource.RLIMIT_AS, (bound, bound))
if method == "network_simplex":
    cells = int(np.count_nonzero(a)) * int(np.count_nonzero(b))
    if cells * 8 > bound:
        print(json.dumps(dict(status="memory_limit", min_cost_bytes=cells * 8, limit_bytes=bound)))
        sys.exit()


def cpu_time():
    tasks = [resource.getrusage(s) for s in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(r.ru_utime + r.ru_stime for r in tasks)


def measure(arcs, cols, mass):
    i, j = arcs.astype(np.int64), cols.astype(np.int64)
    raw = (((i // n - j // n) ** 2 + (i % n - j % n) ** 2) / n**2) @ mass
    dr = abs(np.bincount(i, weights=mass, minlength=n * n) - a / total)
    dc = abs(np.bincount(j, weights=mass, minlength=n * n) - b / total)
    return dict(cost=float(raw), arcs=len(mass), marginal_l1=float(max(dr.sum(), dc.sum())),
                marginal_inf=float(max(dr.max(), dc.max())),
                negative_mass=float(-mass[mass < 0].sum()))


if method == "deblais":
    import deblais

    assert deblais.__version__ == "1.2.3", deblais.__version__
    aa, bb = (a / total).reshape(n, n), (b / total).reshape(n, n)
    c = cpu_time()
    t = time.perf_counter()
    p = deblais.solve_grid(aa, bb, spacing=1 / n, threads=threads)
    seconds = time.perf_counter() - t
    cpu = cpu_time() - c
    row = dict(version=deblais.__version__, solver_status=p.status, reported_cost=float(p.cost),
               **measure(p.source, p.target, p.mass))
    row["validated"] = bool(
        p.status == "optimal" and row["marginal_inf"] <= 5e-14 and row["negative_mass"] == 0
        and math.isclose(row["cost"], row["reported_cost"], rel_tol=1e-10, abs_tol=1e-15))
else:
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as tmp:
        tmp = Path(tmp)
        path = tmp / "plan"
        if method == "shielding":
            cmd = [ROOT / "tools/r-env/bin/Rscript", ROOT / "cpu/shield.R", str(n), *inputs, path]
        elif method == "matryoshka":
            data = tmp / f"OF2_{group}_1_{n}_1_{n}_{n}_{n}_{first}{second}.txt"
            with data.open("w") as h:
                print(n * n, n * n, 2, file=h)
                np.savetxt(h, a[None], fmt="%d")
                np.savetxt(h, b[None], fmt="%d")
            # The README of MatryoshkaIIO prescribes a build with MYEPS = 1e-12 at side 512.
            iio = ROOT / ("bin/iio512" if n == 512 else "src/MatryoshkaIIO/bin/iio")
            cmd = [iio, data,
                   ROOT / "src/MatryoshkaIIO/cfgs/matryiio4dtmrk.cfg"]
        else:
            cmd = [ROOT / "bin" / method, str(n), *inputs, path]
        c = cpu_time()
        t = time.perf_counter()
        run = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        seconds = time.perf_counter() - t
        cpu = cpu_time() - c
        if run.returncode:
            text = (run.stderr or run.stdout)[-1500:]
            memory = "bad_alloc" in text or "cannot allocate" in text
            print(json.dumps(dict(status="memory_limit" if memory else "error", exit=run.returncode,
                                  seconds=seconds, limit_bytes=bound, error=text)))
            sys.exit()
        if method == "matryoshka":
            i, j, mass = np.loadtxt(tmp / "transport.tsv", ndmin=2).T
            mass = mass / total
        elif method == "shielding":
            i, j, mass = np.fromfile(path, dtype=np.float64).reshape(-1, 3).T
        else:
            plan = np.fromfile(path, dtype=[("i", "i4"), ("j", "i4"), ("w", "f8")])
            i, j, mass = plan["i"], plan["j"], plan["w"]
        row = measure(i, j, mass)
ram_used = max(resource.getrusage(r).ru_maxrss
               for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
print(json.dumps(dict(status="returned", seconds=seconds, cpu_seconds=cpu, peak_rss_kib=ram_used,
                      **row), allow_nan=False))
