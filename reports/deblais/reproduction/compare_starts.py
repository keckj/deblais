"""Compare public initialization paths on the 4,096-point manuscript instance."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys
import time

import deblais
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelnet_cpu import load_points

parser = argparse.ArgumentParser()
parser.add_argument("assets", type=Path)
args = parser.parse_args()
if len(os.sched_getaffinity(0)) != 1:
    raise SystemExit("Pin the process to a single logical CPU.")
backend = next(Path(deblais.__file__).parent.glob("_core*.so"))
digest = hashlib.sha256(backend.read_bytes()).hexdigest()
n = 4096
x = load_points(args.assets, "chair", n, 0)
y = load_points(args.assets, "toilet", n, 1)
a = np.full(n, 1 / n, dtype=np.float32)
writer = csv.writer(sys.stdout)
writer.writerow(["method", "rep", "seconds", "start_seconds", "pivots", "passes",
                 "levels", "local_problems", "auction_bids", "primal", "max_violation", "binary_sha256",
                 "dual", "absolute_gap", "max_marginal_rel"])
methods = ["simplex", "multiscale", "decomposition"]
for method in methods:
    deblais.solve(x, y, a, a, method=method, threads=1)
for rep in range(3):
    for method in methods[rep:] + methods[:rep]:
        start = time.perf_counter()
        plan = deblais.solve(x, y, a, a, method=method, threads=1)
        elapsed = time.perf_counter() - start
        assert plan.status == "optimal" and plan.method == method
        assert len(plan.mass) == n and np.all(plan.mass == 1 / n)
        assert len(np.unique(plan.source)) == n and len(np.unique(plan.target)) == n
        worst = max(np.max(plan.f[i:i+32, None] + plan.g - cdist(x[i:i+32], y, "sqeuclidean"))
                    for i in range(0, n, 32))
        xx, yy = x[plan.source].astype(float), y[plan.target].astype(float)
        primal = float(np.mean(np.sum((xx - yy) ** 2, axis=1)))
        dual = float(np.mean(plan.f) + np.mean(plan.g))
        gap = abs(primal - dual)
        marginal_error = max(float(np.max(abs(n * np.bincount(indices, weights=plan.mass, minlength=n) - 1)))
                             for indices in (plan.source, plan.target))
        assert worst < 1e-12 and gap < 1e-12 and marginal_error == 0
        stats = plan.stats
        writer.writerow([method, rep + 1, elapsed, stats["seconds_start"], stats["pivots"],
                         stats["passes"], stats["levels"], stats["local_problems"],
                         stats["auction_bids"], primal, worst, digest, dual, gap, marginal_error])
        sys.stdout.flush()
