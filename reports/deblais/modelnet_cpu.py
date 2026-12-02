"""Usage: taskset -c 3 python3 modelnet_cpu.py /path/to/HALO/examples/assets"""
import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import deblais
import numpy as np
from scipy.spatial.distance import cdist


def load_points(assets, name, n, seed):
    with np.load(assets / f"{name}_0001_points_65536.npz") as data:
        points = data["points"]
    if n < len(points):
        indices = np.random.default_rng(seed).choice(len(points), n, replace=False)
        points = points[np.sort(indices)]
    return np.ascontiguousarray(points)


def solve(x, y):
    mass = np.full(len(x), 1 / len(x), dtype=np.float32)
    start = time.perf_counter()
    plan = deblais.solve(x, y, mass, mass, p=2, threads=1)
    return time.perf_counter() - start, plan


def run(assets, audit_file=None):
    if len(os.sched_getaffinity(0)) != 1:
        raise SystemExit("Pin the process to one logical CPU with taskset.")
    for name in ("chair", "toilet"):
        path = assets / f"{name}_0001_points_65536.npz"
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), file=sys.stderr)
    print("deblais", deblais.__version__, "CPU", os.sched_getaffinity(0), file=sys.stderr)
    solve(load_points(assets, "chair", 512, 0), load_points(assets, "toilet", 512, 1))
    writer = csv.writer(sys.stdout)
    writer.writerow(["n", "seconds_1", "seconds_2", "seconds_3", "median_s", "primal",
                     "dual", "max_relative_marginal_error", "max_dual_violation", "arcs"])
    audit = None
    if audit_file is not None:
        audit = csv.writer(audit_file)
        audit.writerow(["n", "method", "check_seconds", "binary_sha256"])
        extension = next(Path(deblais.__file__).parent.glob("_core*.so"))
        digest = hashlib.sha256(extension.read_bytes()).hexdigest()
    for n in (512, 4096, 16384, 65536):
        x = load_points(assets, "chair", n, 0)
        y = load_points(assets, "toilet", n, 1)
        seconds = []
        for _ in range(3):
            elapsed, plan = solve(x, y)
            assert plan.status == "optimal"
            seconds.append(elapsed)
        check_start = time.perf_counter()
        x, y = x.astype(float), y.astype(float)
        marginal = max(np.max(np.abs(n * np.bincount(ids, weights=plan.mass, minlength=n) - 1))
                       for ids in (plan.source, plan.target))
        primal = np.sum(plan.mass * np.sum((x[plan.source]-y[plan.target])**2, axis=1))
        dual = np.mean(plan.f) + np.mean(plan.g)
        worst = max(np.max(plan.f[i:i+32, None] + plan.g - cdist(x[i:i+32], y, "sqeuclidean"))
                    for i in range(0, n, 32))
        assert marginal == 0 and len(plan.mass) == n and np.all(plan.mass > 0)
        assert worst < 1e-12 and abs(primal-dual) < 1e-12
        check_seconds = time.perf_counter() - check_start
        if audit is not None:
            audit.writerow([n, plan.method, check_seconds, digest])
            audit_file.flush()
        writer.writerow([n, *seconds, np.median(seconds), primal, dual, marginal, worst, len(plan.mass)])
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    parser.add_argument("--audit-file", type=argparse.FileType("w"),
                        help="write timings of the independent final-plan checks to a separate CSV")
    args = parser.parse_args()
    run(args.assets, args.audit_file)
