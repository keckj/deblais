"""Run every DOTmark pair sequentially at one and eight cores on Workstation.

Run in a persistent directory containing DOTmark_1.0.zip, with the published
deblais 1.2.1 wheel installed. The original data archive is available at
https://www.stochastik.math.uni-goettingen.de/DOTmark_1.0.zip.
Each fresh subprocess measures one solve.
A restart skips only cases with an atomically published result in this directory.
"""
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time
import zipfile

ARCHIVE = Path("DOTmark_1.0.zip")
ARCHIVE_SHA256 = "11156bef4a1e1710f5f394271ea24d49e95a7b341d9ee0fa0feda50b43bc8201"
SIZES = (32, 64, 128, 256, 512)
IDS = range(1001, 1011)
RESULTS = Path("results")
INPUTS = Path("inputs")


def publish(path, row):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(row, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def prepare():
    import numpy as np

    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("unexpected DOTmark archive checksum")
    with zipfile.ZipFile(ARCHIVE) as archive:
        groups = sorted({Path(name).parent.name for name in archive.namelist()
                         if name.startswith("Data/") and name.endswith(".csv")})
        if len(groups) != 10:
            raise ValueError(f"expected ten DOTmark classes, found {groups}")
        for group, n, i in itertools.product(groups, SIZES, IDS):
            path = INPUTS / group / f"data{n}_{i}.npy"
            if path.exists():
                continue
            with archive.open(f"Data/{group}/data{n}_{i}.csv") as src:
                image = np.loadtxt(src, delimiter=",", dtype=np.int64)
            if image.shape != (n, n) or image.min() < 0 or image.sum() <= 0:
                raise ValueError(f"invalid input {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".tmp").open("wb") as out:
                np.save(out, image, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
    return groups


def measure(group, side, first, second, threads):
    # OpenMP pins the main thread to its first place when the extension loads.
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != threads:
        raise RuntimeError(f"unexpected worker affinity {cpus}")
    import deblais
    import numpy as np

    if deblais.__version__ != "1.2.1":
        raise RuntimeError("unexpected deblais version")
    a, b = [np.load(INPUTS / group / f"data{side}_{image}.npy") for image in (first, second)]
    total = int(a.sum())
    if b.sum() != total or total <= 0:
        raise ValueError("unbalanced DOTmark inputs")
    a, b = a / total, b / total
    c = time.process_time()
    start = time.perf_counter()
    plan = deblais.solve_grid(a, b, spacing=1 / side, threads=threads)
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - c
    i, j, mass = plan.source.astype(np.int64), plan.target.astype(np.int64), plan.mass
    cost = float((((i // side - j // side)**2 + (i % side - j % side)**2) / side**2) @ mass)
    residuals = [abs(np.bincount(idx, weights=mass, minlength=side**2) - image.ravel())
                 for idx, image in ((i, a), (j, b))]
    err = float(max(r.max() for r in residuals))
    negative = float(-mass[mass < 0].sum())
    valid = (plan.status == "optimal" and err <= 5e-14 and negative == 0
             and math.isclose(cost, plan.cost, rel_tol=1e-10, abs_tol=1e-15))
    return dict(cpus=cpus, status=plan.status, usable=valid, wall_seconds=elapsed, cpu_seconds=cpu,
                peak_memory_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                cost=cost, reported_cost=float(plan.cost), arcs=len(mass),
                marginal_l1=float(max(r.sum() for r in residuals)), marginal_error_max=err,
                negative_mass=negative, host=socket.gethostname(), wheel_module=deblais.__file__)


def campaign():
    groups = prepare()
    RESULTS.mkdir(exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 8:
        raise RuntimeError(f"expected the eight Workstation cores, found {cores}")
    anchors = [("WhiteNoise", n, 1001, 1002) for n in SIZES]
    all_pairs = [(group, n, i, j) for n in SIZES for i, j in itertools.combinations(IDS, 2)
                 for group in groups]
    pairs = dict.fromkeys(anchors + all_pairs)
    assert len(pairs) == 2250
    count = 0
    for (group, n, i, j), t in itertools.product(pairs, (1, 8)):
        path = RESULTS / f"{group}-{n}-{i}-{j}-{t}.json"
        count += 1
        if path.exists():
            continue
        row = {"class": group, "n": n, "first": i, "second": j, "threads": t,
               "host": socket.gethostname(), "timestamp": time.time()}
        env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_PLACES="cores", OMP_PROC_BIND="true",
                   OMP_DYNAMIC="false", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = ["taskset", "-c", ",".join(map(str, cores[:t])), sys.executable, __file__,
               "one", group, *map(str, (n, i, j, t))]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
            if proc.returncode:
                row.update(status="error", exit_code=proc.returncode, usable=False,
                           note=(proc.stderr or proc.stdout)[-2000:])
            else:
                row.update(json.loads(proc.stdout))
        except subprocess.TimeoutExpired:
            row.update(status="timeout", usable=False, limit_seconds=3600)
        publish(path, row)
        if count % 25 == 0 or not row["usable"] or count <= 10:
            print(f"{count}/4500 {path.stem} {row['status']} {row.get('wall_seconds')}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        print(json.dumps(measure(sys.argv[2], *map(int, sys.argv[3:])), allow_nan=False))
    else:
        with open("campaign.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            campaign()
