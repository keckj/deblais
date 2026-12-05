"""DOTmark CPU campaign on exclusive cluster nodes, one solve at a time per node.

Several jobs share the working directory and draw cases from the same queue.
A case is claimed by creating claims/KEY exclusively and is finished when
results/KEY.json is published atomically, so any job can resume the campaign.

Cases
  deblais 1.2.3: the 2,250 DOTmark pairs (10 classes, 45 pairs, 5 sides).
  gridot, network_simplex, bspot, matryoshka, shielding: the 450 pairs at
  side 32, and images 1001-1002 of the 10 classes at sides 64 to 512.
  Every case runs on 1 and on 16 physical cores. With --groups a job takes
  only the cases of the listed classes; one job per class runs every
  program on a pair on the same node.

Rules
  A solve is stopped after LIMIT seconds (status timeout).
  An external solver skips a side when it did not return on a smaller side
  of the same pair and thread count, or after two timeouts at that side and
  thread count on other classes.

Usage (from the working directory): python cpu/campaign.py --deadline EPOCH [--groups G,...]
"""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import zipfile

ROOT = Path.cwd()
RESULTS, CLAIMS = ROOT / "results", ROOT / "claims"
ARCHIVE = ROOT / "data/DOTmark_1.0.zip"
GROUPS = ["CauchyDensity", "ClassicImages", "GRFmoderate", "GRFrough", "GRFsmooth", "LogGRF",
          "LogitGRF", "MicroscopyImages", "Shapes", "WhiteNoise"]
SIDES = (32, 64, 128, 256, 512)
PAIRS = list(itertools.combinations(range(1001, 1011), 2))
EXTERNAL = ("gridot", "network_simplex", "bspot", "matryoshka", "shielding")
THREADS = (1, 16)
LIMIT = 3600
STALE = LIMIT + 900
FIELDS = ("method", "n", "group", "first", "second", "threads")


def cases():
    out = []
    for n in SIDES:
        for (i, j), group in itertools.product(PAIRS, GROUPS):
            methods = ["deblais"]
            if n == 32 or (i, j) == (1001, 1002):
                methods += EXTERNAL
            for method, t in itertools.product(methods, THREADS):
                out.append((method, n, group, i, j, t))
    return out


def name(key):
    return "-".join(map(str, key))


def expected_seconds(method, n):
    if method == "deblais":
        return {512: 300, 256: 60}.get(n, 20)
    return {32: 60, 64: 300}.get(n, LIMIT + 60)


CACHE = {}


def refresh():
    """Load the results published since the last call. Published results never change."""
    for entry in os.listdir(RESULTS):
        if entry.endswith(".json") and entry[:-5] not in CACHE:
            CACHE[entry[:-5]] = json.loads((RESULTS / entry).read_text())


def read(key):
    return CACHE.get(name(key))


def publish(key, row):
    path = RESULTS / f"{name(key)}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        json.dump(row, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def claim(key):
    path = CLAIMS / name(key)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - path.stat().st_mtime < STALE:
                return False
            path.unlink()
        except FileNotFoundError:
            pass
        return claim(key)
    os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.time()}\n".encode())
    os.close(fd)
    if (RESULTS / f"{name(key)}.json").exists():
        path.unlink(missing_ok=True)
        return False
    return True


def blocked(key, timeouts):
    """None when the case can run, 'wait' when it depends on unfinished cases, else a reason."""
    method, n, group, i, j, t = key
    if method == "deblais":
        return None
    for smaller in SIDES[:SIDES.index(n)]:
        if smaller != 32 or (i, j) == (1001, 1002):
            row = read((method, smaller, group, i, j, t))
            if row is None:
                return "wait"
            if row["status"] != "returned":
                return f"no result at side {smaller}: {row['status']}"
    others = [g for g in timeouts.get((method, n, t), ()) if g != group]
    if len(others) >= 2:
        return f"timeouts at side {n} on {', '.join(sorted(others))}"
    return None


def masks():
    """Sixteen physical cores of one NUMA node, skipping its first eight cores when possible."""
    info = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], text=True,
                                   env=dict(os.environ, LC_ALL="C"))
    allowed = os.sched_getaffinity(0)
    cores = {}
    for line in info.splitlines():
        if not line.startswith("#"):
            cpu, core, sock, node = map(int, line.split(","))
            if cpu in allowed:
                cores.setdefault(core, (cpu, sock, node))
    domains = {}
    for core in sorted(cores):
        cpu, sock, node = cores[core]
        domains.setdefault((sock, node), []).append(cpu)
    first = next(cpus for cpus in domains.values() if len(cpus) >= 16)
    cpus = first[8:24] if len(first) >= 24 else first[:16]
    return {1: cpus[:1], 16: cpus}


def prepare():
    import numpy as np

    with zipfile.ZipFile(ARCHIVE) as archive:
        for entry in archive.namelist():
            if entry.startswith("Data/") and entry.endswith(".csv"):
                out = ROOT / "data" / Path(entry).with_suffix(".bin")
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as f:
                        values = np.loadtxt(f, delimiter=",", dtype=np.int64)
                    tmp = out.with_suffix(f".{os.getpid()}.tmp")
                    values.tofile(tmp)
                    tmp.replace(out)


def run(key, cpus, memory):
    method, n, group, i, j, t = key
    env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_PLACES="cores", OMP_PROC_BIND="spread",
               OMP_DYNAMIC="false", OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t),
               DOTMARK_MEMORY_BYTES=str(memory))
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), sys.executable, str(ROOT / "cpu/one.py"),
           *map(str, key)]
    start = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=LIMIT)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return dict(status="timeout", limit_seconds=LIMIT, started=start)
    if proc.returncode:
        return dict(status="error", exit=proc.returncode, error=(err or out)[-1500:], started=start)
    return dict(json.loads(out.strip().splitlines()[-1]), started=start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--only", choices=("deblais", "external"))
    parser.add_argument("--groups", type=lambda v: v.split(","))
    args = parser.parse_args()
    for path in (RESULTS, CLAIMS, ROOT / "scratch", ROOT / "logs"):
        path.mkdir(exist_ok=True)
    with open(ROOT / "logs/prepare.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()
    cpus = masks()
    pages = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    memory = pages * 9 // 10
    host = socket.gethostname()
    print(host, "masks", cpus, "memory bound", memory, flush=True)
    todo = cases()
    if args.only == "deblais":
        todo = [k for k in todo if k[0] == "deblais"]
    elif args.only == "external":
        todo = [k for k in todo if k[0] != "deblais"]
    if args.groups:
        assert set(args.groups) <= set(GROUPS), args.groups
        todo = [k for k in todo if k[2] in args.groups]
    while True:
        refresh()
        timeouts = {}
        for row in CACHE.values():
            if row["status"] == "timeout":
                timeouts.setdefault((row["method"], row["n"], row["threads"]), set()).add(row["group"])
        remaining = [k for k in todo if name(k) not in CACHE]
        if not remaining:
            print("campaign complete", flush=True)
            return
        feasible = [k for k in remaining if args.deadline - time.time() >= expected_seconds(k[0], k[1])]
        if not feasible:
            print("deadline reached,", len(remaining), "cases left", flush=True)
            return
        ran = False
        for key in feasible:
            reason = blocked(key, timeouts)
            if reason == "wait" or not claim(key):
                continue
            row = dict(zip(FIELDS, key), host=host, cpus=cpus[key[5]])
            if reason:
                row.update(status="skipped", reason=reason)
            else:
                row.update(run(key, cpus[key[5]], memory))
            publish(key, row)
            (CLAIMS / name(key)).unlink(missing_ok=True)
            print(time.strftime("%H:%M:%S"), name(key), row["status"], row.get("seconds"),
                  flush=True)
            ran = True
            break
        if not ran:
            time.sleep(30)

if __name__ == "__main__":
    main()
