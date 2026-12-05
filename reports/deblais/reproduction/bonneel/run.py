"""deblais against Bonneel's network simplex on the instances of instance.h.

One worker per whole AMD EPYC 9655 node; several workers share the queue
through lock files, and a finished measurement is never repeated. Expected
next to this file: include/ (headers of the deblais release named in the
file revision), reference/ (network_simplex_simple.h and
full_bipartitegraph.h) and results/ (created).
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

SIZES = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
FAMILIES = ('shared', 'distinct')
SEEDS = (0, 1, 2)
THREADS = (1, 16)
LIMIT = 4 * 3600  # seconds allowed to one program

root = Path(__file__).resolve().parent
os.chdir(root)
results = root / 'results'
results.mkdir(exist_ok=True)
env = dict(os.environ, OMP_DYNAMIC='FALSE', OMP_PLACES='cores')
job = env.get('OAR_JOB_ID', '')
host = socket.gethostname()
cpu = Path('/proc/cpuinfo').read_text().split('model name', 1)[1].splitlines()[0].strip(': \t')
if '9655' not in cpu:
    raise RuntimeError(f'unexpected cpu: {cpu}')
allowed = len(os.sched_getaffinity(0))
if allowed < 192:
    raise RuntimeError(f'whole node expected, affinity allows only {allowed} CPUs')
memory_bytes = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
revision = (root / 'revision').read_text().strip()
compiler = subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip()
flags = ['-std=c++17', '-O3', '-march=native', '-fopenmp']
include = {'deblais': 'include', 'bonneel': 'reference'}
binaries = {}
with open(root / 'build.lock', 'a') as build_lock:
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    for name in include:
        sources = [root / f'{name}.cpp', root / 'instance.h'] + sorted(p for p in (root / include[name]).rglob('*') if p.is_file())
        digest = hashlib.sha256((revision + compiler + ' '.join(flags)).encode() + b''.join(p.read_bytes() for p in sources)).hexdigest()
        binary = root / f'{name}-{digest[:16]}'
        if not binary.exists():
            subprocess.run(['g++', *flags, f'-I{include[name]}', f'{name}.cpp', '-o', f'{name}.new'], check=True)
            os.replace(f'{name}.new', binary)
        binaries[name] = binary

pattern = re.compile(r'threads=(\d+) instance=([0-9a-f]{16}) .*?(?:setup=([0-9.eE+-]+)s )?time=([0-9.eE+-]+)s cost=([0-9.eE+-]+) maxrss_kb=(\d+) (\w+)\s*$')
for n in SIZES:
    for family in FAMILIES:
        for seed in SEEDS:
            for threads in THREADS:
                for kind in ('deblais', 'bonneel'):
                    key = f'{kind}-{family}-{n}-{seed}-{threads}'
                    path = results / f'{key}.json'
                    with open(results / f'{key}.lock', 'a') as claim:
                        try:
                            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if path.exists():
                            continue
                        runenv = dict(env, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND='close' if threads == 16 else 'spread')
                        start = time.time()
                        print('START', key, host, flush=True)
                        try:
                            run = subprocess.run([str(binaries[kind]), str(n), str(seed), family], env=runenv, capture_output=True, text=True, timeout=LIMIT)
                            text, error, code = run.stdout, run.stderr, run.returncode
                        except subprocess.TimeoutExpired as expired:
                            text, error, code = str(expired.stdout or ''), str(expired.stderr or ''), None
                        row = dict(kind=kind, family=family, n=n, seed=seed, threads=threads, job=job, host=host, cpu=cpu, compiler=compiler,
                                   flags=' '.join(flags), cpus_allowed=allowed, node_memory_bytes=memory_bytes, revision=revision,
                                   benchmark_id=binaries[kind].name, start=start, wall=time.time() - start, output=text[-1200:],
                                   stderr=error[-1200:], returncode=code)
                        match = pattern.search(text)
                        if match:
                            row.update(reported_threads=int(match[1]), instance=match[2], seconds=float(match[4]), cost=float(match[5]),
                                       maxrss_kb=int(match[6]), solver_status=match[7])
                            if match[3]:
                                row['setup_seconds'] = float(match[3])
                        row['status'] = ('timeout' if code is None else 'ok' if match and code == 0 and match[7] == 'optimal'
                                         and int(match[1]) == threads else 'error')
                        temporary = path.with_suffix('.tmp')
                        temporary.write_text(json.dumps(row) + '\n')
                        temporary.replace(path)
                        print('DONE', key, row['status'], row.get('seconds'), flush=True)
