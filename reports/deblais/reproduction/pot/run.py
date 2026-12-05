"""deblais against the lazy exact solver of POT on the instances of ../bonneel/instance.h.

One worker per whole AMD EPYC 9655 node; several workers share the queue
through lock files, and a finished measurement is never repeated. Expected
next to this file: include/ (headers of the deblais release named in the
file revision), venv/ (a Python environment that holds exactly the packages
of requirements.txt) and results/ (created). deblais runs on one and on
sixteen threads; the lazy solver of POT has no thread parameter and runs on
one.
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
CASES = (('deblais', 1), ('deblais', 16), ('pot', 1))
LIMIT = 12 * 3600  # seconds allowed to one program

root = Path(__file__).resolve().parent
os.chdir(root)
results = root / 'results'
results.mkdir(exist_ok=True)
env = dict(os.environ, OMP_DYNAMIC='FALSE', OMP_PLACES='cores', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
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
python = root / 'venv/bin/python'
requirements = (root / 'requirements.txt').read_bytes()
wanted = sorted(l.split()[0].lower() for l in requirements.decode().splitlines() if l and not l.startswith('#'))
frozen = sorted(l.lower() for l in subprocess.check_output([str(python), '-m', 'pip', 'list', '--format=freeze', '--exclude', 'pip'],
                                                           text=True).split())
if frozen != wanted:
    raise RuntimeError(f'venv holds {frozen}, requirements.txt lists {wanted}')
shared = [root.parent / 'bonneel/instance.h']
programs = {  # name: (source, include directory, other files that identify the program)
    'deblais': (root.parent / 'bonneel/deblais.cpp', 'include', sorted(p for p in (root / 'include').rglob('*') if p.is_file())),
    'instance': (root / 'instance.cpp', '.', []),
}
binaries = {}
with open(root / 'build.lock', 'a') as build_lock:
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    for name, (source, include, others) in programs.items():
        digest = hashlib.sha256((revision + compiler + ' '.join(flags)).encode()
                                + b''.join(p.read_bytes() for p in [source, *shared, *others])).hexdigest()
        binary = root / f'{name}-{digest[:16]}'
        if not binary.exists():
            subprocess.run(['g++', *flags, f'-I{include}', str(source), '-o', f'{name}.new'], check=True)
            os.replace(f'{name}.new', binary)
        binaries[name] = binary
identity = {
    'deblais': binaries['deblais'].name,
    'pot': 'pot-' + hashlib.sha256(binaries['instance'].name.encode() + (root / 'pot.py').read_bytes() + requirements).hexdigest()[:16],
}

pattern = re.compile(r'threads=(\d+) instance=([0-9a-f]{16}) .*?time=([0-9.eE+-]+)s cost=([0-9.eE+-]+) maxrss_kb=(\d+) (\w+)\s*$')
for n in SIZES:
    for family in FAMILIES:
        for seed in SEEDS:
            for kind, threads in CASES:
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
                    command = ([str(binaries['deblais']), str(n), str(seed), family] if kind == 'deblais'
                               else [str(python), 'pot.py', str(n), str(seed), family, str(binaries['instance'])])
                    start = time.time()
                    print('START', key, host, flush=True)
                    try:
                        run = subprocess.run(command, env=runenv, capture_output=True, text=True, timeout=LIMIT)
                        text, error, code = run.stdout, run.stderr, run.returncode
                    except subprocess.TimeoutExpired as expired:
                        text, error, code = str(expired.stdout or ''), str(expired.stderr or ''), None
                    row = dict(kind=kind, family=family, n=n, seed=seed, threads=threads, job=job, host=host, cpu=cpu, compiler=compiler,
                               flags=' '.join(flags), cpus_allowed=allowed, node_memory_bytes=memory_bytes, revision=revision,
                               benchmark_id=identity[kind], limit_seconds=LIMIT, start=start, wall=time.time() - start,
                               output=text[-1500:], stderr=error[-1200:], returncode=code)
                    parsed = False
                    if kind == 'deblais':
                        match = pattern.search(text)
                        if match:
                            parsed = True
                            row.update(reported_threads=int(match[1]), instance=match[2], seconds=float(match[3]), cost=float(match[4]),
                                       maxrss_kb=int(match[5]), solver_status=match[6])
                    elif 'RESULT ' in text:
                        record = json.loads(text.rsplit('RESULT ', 1)[1])
                        parsed = record['family'] == family and record['n'] == n and record['seed'] == seed
                        row.update({k: v for k, v in record.items() if k not in ('family', 'n', 'seed', 'threads')},
                                   reported_threads=record['threads'])
                    row['status'] = ('timeout' if code is None else 'ok' if parsed and code == 0 and row['solver_status'] == 'optimal'
                                     and row['reported_threads'] == threads else 'error')
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(row) + '\n')
                    temporary.replace(path)
                    print('DONE', key, row['status'], row.get('seconds'), flush=True)
