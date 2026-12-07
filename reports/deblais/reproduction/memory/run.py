"""Peak resident memory of deblais on the instances of instance.h, measured without the driver.

Linux carries the peak resident memory of a process across exec, so a program
started directly from a Python driver never reports less than the driver
occupied: about 15 MB in ../bonneel and 17 MB in ../pot, which is what those
campaigns recorded for deblais on their smallest instances. Here peak.c
starts each program, and the peak it reads from wait4 is that of the program
alone.

Each case is run twice. The first run gives the peak of the record. The second
preloads resident.c, which writes, when the solve has returned, the resident
memory of the process as its page tables give it. Since Linux 6.2 the kernel
counts the resident pages per processor and folds these counts into a total by
batches (two pages per online processor); the peak is taken from that total,
so it is approximate. Where the page tables of the second run hold more than
the peak that the kernel then reports for that same run, that peak is too low
by at least the difference.

One whole AMD EPYC 9655 node. Expected next to this file: include/ (headers of
the deblais release named in the file revision), deblais.cpp and instance.h of
../bonneel, peak.c, resident.c and results/ (created).
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import time

SIZES = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
FAMILIES = ('shared', 'distinct')
SEEDS = (0, 1, 2)
THREADS = (1, 16)
LIMIT = 3600  # seconds allowed to one program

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
kernel, online, page = platform.release(), os.sysconf('SC_NPROCESSORS_ONLN'), os.sysconf('SC_PAGE_SIZE')
revision = (root / 'revision').read_text().strip()
compiler = subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip()
flags = ['-std=c++17', '-O3', '-march=native', '-fopenmp']
with open(root / 'build.lock', 'a') as build_lock:
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    # The name of the binary is computed as in ../bonneel/run.py: the same sources give the same name.
    sources = [root / 'deblais.cpp', root / 'instance.h'] + sorted(p for p in (root / 'include').rglob('*') if p.is_file())
    digest = hashlib.sha256((revision + compiler + ' '.join(flags)).encode() + b''.join(p.read_bytes() for p in sources)).hexdigest()
    binary = root / f'deblais-{digest[:16]}'
    if not binary.exists():
        subprocess.run(['g++', *flags, '-Iinclude', 'deblais.cpp', '-o', 'deblais.new'], check=True)
        os.replace('deblais.new', binary)
    launcher = root / ('peak-' + hashlib.sha256(compiler.encode() + (root / 'peak.c').read_bytes()).hexdigest()[:16])
    if not launcher.exists():
        subprocess.run(['gcc', '-O2', 'peak.c', '-o', 'peak.new'], check=True)
        os.replace('peak.new', launcher)
    preload = root / ('resident-' + hashlib.sha256(compiler.encode() + (root / 'resident.c').read_bytes()).hexdigest()[:16] + '.so')
    if not preload.exists():
        subprocess.run(['gcc', '-O2', '-shared', '-fPIC', 'resident.c', '-o', 'resident.new', '-ldl'], check=True)
        os.replace('resident.new', preload)


def call(args, runenv, key, limit=LIMIT):
    """Run one program through the launcher; return its output, exit code (None after the limit) and peak resident memory."""
    out, err, report = results / f'{key}.stdout', results / f'{key}.stderr', results / f'{key}.peak'
    with open(out, 'w') as so, open(err, 'w') as se:
        run = subprocess.run([str(launcher), str(report), str(limit), *args], env=runenv, stdout=so, stderr=se)
    if run.returncode != 0:
        raise RuntimeError(f'the launcher failed on {key}')
    usage = json.loads(report.read_text())
    text, errors = out.read_text(), err.read_text()
    out.unlink(), err.unlink(), report.unlink()
    return text, errors, None if usage['expired'] else usage['code'] if usage['exited'] else -usage['code'], usage['maxrss_kb']


# The peak recorded for a program that does nothing: what the launcher adds, as far as the kernel counts it.
floor_kb = call(['/bin/true'], env, f'floor-{job}', 60)[3]
if floor_kb > 4096:
    raise RuntimeError(f'the launcher reports {floor_kb} kB for an empty program')
pattern = re.compile(r'threads=(\d+) instance=([0-9a-f]{16}) .*?time=([0-9.eE+-]+)s cost=([0-9.eE+-]+) maxrss_kb=(\d+) (\w+)\s*$')
for n in SIZES:
    for family in FAMILIES:
        for seed in SEEDS:
            for threads in THREADS:
                key = f'deblais-{family}-{n}-{seed}-{threads}'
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
                    text, error, code, maxrss_kb = call([str(binary), str(n), str(seed), family], runenv, key)
                    row = dict(kind='deblais', family=family, n=n, seed=seed, threads=threads, job=job, host=host, cpu=cpu, compiler=compiler,
                               flags=' '.join(flags), cpus_allowed=allowed, node_memory_bytes=memory_bytes, kernel=kernel,
                               online_cpus=online, page_bytes=page, revision=revision,
                               benchmark_id=binary.name, start=start, wall=time.time() - start, output=text[-1200:],
                               stderr=error[-1200:], returncode=code, maxrss_kb=maxrss_kb, floor_maxrss_kb=floor_kb)
                    match = pattern.search(text)
                    if match:
                        row.update(reported_threads=int(match[1]), instance=match[2], seconds=float(match[3]), cost=float(match[4]),
                                   reported_maxrss_kb=int(match[5]), solver_status=match[6])
                    # The second run, with the reading of the page tables.
                    written = results / f'{key}.resident'
                    text, error, again, maxrss_kb = call([str(binary), str(n), str(seed), family],
                                                         dict(runenv, LD_PRELOAD=str(preload), RESIDENT_REPORT=str(written)), f'{key}-check')
                    check = pattern.search(text)
                    same = bool(match and check and again == 0 and written.exists() and check.group(1, 2, 6) == match.group(1, 2, 6)
                                and abs(float(check[4]) - float(match[4])) <= 1e-12 * abs(float(match[4])))
                    if same:
                        row.update(check_maxrss_kb=maxrss_kb, **{f'check_{name}': value for name, value in json.loads(written.read_text()).items()})
                        written.unlink()
                    row['status'] = ('timeout' if code is None else 'ok' if same and code == 0 and match[6] == 'optimal'
                                     and int(match[1]) == threads else 'error')
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(row) + '\n')
                    temporary.replace(path)
                    print('DONE', key, row['status'], row['maxrss_kb'], flush=True)
