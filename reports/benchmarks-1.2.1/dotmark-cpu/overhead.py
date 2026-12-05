"""Fixed costs included in the external solver timings of one.py.

Run from the campaign directory on a node of the campaign:
    venv/bin/python cpu/overhead.py > logs/overhead-JOB.csv
Times, as one.py does (perf_counter around subprocess.run, with the environment
of campaign.py and the address-space bound that one.py sets on itself and its
children inherit), 20 times each, pinned to one core and to sixteen cores as in
campaign.py:
  process            a process that does nothing;
  gridot, network_simplex, bspot, matryoshka, shielding_side2
                     the complete call of each solver on a 2 x 2 image pair of
                     unit masses: start-up, reading the images, solving a
                     trivial instance and writing the plan;
  rscript_transport  Rscript loading the transport package and nothing else;
  shielding_side32   the complete shield.R call on CauchyDensity 1001-1002.
Then, 100 times each and interleaved, the complete bspot and gridot calls on
CauchyDensity 1001-1002 at side 32 with the program, both images and the plan
in the campaign directory, as in one.py (commands *_side32_home), and with all
three copied to /tmp (commands *_side32_tmp); stderr names the file system
type of each. Each row gives the median, minimum, maximum and 90th percentile
of the elapsed times and the median CPU time of the child process.
A command that fails is reported on stderr and has no row.
"""
import os
from pathlib import Path
import resource
import statistics as st
import subprocess
import sys
import tempfile
import time

import numpy as np
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign import masks  # noqa: E402

ROOT = Path.cwd()
work = Path(tempfile.mkdtemp(dir=ROOT / 'scratch'))
ones = [work / f'ones{i}.bin' for i in (1, 2)]
for path in ones:
    np.ones(4, dtype=np.int64).tofile(path)
with (work / 'OF2_Trivial_1_2_1_2_2_2_12.txt').open('w') as h:
    print(4, 4, 2, file=h)
    print('1 1 1 1', file=h)
    print('1 1 1 1', file=h)
images = [str(ROOT / f'data/Data/CauchyDensity/data32_{i}.bin') for i in (1001, 1002)]
rscript = str(ROOT / 'tools/r-env/bin/Rscript')
COMMANDS = {
    'process': ['/bin/true'],
    **{m: [str(ROOT / 'bin' / m), '2', *map(str, ones), str(work / 'plan')]
       for m in ('gridot', 'network_simplex', 'bspot')},
    'matryoshka': [str(ROOT / 'src/MatryoshkaIIO/bin/iio'), str(work / 'OF2_Trivial_1_2_1_2_2_2_12.txt'),
                   str(ROOT / 'src/MatryoshkaIIO/cfgs/matryiio4dtmrk.cfg')],
    'shielding_side2': [rscript, str(ROOT / 'cpu/shield.R'), '2', *map(str, ones), str(work / 'plan')],
    'rscript_transport': [rscript, '-e', 'suppressPackageStartupMessages(library(transport))'],
    'shielding_side32': [rscript, str(ROOT / 'cpu/shield.R'), '32', *images, str(work / 'plan')],
}
bound = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') * 9 // 10
resource.setrlimit(resource.RLIMIT_AS, (bound, bound))
# The same side-32 call with its files in the campaign directory or in /tmp.
memory = Path(tempfile.mkdtemp(dir='/tmp'))
PLACES = {'home': (ROOT / 'bin', ROOT / 'data/Data/CauchyDensity', ROOT / 'scratch'),
          'tmp': (memory, memory, memory)}
for m in ('bspot', 'gridot'):
    shutil.copy(ROOT / 'bin' / m, memory / m)
for i in (1001, 1002):
    shutil.copy(ROOT / f'data/Data/CauchyDensity/data32_{i}.bin', memory / f'data32_{i}.bin')
mounts = [line.split() for line in Path('/proc/mounts').read_text().splitlines()]
for place, (_, _, scratch) in PLACES.items():
    mount = max((m for m in mounts if str(scratch.resolve()).startswith(m[1])), key=lambda m: len(m[1]))
    print(f'{place}: {scratch} is on a {mount[2]} file system', file=sys.stderr)


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def timed(cmd, env, cwd):
    c = child_cpu()
    start = time.perf_counter()
    done = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=600)
    return done, time.perf_counter() - start, child_cpu() - c


def row(name, threads, times, cpu):
    times = sorted(times)
    print(f'{name},{threads},{len(times)},{st.median(times):.6f},{times[0]:.6f},{times[-1]:.6f},'
          f'{st.quantiles(times, n=10)[-1]:.6f},{st.median(cpu):.6f}', flush=True)


print('command,threads,runs,median_seconds,min_seconds,max_seconds,p90_seconds,median_cpu_seconds')
for threads, cpus in sorted(masks().items()):
    os.sched_setaffinity(0, cpus)
    t = str(threads)
    env = dict(os.environ, OMP_NUM_THREADS=t, OMP_PLACES='cores', OMP_PROC_BIND='spread',
               OMP_DYNAMIC='false', OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t)
    for name, cmd in COMMANDS.items():
        times, cpu = [], []
        for run in range(21):  # the first run warms the file cache
            done, elapsed, used = timed(cmd, env, work)
            if done.returncode:
                print(name, threads, 'exit', done.returncode, (done.stderr or done.stdout)[-300:],
                      file=sys.stderr, flush=True)
                break
            if run:
                times.append(elapsed)
                cpu.append(used)
        else:
            row(name, threads, times, cpu)
    times, cpu = {}, {}
    for run in range(101):
        for m in ('bspot', 'gridot'):
            for place, (program, images, scratch) in PLACES.items():
                with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                    cmd = [str(program / m), '32', *(str(images / f'data32_{i}.bin') for i in (1001, 1002)),
                           str(Path(tmp) / 'plan')]
                    done, elapsed, used = timed(cmd, env, tmp)
                assert done.returncode == 0, done.stderr
                if run:
                    times.setdefault((m, place), []).append(elapsed)
                    cpu.setdefault((m, place), []).append(used)
    for (m, place), v in times.items():
        row(f'{m}_side32_{place}', threads, v, cpu[m, place])
shutil.rmtree(memory)
