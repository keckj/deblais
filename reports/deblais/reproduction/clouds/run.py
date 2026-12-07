"""One OAR worker per EPYC 9655 node. Work is restartable per measurement."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

root = Path(__file__).resolve().parent
os.chdir(root)
results = root / 'results'
results.mkdir(exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS='192', OMP_DYNAMIC='FALSE', OMP_PROC_BIND='spread', OMP_PLACES='cores')
job = env['OAR_JOB_ID']
host = socket.gethostname()
cpu = Path('/proc/cpuinfo').read_text().split('model name', 1)[1].splitlines()[0].strip(': \t')
if '9655' not in cpu:
    raise RuntimeError(f'unexpected cpu: {cpu}')
version = (root/'revision').read_text().strip()
if version != root.name or len(version) != 40:
    raise RuntimeError('Mismatch between release directory and tagged revision')
# The headers are those of the tagged release: their version and one digest of the tree go into every record.
header = (root/'include/deblais/version.hpp').read_text()
library = '.'.join(re.search(rf'#define DEBLAIS_VERSION_{part} (\d+)', header)[1] for part in ('MAJOR', 'MINOR', 'PATCH'))
if library != '1.2.3':
    raise RuntimeError(f'unexpected library version {library}')
tree = hashlib.sha256()
for path in sorted((root/'include').rglob('*')):
    if path.is_file():
        tree.update(f'{path.relative_to(root)}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n'.encode())
headers = tree.hexdigest()
compiler = subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()
binaries = {}
with open(root/'build.lock','a') as build_lock:
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    for name in ('bench', 'same'):
        digest = hashlib.sha256((version + headers + compiler).encode() + (root/f'{name}.cpp').read_bytes()).hexdigest()
        binary = root / f'{name}-{digest}'
        if not binary.exists():
            subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-Iinclude',f'{name}.cpp','-o',f'{name}.new'],check=True)
            os.replace(f'{name}.new',binary)
        binaries[name] = binary
    launcher = root / ('peak-' + hashlib.sha256(compiler.encode() + (root/'peak.c').read_bytes()).hexdigest())
    if not launcher.exists():
        subprocess.run(['gcc','-O2','peak.c','-o','peak.new'],check=True)
        os.replace('peak.new',launcher)
    metadata = root / 'reference.id'
    if not metadata.exists():
        payload = (Path.home()/'ns_bench/c47/int/bench').read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        target = root / ('reference-' + digest)
        target.write_bytes(payload)
        target.chmod(0o755)
        temporary = metadata.with_suffix('.tmp')
        temporary.write_text(digest)
        temporary.replace(metadata)
    ref_hash = metadata.read_text().strip()
    reference = root / ('reference-' + ref_hash)
    if hashlib.sha256(reference.read_bytes()).hexdigest() != ref_hash:
        raise RuntimeError('Reference benchmark checksum mismatch')

allowed=len(os.sched_getaffinity(0))
if allowed<192: raise RuntimeError(f'whole node expected, affinity allows only {allowed} CPUs')
memory_bytes = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
# Two float64 costs, two int32 endpoints and one byte of state per dense arc:
# the reference is run up to 100,000 sites, which fits the 768 GB nodes.
reference_limit = 100_000
# A call that has not returned after this time is stopped and recorded as such.
LIMIT = 30 * 3600

small=(1_000,3_000,10_000,30_000,100_000,300_000,1_000_000,3_000_000,10_000_000,30_000_000,100_000_000)
shared=[k*10**p for p in range(3,9) for k in (1,2,5) if k*10**p<=100_000_000]
def schedule():
    for n in small:
        count = 3 if n<=300_000 else 2 if n<=3_000_000 else 1
        for seed in range(1,count+1):
            for dim in range(1,5):
                for mode in ('uniform','integer','random'):
                    yield ('cloud',n,dim,mode,seed,192)
    for n in shared:
        for t in (1,16):
            yield ('same',n,2,'random',0,t)
            if n<=reference_limit:
                yield ('reference',n,2,'random',0,t)
def entries():
    # The long calls first, so that each starts at once on a node of its own;
    # then the rest from the largest size down. The order of the calls does not
    # enter the measurements: every call holds a whole node.
    first=[('cloud',100_000_000,2,'uniform',1,192),('cloud',100_000_000,4,'integer',1,192),
           ('same',100_000_000,2,'random',0,1),('cloud',100_000_000,4,'random',1,192),
           ('cloud',100_000_000,4,'uniform',1,192),('cloud',100_000_000,3,'integer',1,192)]
    rest=sorted(set(schedule())-set(first),key=lambda e:(-e[1],e))
    assert set(first)<=set(schedule()) and len(first)+len(rest)==len(set(schedule()))==len(list(schedule()))
    yield from first
    yield from rest
def call(args, runenv, key, limit=LIMIT):
    """Run one program through the launcher; return its output, exit code (None after the limit) and peak resident memory.

    The peak that Linux reports for a process is never below that of the process that started it,
    so the programs are not started from this interpreter: peak.c starts them, stops them after
    the limit and writes the peak of the program alone."""
    out, err, report = results/f'{key}.stdout', results/f'{key}.stderr', results/f'{key}.peak'
    start = time.time()
    with open(out,'w') as so, open(err,'w') as se:
        run = subprocess.run([str(launcher), str(report), str(limit), *args], env=runenv, stdout=so, stderr=se)
    wall = time.time() - start
    if run.returncode != 0:
        raise RuntimeError(f'the launcher failed on {key}')
    usage = json.loads(report.read_text())
    text, errors = out.read_text(), err.read_text()
    out.unlink(); err.unlink(); report.unlink()
    code = None if usage['expired'] else usage['code'] if usage['exited'] else -usage['code']
    return text, errors, code, usage['maxrss_kb'], start, wall
# What the launcher itself adds: the peak recorded for a program that does nothing.
floor_kb = call(['/bin/true'], env, f'floor-{job}', 60)[3]
if floor_kb > 4096:
    raise RuntimeError(f'the launcher reports {floor_kb} kB for an empty program')
for entry in entries():
    kind,n,dim,mode,seed,t=entry
    key='-'.join(map(str,entry))
    path=results/f'{key}.json'
    with open(results/f'{key}.lock','a') as claim:
        try: fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: continue
        binary = reference if kind == 'reference' else binaries['bench' if kind == 'cloud' else 'same']
        identity = ref_hash if kind == 'reference' else binary.name
        if path.exists():
            prior = json.loads(path.read_text())
            if prior.get('revision') == version and prior.get('benchmark_id') == identity:
                continue
            path.rename(path.with_suffix(f'.unverified-{time.time_ns()}'))
        runenv=dict(env,OMP_NUM_THREADS=str(t),OMP_PROC_BIND='close' if t==16 else 'spread')
        if kind=='cloud':
            args=[str(binary),f'--dim={dim}',f'--n={n}',f'--masses={mode}',f'--threads={t}',f'--seed={seed}']
        elif kind=='same':args=[str(binary),str(n),'0','same','raw','random']
        else:args=[str(reference),str(n),'--seed=0','--variants=r','--no-validate']
        print('START',key,host,flush=True)
        text,errors,code,maxrss_kb,start,wall=call(args,runenv,key)
        if kind=='reference':
            matches=re.findall(r'^  time=([0-9.eE+-]+)s.*?\(not validated\) status=1 cost=([0-9.eE+-]+)',text,re.M|re.S)
            good=bool(matches)
        else:
            good=bool(re.search(r'\boptimal\s*$',text))
            if kind=='cloud':
                matches=re.findall(r' method \S+\s+([0-9.eE+-]+) s .*? cost ([0-9.eE+-]+)',text)
            else:
                matches=re.findall(r' time=([0-9.eE+-]+)s .*?cost=([0-9.eE+-]+)',text)
        status='timeout' if code is None else 'ok' if good and matches and code==0 else 'error'
        row=dict(kind=kind,n=n,dimension=dim,masses=mode,seed=seed,threads=t,job=job,host=host,cpu=cpu,
                 compiler=compiler,cpus_allowed=allowed,node_memory_bytes=memory_bytes,benchmark_id=identity,reference_sha256=ref_hash if kind=="reference" else None,
                 revision=version,library=library,headers_sha256=headers,start=start,wall=wall,limit_seconds=LIMIT,maxrss_kb=maxrss_kb,floor_maxrss_kb=floor_kb,status=status,
                 output=text[-2400:],stderr=errors[-1200:],returncode=code)
        if matches:row.update(seconds=float(matches[-1][0]),cost=float(matches[-1][1]))
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(row)+'\n')
        temp.replace(path)
        print('DONE',key,row['status'],flush=True)
