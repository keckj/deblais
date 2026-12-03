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
compiler = subprocess.check_output(['g++','-dumpfullversion'],text=True).strip()
binaries = {}
with open(root/'build.lock','a') as build_lock:
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    for name in ('bench', 'same'):
        digest = hashlib.sha256((version + compiler).encode() + (root/f'{name}.cpp').read_bytes()).hexdigest()
        binary = root / f'{name}-{digest}'
        if not binary.exists():
            subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-Iinclude',f'{name}.cpp','-o',f'{name}.new'],check=True)
            os.replace(f'{name}.new',binary)
        binaries[name] = binary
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
# Two float64 costs, two int32 endpoints and one byte of state per dense arc.
# Only the 1.5 TiB EPYC nodes have enough space at n=200,000, including headroom.
reference_limit = 200_000 if memory_bytes >= 1_200_000_000_000 else 100_000

small=(1_000,3_000,10_000,30_000,100_000,300_000,1_000_000,3_000_000,10_000_000,30_000_000,100_000_000)
shared=[k*10**p for p in range(3,9) for k in (1,2,5) if k*10**p<=100_000_000]
def entries():
    # Give the longest dimension its own node immediately. On the other
    # workers, establish the four curves through 10M before filling 30M.
    early={('cloud',100_000_000,4,'uniform',1,192)}
    yield from early
    # Establish small anchors for each panel and a matched reference before
    # a worker is occupied by a long 100M run. All timings keep the same seeds.
    for n in (1_000, 10_000):
        for t in (1, 16):
            for kind in ('same', 'reference'):
                item = (kind, n, 2, 'random', 0, t)
                early.add(item)
                yield item
        for dim in range(1, 5):
            for mode in ('uniform', 'integer', 'random'):
                for seed in range(1, 4):
                    item = ('cloud', n, dim, mode, seed, 192)
                    early.add(item)
                    yield item
    for n in small:
        if n>1_000_000:
            for seed in range(1,3 if n<=3_000_000 else 2):
                for mode in ('uniform','integer','random'):
                    yield ('cloud',n,1,mode,seed,192)
    for n in sorted(set(small) | set(shared)):
        # Start the 100M real-mass cases while other workers can still fill
        # lower-dimensional curves. Historically 2D and 3D took ~20 and ~79 min.
        for threshold, dimension in ((300_000, 2), (3_000_000, 3)):
            if n == threshold:
                item = ('cloud', 100_000_000, dimension, 'random', 1, 192)
                early.add(item)
                yield item
        if n == 20_000_000:
            item = ('same', 100_000_000, 2, 'random', 0, 16)
            early.add(item)
            yield item
        if n in small:
            count = 3 if n<=300_000 else 2 if n<=3_000_000 else 1
            for seed in range(1,count+1):
                for dim in range(1,5):
                    if dim==1 and n>1_000_000: continue
                    for mode in ('uniform','integer','random'):
                        jobkey=('cloud',n,dim,mode,seed,192)
                        if jobkey not in early: yield jobkey
        if n in shared:
            for t in (1,16):
                jobkey=('same',n,2,'random',0,t)
                if jobkey not in early: yield jobkey
                reference_key=('reference',n,2,'random',0,t)
                if n<=reference_limit and reference_key not in early:
                    yield reference_key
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
        start=time.time()
        print('START',key,host,flush=True)
        run=subprocess.run(args,env=runenv,capture_output=True,text=True)
        text=run.stdout
        if kind=='reference':
            matches=re.findall(r'^  time=([0-9.eE+-]+)s.*?\(not validated\) status=1 cost=([0-9.eE+-]+)',text,re.M|re.S)
            good=bool(matches)
        else:
            good=bool(re.search(r'\boptimal\s*$',text))
            if kind=='cloud':
                matches=re.findall(r' method \S+\s+([0-9.eE+-]+) s .*? cost ([0-9.eE+-]+)',text)
            else:
                matches=re.findall(r' time=([0-9.eE+-]+)s .*?cost=([0-9.eE+-]+)',text)
        row=dict(kind=kind,n=n,dimension=dim,masses=mode,seed=seed,threads=t,job=job,host=host,cpu=cpu,
                 compiler=compiler,cpus_allowed=allowed,node_memory_bytes=memory_bytes,benchmark_id=identity,reference_sha256=ref_hash if kind=="reference" else None,revision=version,start=start,wall=time.time()-start,status='ok' if good and matches and run.returncode==0 else 'error',
                 output=text[-2400:],stderr=run.stderr[-1200:],returncode=run.returncode)
        if matches:row.update(seconds=float(matches[-1][0]),cost=float(matches[-1][1]))
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(row)+'\n')
        temp.replace(path)
        print('DONE',key,row['status'],flush=True)
