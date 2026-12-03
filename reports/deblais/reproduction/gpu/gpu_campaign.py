"""Resumable DOTmark passes. HALO, HOT, reference, then Sinkhorn for each batch."""
import argparse
import contextlib
import fcntl
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from grid_bench import load, halo, hot, reference


def main():
    p=argparse.ArgumentParser()
    p.add_argument('paths', type=Path, help='JSON with archive, output and method environment paths')
    p.add_argument('--method');p.add_argument('--n',type=int);p.add_argument('--first',type=int)
    p.add_argument('--groups',nargs='+');p.add_argument('--second',type=int)
    args=p.parse_args()
    paths=json.loads(args.paths.read_text())
    root=Path(paths['output']);root.mkdir(parents=True,exist_ok=True)
    journal=root/'measurements.jsonl'
    records={}
    if journal.exists():
        with journal.open() as f:
            for line in f:
                row=json.loads(line)
                key=(row['method'],row['group'],row['n'],row['first'],row['second'])
                records[key]=row
    groups=['WhiteNoise','Shapes','GRFsmooth','CauchyDensity','ClassicImages','GRFmoderate',
            'GRFrough','LogGRF','LogitGRF','MicroscopyImages']
    if not args.method:
        guard=(root/'campaign.lock').open('a')
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def batches():
            subset_path = os.environ.get('DOTMARK_SUBSET')
            if subset_path:
                subset = json.loads(Path(subset_path).read_text())
                for method in subset.get('gpu_methods', ['halo','hot','reference','remblais']):
                    for i,j in subset['pairs']:
                        for group in subset['groups']:
                            for n in subset['sizes']:
                                if (method,group,n,i,j) not in records:
                                    yield n,i,j,group,method
                return
            for sizes in [(128,64,256,512),(32,)]:
                for i in range(1001,1010):
                    for j in range(i+1,1011):
                        for group in groups:
                            for method in ['halo','hot','reference','remblais']:
                                for n in sizes:
                                    if (method,group,n,i,j) not in records:
                                        yield n,i,j,group,method

        for n,i,j,group,method in batches():
            env=os.environ.copy()
            env['PYTHONPATH']=paths[method]
            for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
                env[name]='1' if name=='OPENBLAS_NUM_THREADS' or method in ('reference','remblais') else '8'
            cmd=[sys.executable,__file__,str(args.paths.resolve()),'--method',method,'--n',str(n),'--first',str(i),'--groups',group,'--second',str(j)]
            if method=='reference':cmd=['taskset','-c','3',*cmd]
            # One invocation at a time shares this workstation with the CPU suite.
            cmd=['flock','-x',paths['host_lock'],*cmd]
            run = subprocess.run(cmd, env=env)
            if run.returncode:
                key = (method, group, n, i, j)
                with journal.open('a+') as f:
                    f.seek(0)
                    for line in f:
                        row = json.loads(line)
                        if tuple(row[k] for k in ('method','group','n','first','second')) == key:
                            break
                    else:
                        row = dict(method=method, group=group, n=n, first=i, second=j,
                                   outcome='error', exit=run.returncode,
                                   detail='Worker exited before writing a result. See the campaign log.')
                        print(json.dumps(row), file=f)
        return
    def write(group,j,result):
        row=dict(method=args.method,group=group,n=args.n,first=args.first,second=j,**result)
        with journal.open('a') as f: print(json.dumps(row,allow_nan=False),file=f)
    for group in args.groups:
        a=load(paths['archive'],group,args.n,args.first)
        for j in ([args.second] if args.second is not None else range(args.first+1,1011)):
            if (args.method,group,args.n,args.first,j) in records:continue
            b=load(paths['archive'],group,args.n,j)
            t=time.perf_counter()
            try:
                if args.method=='reference':
                    res=reference(a,b,1)
                elif args.method=='remblais':
                    bases=[records[(s,group,args.n,args.first,j)] for s in ('halo','hot','reference')]
                    if any(q['outcome']!='returned' for q in bases):
                        write(group,j,dict(outcome='no_comparable_baseline'));continue
                    rh,rt,ref=bases
                    if ref['status']!='optimal' or abs(ref['cost']-ref['lower'])>1e-11 or ref['marginal_l1']>1e-10:
                        write(group,j,dict(outcome='reference_unverified'));continue
                    base={k:min(rh[k],rt[k]) for k in ('marginal_l1','marginal_inf')}
                    base['cost_error']=min(abs(q['cost']-ref['cost']) for q in (rh,rt))
                    import torch
                    from sinkhorn_grid import tune
                    with torch.no_grad():
                        res=tune(a,b,ref,base,limit=65536)
                    res=dict(targets=base,**res)
                else:
                    res={'halo':halo,'hot':hot}[args.method](a,b)
                write(group,j,dict(outcome='returned',**res))
            except (RuntimeError,MemoryError,ValueError,ArithmeticError) as e:
                write(group,j,dict(outcome='error',exception=type(e).__name__,detail=str(e)[:1000],elapsed=time.perf_counter()-t))
                if args.method in ('hot','remblais'):
                    import gc,torch
                    gc.collect()
                    torch.cuda.empty_cache()

if __name__=='__main__':main()
