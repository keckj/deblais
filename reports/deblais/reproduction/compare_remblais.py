"""Measure host point clouds to host scalar. Requires the HALO assets directory."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import deblais
import remblais
from scipy.spatial.distance import cdist
from remblais import ot

parser = argparse.ArgumentParser()
parser.add_argument('assets', type=Path)
parser.add_argument('mode', choices=('loss','fine','plan'))
parser.add_argument('sizes',type=int,nargs='+')
parser.add_argument('--reference-file',type=Path)
args = parser.parse_args()
assert len(os.sched_getaffinity(0)) == 1
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision("highest")
writer = csv.writer(sys.stdout)
writer.writerow(['n','method','config','rep','seconds','value','reference','relative_diff','max_relative_marginal_error'])
def load(n,stem,seed):
    with np.load(args.assets/f'{stem}_0001_points_65536.npz') as f:
        x = f['points']
    if n<len(x):
        x=x[np.sort(np.random.default_rng(seed).choice(len(x),n,replace=False))]
    return np.ascontiguousarray(x,dtype=np.float32)
def gpu_arrays(x,y,dtype):
    return tuple(torch.from_numpy(v).to(device='cuda',dtype=dtype) for v in (x,y))
def measure(fn):
    torch.cuda.synchronize()
    start=time.perf_counter()
    val, aux=fn()
    torch.cuda.synchronize()
    return time.perf_counter()-start,val,aux
for n in args.sizes:
    x,y=load(n,'chair',0),load(n,'toilet',1)
    mass=np.full(n,1/n,dtype=np.float32)
    def cpu():
        q=deblais.solve(x,y,mass,mass,threads=1,p=2)
        return q.cost,q
    if args.reference_file is None:
        ref,q=cpu()
        assert q.status=='optimal' and len(q.mass)==n and np.all(q.mass==1/n)
    else:
        with args.reference_file.open() as f:
            refs=[float(row['value']) for row in csv.DictReader(f) if row['method']=='deblais' and int(row['n'])==n]
        assert len(refs)==3 and max(refs)==min(refs)
        ref=refs[0]
    if args.mode in ('loss','fine'):
        for k in range(3 if args.reference_file is None else 0):
            dt,val,q=measure(cpu)
            writer.writerow([n,'deblais','threads=1',k+1,dt,val,ref,val/ref-1,0])
        sys.stdout.flush()
        for blur,scaling in ([(.05,.5),(.05,.9)] if args.mode=="loss" else [(.01,.99)]):
            loss=remblais.SamplesLoss("sinkhorn",p=2,blur=blur,scaling=scaling)
            def run():
                xs,ys=gpu_arrays(x,y,torch.float32)
                return 2*loss(xs,ys).item(),None
            measure(run)
            for k in range(3):
                dt,val,_=measure(run)
                assert np.isfinite(val)
                writer.writerow([n,'2*SamplesLoss',f'blur={blur} scaling={scaling}',k+1,dt,val,ref,val/ref-1,''])
            sys.stdout.flush()
    else:
        # Actual raw cost of the public OT plan, on the same kernel as lambda=250.
        C=cdist(x,y,'sqeuclidean')
        reg=np.median(C)/250
        for iterations in (100,400):
            def run():
                xs,ys=gpu_arrays(x,y,torch.float64)
                q=ot.solve_sample(xs,ys,reg=reg,max_iter=iterations)
                plan=q.plan
                # Ramp up from host coordinates, include dense plan and raw cost retrieval.
                raw=(plan*(torch.cdist(xs,ys)**2)).sum().item()
                return raw,plan
            measure(run)
            for k in range(3):
                dt,val,plan=measure(run)
                err=max((n*plan.sum(axis)-1).abs().max().item() for axis in (0,1))
                assert np.isfinite(val) and np.isfinite(err)
                writer.writerow([n,'ot.solve_sample',f'lambda=250 max_iter={iterations} fp64',k+1,dt,val,ref,val/ref-1,err])
            sys.stdout.flush()
