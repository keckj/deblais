import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('method', choices=('deblais', 'gpu', 'scipy'))
parser.add_argument('sizes', type=int, nargs='+')
parser.add_argument('--full-check', action='store_true')
parser.add_argument('--reps', type=int, default=1)
args = parser.parse_args()
if args.method == 'deblais':
    import deblais
else:
    from hierarchical_ot import TreeConfig, emd2
    if args.method == 'gpu':
        import cupy as cp
        import pycupdlpx

def load(stem, n, seed):
    pts = np.load(root / 'HALO/examples/assets' / f'{stem}_0001_points_65536.npz')['points']
    if n < len(pts):
        pts = pts[np.sort(np.random.default_rng(seed).choice(len(pts), n, replace=False))]
    return np.ascontiguousarray(pts)

def solve(x, y):
    n = len(x)
    a = np.full(n, 1/n, dtype=np.float32)
    if args.method == 'deblais':
        t = time.perf_counter()
        q = deblais.solve(x,y,a,a,p=2,threads=8)
        return time.perf_counter()-t, (q.source,q.target,q.mass,q.f,q.g,q.cost,q.status)
    options = dict(solver_engine='cupdlpx' if args.method=='gpu' else 'scipy',printing={'enabled': False},enable_profiling=False)
    if args.method == 'scipy':
        options.update(tree_lp_form='primal',check_type='cpu',tree_infeas_use_cupy=False)
    if args.full_check:
        options.update(check_type='gpu', convergence_criterion='objective_and_violation')
    config = TreeConfig(**options)
    if args.method=='gpu':
        cp.cuda.runtime.deviceSynchronize()
    t = time.perf_counter()
    q = emd2(x,y,a,a,config=config,log=True,return_coupling=True)
    if args.method=='gpu':
        cp.cuda.runtime.deviceSynchronize()
    elapsed = time.perf_counter()-t
    coo = q['sparse_coupling'].tocoo()
    u,v = np.split(np.asarray(q['dual_source']).ravel(),[n])
    return elapsed,(coo.row,coo.col,coo.data,u,v,q['distance'],q['level_summaries'][-1].get('stop_reason'))

def validate(x,y,result):
    i,j,m,f,g,reported,status = result
    x,y,m,f,g = [np.asarray(z,dtype=np.float64) for z in (x,y,m,f,g)]
    n = len(x)
    primal = float(m @ np.sum((x[i]-y[j])**2,axis=1))
    relmarg = max(float(np.max(abs(n*np.bincount(k,weights=m,minlength=n)-1))) for k in (i,j))
    # Exhaustive constraints in small blocks; no dense n by n allocation.
    if n <= 4096:
        worst = max(float(np.max(f[s:s+128,None]+g-cdist(x[s:s+128],y,'sqeuclidean'))) for s in range(0,n,128))
    else:
        import cupy as cp
        X,Y,F,G = (cp.asarray(a) for a in (x,y,f,g))
        # One CUDA block per source. Each thread scans a strided subset of targets.
        kernel = cp.RawKernel(r"""
        extern "C" __global__ void check(const double* x,const double* y,const double* f,const double* g,int n,double* out) {
            int i=blockIdx.x, tid=threadIdx.x;
            __shared__ double worst[256];
            double v=-1.e300;
            for (int j=tid;j<n;j+=blockDim.x) {
                double dx=x[3*i]-y[3*j], dy=x[3*i+1]-y[3*j+1], dz=x[3*i+2]-y[3*j+2];
                v=fmax(v,f[i]+g[j]-(dx*dx+dy*dy+dz*dz));
            }
            worst[tid]=v; __syncthreads();
            for (int step=128;step;step>>=1) {
                if(tid<step) worst[tid]=fmax(worst[tid],worst[tid+step]);
                __syncthreads();
            }
            if(!tid) out[i]=worst[0];
        }""","check",options=("--fmad=false",))
        out=cp.full(n,cp.nan,dtype=cp.float64)
        kernel((n,),(256,),(X,Y,F,G,np.int32(n),out))
        rowmax=out.get()
        # Cross-check every target on 16 sources using an independent CPU implementation.
        chosen=np.linspace(0,n-1,16,dtype=int)
        expected=(f[chosen,None]+g-cdist(x[chosen],y,'sqeuclidean')).max(axis=1)
        np.testing.assert_allclose(rowmax[chosen],expected,rtol=1e-12,atol=1e-14)
        assert np.all(np.isfinite(rowmax))
        worst=float(rowmax.max())
    dual=float(np.mean(f)+np.mean(g))
    stats = dict(cost=primal,reported=float(reported),max_marginal_rel=relmarg,dual=dual,violation=worst,dual_lower_bound=dual-max(0,worst),min_mass=float(np.min(m)),arcs=int(len(m)),stop=str(status))
    if n<=1024:
        c=cdist(x,y,'sqeuclidean')
        p=linear_sum_assignment(c)
        stats['assignment_ref']=float(c[p].mean())
    return stats

# Exclude import, CUDA context setup and one untimed initialization solve.
solve(load('chair',512,0),load('toilet',512,1))
for n in args.sizes:
    x,y=load('chair',n,0),load('toilet',n,1)
    times=[]
    for _ in range(args.reps):
        elapsed, result=solve(x,y)
        times.append(elapsed)
        print('TIMING',args.method,n,elapsed,flush=True)
    record=dict(method=('gpu-full' if args.full_check else args.method),n=n,times=times,**validate(x,y,result))
    print('RESULT',json.dumps(record),flush=True)
    with (root / 'results.jsonl').open('a') as w:
        print(json.dumps(record),file=w)
