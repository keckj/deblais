"""Measure a single DOTmark pair in grid coordinates (i/n, j/n)."""
import argparse
import json
import time
import zipfile

import numpy as np


def load(archive, group, side, idx):
    with zipfile.ZipFile(archive) as z, z.open(f"Data/{group}/data{side}_{idx}.csv") as f:
        a = np.loadtxt(f, delimiter=",", dtype=np.float64)
    assert a.shape == (side, side) and a.min() >= 0 and a.sum() > 0
    return a / a.sum()


def metrics(i, j, mass, a, b):
    n = len(a)
    i, j = i.astype(np.int64), j.astype(np.int64)
    mass = mass.astype(np.float64)
    rows = np.bincount(i, weights=mass, minlength=a.size) - a.ravel()
    cols = np.bincount(j, weights=mass, minlength=b.size) - b.ravel()
    cost = ((i // n - j // n)**2 + (i % n - j % n)**2) / n**2
    return dict(cost=float(mass @ cost), marginal_l1=float(max(abs(rows).sum(), abs(cols).sum())),
                marginal_inf=float(max(abs(rows).max(), abs(cols).max())),
                negative_mass=float(-mass[mass < 0].sum()), arcs=len(mass))


def halo(a, b):
    import cupy as cp
    from hierarchical_ot import emd2_grid, GridConfig
    cp.cuda.runtime.deviceSynchronize()
    t = time.perf_counter()
    q = emd2_grid(a, b, config=GridConfig(solver_engine="cupdlpx", printing={"enabled": False}),
                  log=True, return_coupling=True)
    coo = q["sparse_coupling"].tocoo()
    cp.cuda.runtime.deviceSynchronize()
    sec = time.perf_counter() - t
    return dict(seconds=sec, stop=q["level_summaries"][-1].get("stop_reason"),
                **metrics(coo.row, coo.col, coo.data, a, b))


def hot(a, b):
    import torch
    from HOT_Solver import HOTSolver
    n = len(a)
    torch.cuda.synchronize()
    t = time.perf_counter()
    steps = (np.arange(n)[:, None] - np.arange(n))**2
    cmax = 2 * (n-1)**2
    c = np.concatenate((np.tile(steps.ravel(), n), np.repeat(steps.ravel(), n))) / cmax
    rhs = np.concatenate((np.zeros(n*n), a.ravel('F'), b.ravel('F')))
    solver = HOTSolver(rhs, c, n, n, cMax=cmax, tolerance=1e-6, logging=True, device="cuda")
    log = solver.optimize()
    torch.cuda.synchronize()
    solve_seconds = time.perf_counter() - t
    if n <= 128:
        plan = solver.recover_transport_plan()
        nz = plan.nonzero(as_tuple=True)
        i, j, w = [x.cpu().numpy() for x in (*nz, plan[nz])]
        i, j = (i % n)*n + i//n, (j % n)*n + j//n
    else:
        # Same north-west-corner gluing/order as the authors' dense recovery,
        # on the two nonnegative reduced flows at each intermediate pixel.
        from grid_recover import recover
        flow = (solver.x * solver.b_scale).clamp(min=0).cpu().numpy()
        i, j, w = recover(flow[:n**3].reshape(n,n,n), flow[n**3:].reshape(n,n,n))
    sec = time.perf_counter() - t
    return dict(seconds=sec, solve_seconds=solve_seconds, iterations=log['iter'],
                kkt=log['kkt_error'], reported_pixel_cost=log['pr_obj'], **metrics(i,j,w,a,b))


def reference(a, b, threads):
    import deblais
    assert deblais.__version__ == '1.0.0'
    n = len(a)
    t = time.perf_counter()
    plan = deblais.solve_grid(a, b, spacing=1/n, threads=threads)
    sec = time.perf_counter() - t
    i, j, w = plan.source, plan.target, plan.mass
    stats = metrics(i, j, w, a, b)
    # Separable exhaustive dual check of every grid inequality.
    grid = (np.subtract.outer(np.arange(n), np.arange(n)) / n)**2
    g = np.asarray(plan.g).reshape(n,n)
    first = np.array([(grid - row).min(axis=1) for row in g])
    transform = np.array([(grid + col).min(axis=1) for col in first.T]).T
    violation = np.max(plan.f.reshape(n,n) - transform)
    dual = a.ravel() @ plan.f.ravel() + b.ravel() @ plan.g.ravel()
    return dict(seconds=sec, status=plan.status, dual=float(dual),
                dual_violation=float(violation), lower=float(dual-max(violation,0)), **stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=['halo','hot','reference'])
    p.add_argument('archive');p.add_argument('group');p.add_argument('n',type=int)
    p.add_argument('first',type=int);p.add_argument('second',type=int)
    p.add_argument('--threads',type=int,default=1)
    args = p.parse_args()
    a,b = [load(args.archive,args.group,args.n,k) for k in (args.first,args.second)]
    fn = {'halo':halo, 'hot':hot, 'reference':reference}[args.method]
    value = fn(a,b,args.threads) if args.method=='reference' else fn(a,b)
    print('RESULT', json.dumps(dict(vars(args), **value)),flush=True)
