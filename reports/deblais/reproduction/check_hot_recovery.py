"""Compare both HOT reconstruction paths on the same reduced solution."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from HOT_Solver import HOTSolver

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dotmark"))
from grid_bench import load
from grid_recover import recover


def check(archive, group, n):
    a, b = [load(archive, group, n, image) for image in (1001, 1002)]
    squared = np.subtract.outer(np.arange(n), np.arange(n))**2
    cmax = 2 * (n-1)**2
    c = np.concatenate((np.tile(squared.ravel(), n), np.repeat(squared.ravel(), n))) / cmax
    rhs = np.concatenate((np.zeros(n*n), a.ravel('F'), b.ravel('F')))
    solver = HOTSolver(rhs, c, n, n, cMax=cmax, tolerance=1e-6, logging=True, device="cuda")
    solver.optimize()
    # Upstream dense recovery rescales the solver's x in place.
    flows = (solver.x * solver.b_scale).clamp(min=0).cpu().numpy().reshape(2,n,n,n)
    i, j, w = recover(*flows)
    sparse = np.zeros((n*n,n*n))
    np.add.at(sparse, (i,j), w)
    to_row_major = np.arange(n*n).reshape(n,n).T.ravel()
    dense = solver.recover_transport_plan().cpu().numpy()[np.ix_(to_row_major,to_row_major)]
    np.testing.assert_array_equal(sparse, dense)
    print("MATCH", group, n, np.count_nonzero(dense), np.max(abs(sparse-dense)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with torch.no_grad():
        for group in ("WhiteNoise","Shapes","ClassicImages"):
            check(args.archive, group, 64)
