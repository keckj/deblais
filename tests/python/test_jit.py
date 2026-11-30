# SPDX-License-Identifier: MIT OR Apache-2.0
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys

import deblais
import numpy as np
import pytest


COST = """[](const double* x, const double* y) {
    return 3 * std::abs(x[D-1] - y[D-1]) - x[0] * y[0];
}"""


def test_arbitrary_dimension_and_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    rng = np.random.default_rng(37)
    d = deblais.max_dim + 5
    x, y = rng.normal(size=(9, d)), rng.normal(size=(6, d))
    a, b = np.array([0, 1, 2, 1, 1, 1, 2, 2, 2.]), np.array([2, 0, 4, 2, 1, 3.])
    c = 3 * np.abs(x[:, None, -1] - y[None, :, -1]) - x[:, None, 0] * y[None, :, 0]
    p = deblais.solve_jit(x, y, a, b, cost=COST, threads=2)
    ref = deblais.solve_matrix(c, a, b)
    assert p.p is None and p.status == "optimal" and p.cost == pytest.approx(ref.cost)
    np.testing.assert_allclose(p.dense().sum(axis=1), a)
    np.testing.assert_allclose(p.dense().sum(axis=0), b)
    assert np.max(p.f[:, None] + p.g - c) < 1e-10
    assert a @ p.f + b @ p.g == pytest.approx(p.cost)
    np.testing.assert_allclose(p.map(), ref.map(y), equal_nan=True)
    q = deblais.solve_jit(x, y, potentials=False)
    assert q.p == 2 and q.f is None
    assert q.cost == pytest.approx(deblais.solve_matrix(((x[:, None, :] - y)**2).sum(-1)).cost)


def test_failed_compilations_and_nonfinite_costs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="compilation failed"):
        deblais.solve_jit([1], [1], cost="not_valid_cpp!")
    assert not list(tmp_path.rglob("*.so"))
    with pytest.raises(ValueError, match="finite"):
        deblais.solve_jit([0, 2], [1, 2], cost="[](auto x, auto y) { return 1.0/(x[0]-y[0]); }")
    with pytest.raises(ValueError, match="dimension"):
        deblais.solve_jit([[1, 2]], [[2]])
    monkeypatch.setenv("CXX", "deblais-missing-compiler")
    with pytest.raises(RuntimeError, match="CXX"):
        deblais.solve_jit([2], [0])


def test_concurrent_processes_share_disk_cache(tmp_path):
    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path), OMP_NUM_THREADS="1")
    script = "import deblais; assert deblais.solve_jit([0.], [2.]).cost == 4"
    def run():
        subprocess.run([sys.executable, "-c", script], env=env, check=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        for future in futures:
            future.result()
    library, = Path(tmp_path).rglob("*.so")
    stamp = library.stat().st_mtime_ns
    run()
    assert library.stat().st_mtime_ns == stamp


def test_torch_jit():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[2.]], requires_grad=True)
    y = torch.tensor([[3.]])
    p = deblais.solve_jit(x, y)
    p.cost.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[-2.]]))
    with pytest.raises(ValueError, match="coordinate gradients"):
        deblais.solve_jit(x, y, cost=COST)
    a = torch.ones(1, requires_grad=True)
    q = deblais.solve_jit(x.detach(), y, a, torch.ones(1), cost=COST)
    q.cost.backward()
    torch.testing.assert_close(a.grad, q.f)
