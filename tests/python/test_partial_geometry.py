# SPDX-License-Identifier: MIT OR Apache-2.0
import deblais
import numpy as np
import pytest
from scipy.optimize import linprog
from calls import solve_compiled


@pytest.mark.parametrize("dim", [1, 3])
@pytest.mark.parametrize("p", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
@pytest.mark.parametrize("fraction", [0.4, 1.0])
def test_partial_geometry_against_lp(dim, p, orientation, fraction):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(5, dim)), rng.normal(size=(4, dim)) + 7
    a, b = np.array([0.0, 0.5, 2.0, 1.0, 0.25]), np.array([1.0, 0.0, 0.75, 0.5])
    amount = b.sum() * fraction
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** p
    ref = linprog(
        C.ravel(),
        A_ub=np.vstack((np.kron(np.eye(5), np.ones((1, 4))), np.kron(np.ones((1, 5)), np.eye(4)))),
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, 20)),
        b_eq=[amount],
    )
    plan = deblais.solve(x, y, a, b, mass=amount, p=p, options=deblais.Options(orientation=orientation, threads=2))
    assert ref.success and plan.status == "optimal"
    assert plan.cost == pytest.approx(ref.fun, rel=1e-11, abs=1e-12)
    assert plan.method == "multiscale"
    assert plan.p == p and plan.transported_mass == amount
    assert plan.stats["swapped"] == (orientation == "swapped")
    matrix = plan.dense()
    np.testing.assert_array_less(matrix.sum(1), a + 1e-12)
    np.testing.assert_array_less(matrix.sum(0), b + 1e-12)
    assert matrix.sum() == pytest.approx(amount)
    if fraction == 1:
        np.testing.assert_allclose(matrix.sum(0), b, atol=1e-12)
    assert np.all(plan.f <= 0) and np.all(plan.g <= 0)
    assert np.max(plan.f[:, None] + plan.g + plan.potential_mass - C) < 1e-10
    assert a @ plan.f + b @ plan.g + amount * plan.potential_mass == pytest.approx(plan.cost, abs=1e-10)


def test_partial_geometry_preserves_physical_coordinates(monkeypatch):
    monkeypatch.setenv("CXX", "/nonexistent/partial-transport-compiler")
    # Independent centering makes 0 -> 9 look optimal; physical costs prefer 10 -> 9.
    plan = deblais.solve([0.0, 10.0], [9.0, 100.0], [1.0, 1.0], [1.0, 1.0], mass=1.0)
    np.testing.assert_array_equal(plan.dense(), [[0.0, 0.0], [1.0, 0.0]])
    assert plan.cost == 1
    # Neither a C++ compiler nor the JIT module is used by solve().
    plan = deblais.solve([0.0, 10.0], [9.0], mass=0.5, p=1)
    assert plan.cost == 0.5


@pytest.mark.parametrize("a,b", [(None, None), (None, [1.0, 2.0]), ([2.0, 1.0, 3.0], None)])
def test_partial_geometry_uniform_capacities(a, b):
    x, y = np.array([0.0, 2.0, 4.0]), np.array([1.0, 3.0])
    plan = deblais.solve(x, y, a, b, mass=1.0)
    ref = deblais.solve_matrix((x[:, None] - y) ** 2, a, b, mass=1.0)
    assert plan.status == "optimal" and plan.cost == pytest.approx(ref.cost)
    assert plan.mass.sum() == pytest.approx(1.0)


def test_partial_geometry_zero_transport_and_integer_validation():
    plan = deblais.solve([1.0, 2.0], [3.0], a=[0.0, 0.0], b=[0.0], mass=0, options=deblais.Options(potentials=False))
    assert plan.cost == 0 and len(plan) == 0 and plan.transported_mass == 0
    assert plan.potential_source is None and plan.potential_mass is None
    p = deblais.solve([0.0], [2.0], [3.0], [2.0], mass=2.0, options=deblais.Options(flows="integer"))
    assert p.cost == 8 and p.stats["integer_flows"]
    with pytest.raises(ValueError, match="integer"):
        deblais.solve([0.0], [1.0], [3.0], [2.0], mass=0.5, options=deblais.Options(flows="integer"))
    for amount in (-1.0, float("nan"), float("inf"), np.nextafter(1.0, 2.0)):
        with pytest.raises(ValueError):
            deblais.solve([0.0], [1.0], mass=amount)
    for a in ([-1.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            deblais.solve([0.0], [1.0], a, mass=0.0)
    with pytest.raises(ValueError):
        deblais.solve([float("nan")], [1.0], mass=0.0)
    with pytest.raises(ValueError, match="balanced"):
        deblais.solve([0.0], [1.0], [1.0], [2.0])


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
def test_partial_geometry_accepts_every_method(method):
    result = deblais.solve([0.0], [1.0], mass=0.5, options=deblais.Options(method=method))
    assert result.cost == 0.5 and result.method == method and result.status == "optimal"
    assert deblais.solve([0.0], [1.0], mass=0.5, options=deblais.Options(race_auction=True)).cost == 0.5


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_partial_geometry_coordinate_and_mass_gradients(p, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    x = torch.tensor([[0.2], [4.0]], dtype=torch.float64, device=device, requires_grad=True)
    y = torch.tensor([[1.0], [7.0]], dtype=x.dtype, device=device, requires_grad=True)
    a = torch.tensor([1.0, 3.0], dtype=x.dtype, device=device, requires_grad=True)
    b = torch.tensor([0.5, 4.0], dtype=x.dtype, device=device, requires_grad=True)
    m = torch.tensor(2.0, dtype=x.dtype, device=device, requires_grad=True)
    plan = deblais.solve(x, y, a, b, mass=m, p=p)
    actual = torch.autograd.grad(plan.cost, (x, y, a, b, m), create_graph=True)
    reference = (plan.mass * (x[plan.source] - y[plan.target]).abs().pow(p).flatten()).sum()
    expected = torch.autograd.grad(reference, (x, y), create_graph=True)
    for got, want in zip(actual[:2], expected):
        torch.testing.assert_close(got, want)
    for got, want in zip(actual[2:], (plan.f, plan.g, plan.potential_mass)):
        torch.testing.assert_close(got, want)
    if p > 1:
        h = torch.autograd.grad(actual[0].sum(), (x, y))
        h_ref = torch.autograd.grad(expected[0].sum(), (x, y))
        for got, want in zip(h, h_ref):
            torch.testing.assert_close(got, want)
    # Finite differences check the value function, independent of the dual output.
    base = [v.detach().cpu().numpy().copy() for v in (a, b, m)]
    for side, gradient in enumerate(actual[2:]):
        for k in range(gradient.numel()):
            inputs = [v.copy() for v in base]
            inputs[side].reshape(-1)[k] += 1e-6
            other = deblais.solve(x.detach(), y.detach(), *inputs[:2], mass=inputs[2], p=p)
            assert (other.cost.item() - plan.cost.item()) / 1e-6 == pytest.approx(
                gradient.flatten()[k].item(), abs=2e-6
            )
    with pytest.raises(ValueError, match="potentials"):
        deblais.solve(x, y, mass=m, options=deblais.Options(potentials=False))


def test_partial_geometry_wrappers_and_empty_gradient():
    torch = pytest.importorskip("torch")
    amount = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    loss = deblais.wasserstein2([0.0], [2.0], mass=amount)
    loss.backward()
    assert amount.grad.item() == 4
    amount.grad = None
    grid = deblais.solve_grid(np.array([2.0, 0.0]), np.array([0.0, 1.0]), mass=amount)
    grid.cost.backward()
    assert grid.cost.item() == 0.5 and amount.grad.item() == 1
    for power in (1.0, 2.0, 3.0):
        x = torch.tensor([0.0], requires_grad=True)
        result = deblais.solve(x, [2.0], a=[0.0], b=[0.0], mass=0.0, p=power)
        result.cost.backward()
        assert x.grad.item() == 0
    result = deblais.tune([0.0, 2.0], [1.0, 3.0], mass=0.5, max_seconds=1e-6, options=deblais.Options(threads=1))
    assert result.options.method == "multiscale" and result.options.threads == 1
    assert deblais.solve([0.0, 2.0], [1.0, 3.0], mass=0.5, options=result).cost == result.plan.cost
    assert deblais.recipe(1, 2, 2, partial=True).method == "multiscale"
    assert deblais.recipe(3, 100000, 100000, partial=True).method == "decomposition"


def test_partial_tuning_exercises_multiscale_methods():
    # This size normally makes tune() try multiscale/decomposition starts.
    points = np.zeros((251, 2))
    result = deblais.tune(points, points, mass=0.25, options=deblais.Options(threads=1))
    assert result.plan.cost == 0 and result.plan.mass.sum() == pytest.approx(0.25)
    assert {options.method for options, seconds in result.trials} >= {"simplex", "multiscale", "decomposition"}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("solver", ["geometric", "matrix", "jit"])
def test_rounded_capacity_sum_fills_every_target(dtype, solver):
    for seed in range(5):
        rng = np.random.default_rng(seed)
        a = (rng.random(8) + 1).astype(dtype)
        b = rng.random(6).astype(dtype)
        x, y = np.arange(8.0), np.arange(6.0)
        amount = b.sum()
        if solver == "matrix":
            plan = deblais.solve_matrix((x[:, None] - y) ** 2, a, b, mass=amount)
        elif solver == "jit":
            plan = solve_compiled(x, y, a, b, mass=amount)
        else:
            plan = deblais.solve(x, y, a, b, mass=amount)
        assert plan.status == "optimal"
        np.testing.assert_allclose(plan.dense().sum(0), b, rtol=0, atol=1e-15)
        assert np.all(plan.dense().sum(1) <= a.astype(float) + 1e-15)
        with pytest.raises(ValueError, match="exceeds"):
            deblais.solve(x, y, a, b, mass=float(amount) + 0.01)


def test_torch_rounded_capacity_sum_and_gradient():
    torch = pytest.importorskip("torch")
    b = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float32, requires_grad=True)
    a = torch.ones(8)
    plan = deblais.solve(torch.zeros(8), torch.full((6,), 2.0), a, b, mass=b.sum())
    plan.cost.backward()
    torch.testing.assert_close(plan.dense().sum(0), b)
    torch.testing.assert_close(b.grad, torch.full_like(b, 4.0))
    tuned = deblais.tune(
        torch.zeros(8),
        torch.full((6,), 2.0),
        a,
        b.detach(),
        mass=b.detach().sum(),
        max_seconds=1e-6,
        options=deblais.Options(threads=1),
    )
    repeated = deblais.solve(
        torch.zeros(8), torch.full((6,), 2.0), a, b.detach(), mass=b.detach().sum(), options=tuned.options
    )
    torch.testing.assert_close(repeated.cost, tuned.plan.cost)
    with pytest.raises(ValueError, match="integer"):
        deblais.solve(
            [0.0, 1.0],
            [2.0, 3.0],
            [1.0, 1.0],
            [1.0, 1.0],
            mass=np.nextafter(2.0, 0.0),
            options=deblais.Options(flows="integer"),
        )


@pytest.mark.parametrize("method", ["auto", "multiscale"])
def test_partial_grid_leaves_empty_cells_out(method):
    # Cut and fill: every cell is empty on one side.
    i, j = np.meshgrid(np.arange(40.0), np.arange(30.0), indexing="ij")
    height = np.sin(0.37 * i + 1) * np.cos(0.29 * j) + 0.3 * np.sin(0.11 * i * j)
    cut, fill = np.maximum(height, 0), np.maximum(-height, 0)
    amount = 0.8 * min(cut.sum(), fill.sum())
    plan = deblais.solve_grid(cut, fill, mass=amount, options=deblais.Options(method=method, threads=2))
    points = np.stack((i, j), -1).reshape(-1, 2)
    a, b = cut.ravel(), fill.ravel()
    kept = deblais.solve(
        points[a > 0], points[b > 0], a[a > 0], b[b > 0], mass=amount, options=deblais.Options(method=method, threads=2)
    )
    assert plan.status == kept.status == "optimal" and plan.method == kept.method
    assert plan.cost == pytest.approx(kept.cost, rel=1e-12)
    # The empty cells leave the solve, which costs what the occupied cells cost alone.
    assert plan.stats["pivots"] <= 2 * kept.stats["pivots"] + 64
    assert np.all(a[plan.source] > 0) and np.all(b[plan.target] > 0)
    # They still receive potentials: feasible, and the largest ones.
    slack = ((points[:, None] - points) ** 2).sum(-1) - plan.f[:, None] - plan.g - plan.potential_mass
    assert np.all(plan.f <= 0) and np.all(plan.g <= 0) and slack.min() >= -1e-9
    assert np.all((plan.f[a == 0] == 0) | (slack[a == 0].min(1) < 1e-9))
    assert np.all((plan.g[b == 0] == 0) | (slack[:, b == 0].min(0) < 1e-9))
    assert a @ plan.f + b @ plan.g + amount * plan.potential_mass == pytest.approx(plan.cost, rel=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("p", [1.0, 2.0])
@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("shift", [0.3, 6.0])
@pytest.mark.parametrize("mode", ["partial", "unbalanced"])
def test_partial_geometry_potentials_between_clouds_apart(dim, p, uniform, shift, mode):
    # Between clouds apart the potentials of the targets have a slope: the
    # bounds of the scans that certify the plan follow it for p = 2, and the
    # certified potentials must hold for every pair.
    rng = np.random.default_rng(7)
    n, m = 900, 1100
    x, y = rng.random((n, dim)), 1.5 * rng.random((m, dim)) + np.r_[shift, [0.2] * (dim - 1)]
    a, b = (np.ones(n), np.ones(m)) if uniform else (rng.random(n) + 0.1, rng.random(m) + 0.1)
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** p
    options = deblais.Options(method="decomposition", cell=128, min_size=100, threads=2)
    if mode == "partial":
        amount = 0.6 * min(a.sum(), b.sum())
        plan = deblais.solve(x, y, a, b, mass=amount, p=p, options=options)
        ref = deblais.solve_matrix(C, a, b, mass=amount)
    else:
        penalty = deblais.TV(float(np.quantile(C.min(1), 0.7)) / 2)
        plan = deblais.unbalanced.solve(x, y, a, b, penalty, p=p, options=options)
        ref = deblais.unbalanced.solve_matrix(C, a, b, penalty)
    assert plan.status == "optimal" and ref.status == "optimal"
    assert plan.cost == pytest.approx(ref.cost, rel=1e-11)
    offset = plan.potential_mass if mode == "partial" else 0.0
    slack = C - plan.f[:, None] - plan.g - offset
    assert slack.min() > -1e-9 * C.max()
