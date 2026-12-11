# SPDX-License-Identifier: MIT OR Apache-2.0
"""Small problems against POT: ot.partial for partial and unbalanced transport, ot.emd for balanced transport."""
import deblais
import numpy as np
import pytest
from penalties import sides

ot = pytest.importorskip("ot")


def distances(x, y, p):
    return np.linalg.norm(x[:, None] - y, axis=-1) ** p


def reference(a, b, costs, amount):
    """Plan and cost of POT for the amount, with the marginals as capacities."""
    plan = ot.partial.partial_wasserstein(a, b, costs, m=amount)
    assert plan.sum() == pytest.approx(amount, rel=1e-12)
    return plan, float(np.sum(plan * costs))


def check_partial(result, a, b, amount, costs, cost):
    assert result.status == "optimal"
    assert result.cost == pytest.approx(cost, rel=1e-9, abs=1e-12)
    assert result.transported_mass == pytest.approx(amount, rel=1e-15)
    plan = result.dense()
    assert np.sum(plan * costs) == pytest.approx(cost, rel=1e-9, abs=1e-12)
    assert plan.sum() == pytest.approx(amount, rel=1e-12)
    assert np.all(plan >= 0)
    assert np.all(plan.sum(1) <= a * (1 + 1e-12)) and np.all(plan.sum(0) <= b * (1 + 1e-12))
    return plan


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("p", [1.0, 2.0])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9, 1.0])
def test_partial_clouds(dimension, p, fraction):
    rng = np.random.default_rng([dimension, int(p), int(10 * fraction)])
    n, q = 31, 23
    x, y = rng.normal(size=(n, dimension)), rng.normal(size=(q, dimension)) + 0.5
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    amount = fraction * min(a.sum(), b.sum())
    costs = distances(x, y, p)
    expected, cost = reference(a, b, costs, amount)
    plan = check_partial(deblais.solve(x, y, a, b, mass=amount, p=p), a, b, amount, costs, cost)
    # Real capacities and generic points: the optimal plan is unique, except for |x - y| on the line.
    if dimension > 1 or p > 1:
        assert np.allclose(plan, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("method", ["simplex", "multiscale", "decomposition"])
@pytest.mark.parametrize("fraction", [0.3, 0.8])
def test_partial_methods(method, fraction):
    rng = np.random.default_rng([7, int(10 * fraction)])
    n, q = 60, 45
    x, y = rng.random((n, 2)), rng.random((q, 2))
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    amount = fraction * min(a.sum(), b.sum())
    costs = distances(x, y, 2)
    result = deblais.solve(
        x, y, a, b, mass=amount, options=deblais.Options(method=method, min_size=4, cell=4, sweeps=2, threads=2)
    )
    assert result.method == method
    check_partial(result, a, b, amount, costs, reference(a, b, costs, amount)[1])


def test_partial_line():
    rng = np.random.default_rng(11)
    x, y = rng.normal(size=(40, 1)), rng.normal(size=(35, 1)) + 1
    a, b = rng.random(40) + 0.1, rng.random(35) + 0.1
    amount = 0.6 * b.sum()
    for p in (1.0, 1.5, 2.0):
        costs = distances(x, y, p)
        result = deblais.solve(x, y, a, b, mass=amount, p=p, options=deblais.Options(method="line"))
        assert result.method == "line"
        check_partial(result, a, b, amount, costs, reference(a, b, costs, amount)[1])


@pytest.mark.parametrize("fraction", [0.25, 0.5, 1.0])
def test_partial_uniform_clouds(fraction):
    rng = np.random.default_rng(3)
    n, q = 48, 36
    x, y = rng.random((n, 2)), rng.random((q, 2))
    a, b = np.full(n, 1 / n), np.full(q, 1 / q)
    costs = distances(x, y, 2)
    # The sums of the uniform masses are one up to rounding, which POT does not absorb.
    amount = min(fraction, a.sum(), b.sum())
    check_partial(deblais.solve(x, y, mass=fraction), a, b, amount, costs, reference(a, b, costs, amount)[1])


@pytest.mark.parametrize("amount", [1, 20, 56])
def test_partial_integer_flows(amount):
    rng = np.random.default_rng(5)
    n, q = 29, 34
    x, y = rng.random((n, 3)), rng.random((q, 3))
    a, b = rng.integers(0, 6, n), rng.integers(0, 6, q)
    assert a.sum() == 56 and b.sum() == 84
    costs = distances(x, y, 2)
    cost = reference(a.astype(float), b.astype(float), costs, float(amount))[1]
    result = deblais.solve(x, y, a, b, mass=amount, options=deblais.Options(flows="integer"))
    plan = check_partial(result, a, b, amount, costs, cost)
    assert np.array_equal(plan, np.round(plan)) and plan.sum() == amount


@pytest.mark.parametrize("fraction", [0.2, 0.7, 1.0])
def test_partial_matrix(fraction):
    rng = np.random.default_rng(13)
    n, q = 26, 41
    costs = rng.random((n, q))
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    amount = fraction * min(a.sum(), b.sum())
    expected, cost = reference(a, b, costs, amount)
    plan = check_partial(deblais.solve_matrix(costs, a, b, mass=amount), a, b, amount, costs, cost)
    assert np.allclose(plan, expected, rtol=0, atol=1e-9)


def test_partial_grid():
    rng = np.random.default_rng(19)
    a, b = rng.random((6, 7)), rng.random((5, 8))
    amount = 0.4 * min(a.sum(), b.sum())
    x = np.stack(np.meshgrid(np.arange(6.0), np.arange(7.0), indexing="ij"), -1).reshape(-1, 2)
    y = np.stack(np.meshgrid(np.arange(5.0), np.arange(8.0), indexing="ij"), -1).reshape(-1, 2)
    costs = distances(x, y, 2)
    cost = reference(a.ravel(), b.ravel(), costs, amount)[1]
    check_partial(deblais.solve_grid(a, b, mass=amount), a.ravel(), b.ravel(), amount, costs, cost)
    assert deblais.wasserstein2(x, y, a.ravel(), b.ravel(), mass=amount) == pytest.approx(cost, rel=1e-9)


def penalized(plan, a, b, costs, penalty):
    return np.sum(plan * costs) + penalty * (abs(plan.sum(1) - a).sum() + abs(plan.sum(0) - b).sum())


@pytest.mark.parametrize("penalty", [0.02, 0.1, 0.3, 2.0])
def test_unbalanced_matrix(penalty):
    # POT gives the price of a unit, twice the penalty, and wants totals of at most one.
    rng = np.random.default_rng(23)
    n, q = 26, 41
    costs = rng.random((n, q))
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    a, b = a / (1.3 * a.sum()), b / b.sum()
    expected = ot.partial.partial_wasserstein_lagrange(a, b, costs, reg_m=2 * penalty)
    result = deblais.unbalanced.solve_matrix(costs, a, b, *sides(penalty))
    assert result.status == "optimal"
    assert result.cost == pytest.approx(penalized(expected, a, b, costs, penalty), rel=1e-9)
    assert result.transported_mass == pytest.approx(expected.sum(), rel=1e-9)
    assert np.allclose(result.dense(), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_unbalanced_clouds(dimension, p):
    rng = np.random.default_rng(29 + dimension)
    n, q = 31, 37
    x, y = rng.random((n, dimension)), rng.random((q, dimension)) + 0.2
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    a, b = a / a.sum(), b / (1.2 * b.sum())
    costs = distances(x, y, p)
    for penalty in np.quantile(costs, [0.02, 0.2, 0.6]) / 2:
        expected = ot.partial.partial_wasserstein_lagrange(a, b, costs, reg_m=2 * penalty)
        result = deblais.unbalanced.solve(x, y, a, b, *sides(penalty), p=p)
        assert result.status == "optimal"
        assert result.cost == pytest.approx(penalized(expected, a, b, costs, penalty), rel=1e-9)
        assert result.transported_mass == pytest.approx(expected.sum(), rel=1e-9)
        assert 0 < result.transported_mass < b.sum()


def test_unbalanced_convention_of_ot_solve():
    # The same penalty means the same objective. POT minimizes it by L-BFGS-B, from above.
    rng = np.random.default_rng(31)
    costs = rng.random((7, 9))
    a, b = rng.random(7) + 0.1, rng.random(9) + 0.1
    for penalty in (0.02, 0.2):
        approximate = ot.solve(costs, a, b, unbalanced=penalty, unbalanced_type="TV")
        value = penalized(np.asarray(approximate.plan), a, b, costs, penalty)
        assert float(approximate.value) == pytest.approx(value, rel=1e-9)
        exact = deblais.unbalanced.solve_matrix(costs, a, b, *sides(penalty, "TV"))
        assert exact.cost <= value * (1 + 1e-9)
        assert exact.cost == pytest.approx(penalized(exact.dense(), a, b, costs, penalty), rel=1e-12)


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_balanced_clouds(dimension, p):
    rng = np.random.default_rng([23, dimension, int(p)])
    n, q = 37, 28
    x, y = rng.normal(size=(n, dimension)), rng.normal(size=(q, dimension))
    a, b = rng.random(n) + 0.1, rng.random(q) + 0.1
    a, b = a / a.sum(), b / b.sum()
    costs = distances(x, y, p)
    expected = ot.emd(a, b, costs)
    result = deblais.solve(x, y, a, b, p=p)
    assert result.status == "optimal"
    assert result.cost == pytest.approx(np.sum(expected * costs), rel=1e-9)
    if dimension > 1 or p > 1:
        assert np.allclose(result.dense(), expected, rtol=0, atol=1e-9)


def test_balanced_assignment_and_matrix():
    rng = np.random.default_rng(29)
    n = 50
    x, y = rng.random((n, 2)), rng.random((n, 2))
    uniform = np.full(n, 1 / n)
    costs = distances(x, y, 2)
    assert deblais.solve(x, y).cost == pytest.approx(ot.emd2(uniform, uniform, costs), rel=1e-9)
    costs = rng.random((n, n + 7))
    a, b = rng.random(n) + 0.1, rng.random(n + 7) + 0.1
    a, b = a / a.sum(), b / b.sum()
    assert deblais.solve_matrix(costs, a, b).cost == pytest.approx(ot.emd2(a, b, costs), rel=1e-9)
