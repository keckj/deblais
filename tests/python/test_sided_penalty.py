# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with a total variation penalty per side, against an independent linear program."""
import math

import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
from penalties import sides

INF = math.inf


def reference(cost, a, b, sources, targets, allowed=None):
    """The penalized problem itself: a plan and four slacks. An infinite penalty closes the slacks of its side."""
    n, m = cost.shape
    i, j = np.nonzero(np.ones_like(cost, dtype=bool) if allowed is None else allowed)
    rows, cols = np.eye(n)[i].T, np.eye(m)[j].T
    # P1 - a = s+ - s-  and  P^T1 - b = t+ - t-
    equalities = np.block(
        [[rows, -np.eye(n), np.eye(n), np.zeros((n, 2 * m))], [cols, np.zeros((m, 2 * n)), -np.eye(m), np.eye(m)]]
    )
    prices = np.r_[
        cost[i, j],
        np.full(2 * n, 0.0 if sources == INF else sources),
        np.full(2 * m, 0.0 if targets == INF else targets),
    ]
    bounds = (
        [(0, None)] * len(i)
        + [(0, 0 if sources == INF else None)] * (2 * n)
        + [(0, 0 if targets == INF else None)] * (2 * m)
    )
    result = linprog(prices, A_eq=equalities, b_eq=np.r_[a, b], bounds=bounds)
    assert result.status == 0
    return result.fun


def paid(penalty, amounts):
    return 0.0 if penalty == INF else penalty * abs(amounts).sum()


def check_plan(plan, cost, a, b, sources, targets, expected, allowed=None):
    assert plan.status == "optimal"
    assert plan.shape == cost.shape
    assert plan.potential_mass is None
    assert np.all(plan.mass > 0) and np.all(np.isfinite(plan.mass))
    assert list(zip(plan.source, plan.target)) == sorted(set(zip(plan.source, plan.target)))
    if allowed is not None:
        assert np.all(allowed[plan.source, plan.target])
    P = plan.dense()
    scale = max(float(a.sum()), float(b.sum()), np.finfo(float).tiny)
    finite = [v for v in (sources, targets) if v != INF]
    value = max(abs(expected), max(finite) * scale, np.finfo(float).tiny)
    out, into = P.sum(1), P.sum(0)
    assert abs(plan.transported_mass - P.sum()) <= 2e-12 * scale
    # The side that pays more holds at most its masses, and exactly them when it is fixed.
    if sources >= targets:
        assert np.all(out <= a + 2e-12 * scale)
    if targets >= sources:
        assert np.all(into <= b + 2e-12 * scale)
    if sources == INF:
        np.testing.assert_allclose(out, a, atol=2e-12 * scale, rtol=0)
    if targets == INF:
        np.testing.assert_allclose(into, b, atol=2e-12 * scale, rtol=0)
    assert abs(plan.cost - expected) <= 2e-9 * value
    assert abs((P * cost).sum() + paid(sources, out - a) + paid(targets, into - b) - plan.cost) <= 2e-11 * value
    # The dual of the penalized problem: potentials within the penalty of their side, below the costs.
    f, g = plan.f, plan.g
    assert np.all(abs(f) <= sources) and np.all(abs(g) <= targets)
    slack = cost - f[:, None] - g
    assert np.min(slack if allowed is None else slack[allowed]) >= -2e-12 * max(1.0, abs(cost).max())
    assert abs(a @ f + b @ g - plan.cost) <= 2e-10 * value
    np.testing.assert_allclose(plan.mass * slack[plan.source, plan.target], 0, atol=2e-10 * value, rtol=0)
    # Mass that stays has the potential of the penalty, mass that is created its opposite.
    for penalty, left, potential in ((sources, a - out, f), (targets, b - into, g)):
        if penalty != INF:
            np.testing.assert_allclose(np.maximum(left, 0) * (penalty - potential), 0, atol=2e-10 * value, rtol=0)
            np.testing.assert_allclose(np.maximum(-left, 0) * (penalty + potential), 0, atol=2e-10 * value, rtol=0)


def problem(rng, n, m, integer=False):
    cost = rng.integers(0, 9, (n, m)).astype(float) if integer else rng.random((n, m)) * rng.choice([1e-3, 1.0, 40.0])
    a = rng.integers(0, 5, n).astype(float) if integer else rng.random(n) * (rng.random(n) > 0.2)
    b = rng.integers(0, 5, m).astype(float) if integer else 1.7 * rng.random(m) * (rng.random(m) > 0.2)
    return cost, a, b


def pairs(top, rng=None):
    tie = top if rng is None else float(rng.random()) * top
    return [
        (0.05 * top, 0.2 * top),
        (0.2 * top, 0.05 * top),
        (0.1 * top, INF),
        (INF, 0.1 * top),
        (0.0, 0.3 * top),
        (0.3 * top, 0.0),
        (0.4 * top, 3.0 * top),
        (3.0 * top, 0.4 * top),
        (0.25 * tie, 0.75 * tie),
        (2.0 * top, INF),
        (INF, 0.0),
        (0.0, INF),
    ]


@pytest.mark.parametrize("seed", range(40))
def test_sided_matrix_against_lp(seed):
    rng = np.random.default_rng(seed + 9700)
    n, m = rng.integers(1, 9, 2)
    cost, a, b = problem(rng, n, m, integer=seed % 4 == 0)
    top = cost.max() if cost.max() > 0 else 1.0
    for sources, targets in pairs(top, rng):
        expected = reference(cost, a, b, sources, targets)
        plan = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(sources), deblais.TV(targets))
        check_plan(plan, cost, a, b, sources, targets, expected)
        transposed = deblais.unbalanced.solve_matrix(cost.T.copy(), b, a, *sides([targets, sources], "tv"))
        check_plan(transposed, cost.T, b, a, targets, sources, expected)
    # The same penalty twice is the problem of one penalty.
    one = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(0.31 * top))
    two = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(0.31 * top), deblais.TV(0.31 * top))
    assert one.cost == two.cost and np.array_equal(one.dense(), two.dense())
    assert np.array_equal(one.f, two.f) and np.array_equal(one.g, two.g)


@pytest.mark.parametrize("seed", range(20))
def test_sided_sparse_against_lp(seed):
    rng = np.random.default_rng(seed + 9800)
    n, m = rng.integers(2, 9, 2)
    cost, a, b = problem(rng, n, m)
    allowed = rng.random((n, m)) < 0.45
    stored = sparse.csr_matrix((cost[allowed], np.nonzero(allowed)), shape=(n, m))
    top = cost.max()
    for sources, targets in pairs(top):
        # A fixed side needs a route to each of its masses.
        if (sources == INF and np.any(a[~allowed.any(1)] > 0)) or (targets == INF and np.any(b[~allowed.any(0)] > 0)):
            with pytest.raises(ValueError, match="route"):
                deblais.unbalanced.solve_matrix(stored, a, b, deblais.TV(sources), deblais.TV(targets))
            continue
        expected = reference(cost, a, b, sources, targets, allowed)
        plan = deblais.unbalanced.solve_matrix(stored, a, b, deblais.TV(sources), deblais.TV(targets))
        check_plan(plan, cost, a, b, sources, targets, expected, allowed)


def test_sided_reads_like_the_example_of_the_documentation():
    # Two depots with a unit each, a site at 1 that asks for three.
    x, y = np.array([0.0, 10.0]), np.array([1.0])
    a, b = np.ones(2), np.array([3.0])
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(2.0))
    assert plan.cost == 7 and plan.transported_mass == 1  # 1 + 2 * (1 + 2)
    # Dearer targets: a missing unit costs 4, or 1 + 2 once created on the near depot.
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(2.0), deblais.TV(4.0))
    assert plan.cost == 9 and plan.transported_mass == 3 and list(plan.source) == [0] and list(plan.mass) == [3.0]
    assert plan.f[0] == -2 and plan.g[0] == 3
    # Fixed targets: the same plan whatever their penalty would be.
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(2.0), deblais.Fixed())
    assert plan.cost == 9 and list(plan.mass) == [3.0]
    # Fixed sources: the far depot ships its unit, 81.
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.TV(2.0))
    assert plan.cost == 84 and plan.transported_mass == 2
    # A depot without mass is still a place where mass is created.
    plan = deblais.unbalanced.solve(x, y, np.array([0.0, 1.0]), b, deblais.TV(2.0), deblais.TV(4.0))
    assert plan.cost == 11 and list(plan.source) == [0] and list(plan.mass) == [3.0]


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("p", [1, 2, 1.5, 0.5])
@pytest.mark.parametrize("method", ["auto", "simplex", "line", "multiscale", "decomposition"])
def test_sided_geometry_against_lp(dim, p, method):
    if method == "line" and (dim != 1 or p < 1):
        pytest.skip("the line needs dimension 1 and a convex cost")
    rng = np.random.default_rng(9900 + 10 * dim + int(4 * p))
    n, m = 23, 17
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.15
    a, b = rng.random(n) * (rng.random(n) > 0.15), rng.random(m) * (rng.random(m) > 0.15)
    cost = np.linalg.norm(x[:, None] - y, axis=-1) ** p
    for sources, targets in pairs(float(np.median(cost))):
        expected = reference(cost, a, b, sources, targets)
        plan = deblais.unbalanced.solve(
            x, y, a, b, deblais.TV(sources), deblais.TV(targets), p=p, options=deblais.Options(method=method)
        )
        check_plan(plan, cost, a, b, sources, targets, expected)
        assert plan.p == p
        auto = "multiscale"
        assert plan.method == (auto if method == "auto" else method)
        swapped = deblais.unbalanced.solve(
            y,
            x,
            b,
            a,
            deblais.TV(targets),
            deblais.TV(sources),
            p=p,
            options=deblais.Options(method=method, orientation="swapped"),
        )
        check_plan(swapped, cost.T, b, a, targets, sources, expected)
        kept = deblais.unbalanced.solve(
            x,
            y,
            a,
            b,
            deblais.TV(sources),
            deblais.TV(targets),
            p=p,
            options=deblais.Options(method=method, orientation="swapped"),
        )
        check_plan(kept, cost, a, b, sources, targets, expected)


@pytest.mark.parametrize("seed", range(8))
def test_sided_hierarchy_matches_the_simplex(seed):
    rng = np.random.default_rng(seed + 9950)
    dim = 2 + seed % 2
    n, m = 900 + 40 * seed, 1100 - 30 * seed
    x, y = rng.random((n, dim)), rng.random((m, dim)) * 1.2
    a, b = rng.random(n) * (rng.random(n) > 0.1), rng.random(m) * (rng.random(m) > 0.1)
    sources, targets = [(0.004, 0.02), (0.03, 0.001), (0.01, INF), (INF, 0.02)][seed % 4]
    plain = deblais.unbalanced.solve(
        x, y, a, b, deblais.TV(sources), deblais.TV(targets), options=deblais.Options(method="simplex")
    )
    assert plain.status == "optimal"
    for method in ("multiscale", "decomposition"):
        plan = deblais.unbalanced.solve(
            x, y, a, b, deblais.TV(sources), deblais.TV(targets), options=deblais.Options(method=method, threads=2)
        )
        assert plan.status == "optimal" and plan.method == method
        assert plan.cost == pytest.approx(plain.cost, rel=1e-11)
        assert plan.transported_mass == pytest.approx(plain.transported_mass, rel=1e-9)
        assert np.all(abs(plan.f) <= sources) and np.all(abs(plan.g) <= targets)
        assert a @ plan.f + b @ plan.g == pytest.approx(plan.cost, rel=1e-10)


def test_sided_wrappers_grid_and_implicit_masses():
    rng = np.random.default_rng(9960)
    a, b = rng.random((6, 7)) * (rng.random((6, 7)) > 0.4), rng.random((5, 8)) * (rng.random((5, 8)) > 0.4)
    x = np.stack(np.meshgrid(np.arange(6.0), np.arange(7.0), indexing="ij"), -1).reshape(-1, 2)
    y = np.stack(np.meshgrid(np.arange(5.0), np.arange(8.0), indexing="ij"), -1).reshape(-1, 2)
    cost = ((x[:, None] - y) ** 2).sum(-1)
    for sources, targets in ((0.5, 4.0), (4.0, 0.5), (1.0, INF), (INF, 1.0)):
        expected = reference(cost, a.ravel(), b.ravel(), sources, targets)
        plan = deblais.unbalanced.solve_grid(a, b, deblais.TV(sources), deblais.TV(targets))
        check_plan(plan, cost, a.ravel(), b.ravel(), sources, targets, expected)
        cloud = deblais.unbalanced.solve(x, y, a.ravel(), b.ravel(), deblais.TV(sources), deblais.TV(targets))
        assert cloud.cost == pytest.approx(expected, rel=1e-9)
    # On the same grid every mass can be created in place, at the smaller penalty: the plan of that
    # penalty alone, and what the dearer side still lacks, created where it is.
    other = rng.random((6, 7))
    same = deblais.unbalanced.solve_grid(a, other, deblais.TV(0.5), deblais.TV(4.0))
    one = deblais.unbalanced.solve_grid(a, other, deblais.TV(0.5))
    assert same.cost == pytest.approx(one.cost, rel=1e-12)
    np.testing.assert_allclose(same.dense().sum(0), other.ravel(), rtol=1e-12)
    created = same.dense() - one.dense()
    assert np.all(created >= -1e-15) and np.count_nonzero(created - np.diag(np.diag(created))) == 0
    # Omitted masses are uniform probabilities on each side.
    cost = rng.random((4, 6))
    plan = deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(0.2), deblais.TV(0.5))
    check_plan(
        plan,
        cost,
        np.full(4, 0.25),
        np.full(6, 1 / 6),
        0.2,
        0.5,
        reference(cost, np.full(4, 0.25), np.full(6, 1 / 6), 0.2, 0.5),
    )
    tuned = deblais.unbalanced.tune(x, y, a.ravel(), b.ravel(), deblais.TV(0.5), deblais.TV(2.0), max_seconds=1)
    assert tuned.plan.cost == pytest.approx(
        reference(((x[:, None] - y) ** 2).sum(-1), a.ravel(), b.ravel(), 0.5, 2.0), rel=1e-9
    )


def test_sided_jit():
    pytest.importorskip("symox", minversion="0.1.2")
    rng = np.random.default_rng(9970)
    x, y = rng.random((9, 2)), rng.random((7, 2))
    a, b = rng.random(9), rng.random(7)
    u, v = deblais.symbols(2)
    cost = 4 * (x[:, None, 0] - y[:, 0]) ** 2 + abs(x[:, None, 1] - y[:, 1])
    for sources, targets in ((0.1, 0.4), (0.4, 0.1), (0.2, INF), (INF, 0.2)):
        try:
            plan = deblais.unbalanced.solve(
                x, y, a, b, deblais.TV(sources), deblais.TV(targets), cost=4 * (u[0] - v[0]) ** 2 + abs(u[1] - v[1])
            )
        except RuntimeError as error:  # no compiler
            pytest.skip(str(error))
        check_plan(plan, cost, a, b, sources, targets, reference(cost, a, b, sources, targets))


def test_sided_degenerate_sides_and_integer_flows():
    cost = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]])
    # Without sources the targets stay; with fixed targets the sources create all of it.
    a, b = np.zeros(2), np.array([1.0, 2.0, 3.0])
    for sources, targets in ((10.0, 20.0), (20.0, 10.0), (1.0, INF), (0.5, 3.0)):
        plan = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(sources), deblais.TV(targets))
        check_plan(plan, cost, a, b, sources, targets, reference(cost, a, b, sources, targets))
    for sources, targets in ((10.0, 20.0), (INF, 5.0), (5.0, INF)):
        plan = deblais.unbalanced.solve_matrix(cost, np.zeros(2), np.zeros(3), deblais.TV(sources), deblais.TV(targets))
        assert plan.status == "optimal" and len(plan.mass) == 0 and plan.cost == 0
    a, b = np.array([3.0, 4.0]), np.array([2.0, 2.0, 5.0])
    for sources, targets in ((1.6, 2.5), (2.5, 1.6), (1.0, INF), (INF, 1.0)):
        plan = deblais.unbalanced.solve_matrix(
            cost, a, b, deblais.TV(sources), deblais.TV(targets), options=deblais.Options(flows="integer")
        )
        check_plan(plan, cost, a, b, sources, targets, reference(cost, a, b, sources, targets))
        assert plan.stats["integer_flows"] and np.all(plan.mass == np.round(plan.mass))
        without = deblais.unbalanced.solve_matrix(
            cost, a, b, deblais.TV(sources), deblais.TV(targets), options=deblais.Options(potentials=False)
        )
        assert without.f is None and without.g is None and without.cost == plan.cost


def test_sided_validation():
    cost = np.array([[1.0, 2.0], [3.0, 4.0]])
    x, y = np.zeros((2, 2)), np.ones((2, 2))
    for pair in ((-1.0, 1.0), (1.0, -1.0), (INF, INF), (math.nan, 1.0), (1.0, math.nan), (INF, -1.0)):
        with pytest.raises(ValueError, match="penalt|two fixed sides"):
            deblais.unbalanced.solve_matrix(cost, None, None, *sides(pair))
        with pytest.raises(ValueError, match="penalt|two fixed sides"):
            deblais.unbalanced.solve(x, y, None, None, *sides(pair))
    with pytest.raises(TypeError, match="positional"):
        deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(1.0), deblais.TV(2.0), deblais.TV(3.0))
    with pytest.raises(TypeError, match="partial transport"):
        deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(1.0), deblais.TV(2.0), mass=0.5)
    with pytest.raises(ValueError, match="nonnegative costs"):
        deblais.unbalanced.solve_matrix(cost - 2, None, None, deblais.TV(1.0), deblais.TV(2.0))
    # One infinite penalty alone would be for both sides: a balanced problem, asked otherwise.
    with pytest.raises(ValueError, match="two fixed sides"):
        deblais.unbalanced.solve_matrix(cost, None, None, *sides(INF))


def test_sided_gradients():
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    C = torch.tensor([[1.0, 5.0, 9.0], [6.0, 2.0, 8.0]], **double)
    a, b = torch.tensor([1.0, 3.0], **double), torch.tensor([2.0, 2.5, 1.0], **double)
    for pair in ((2.0, 5.5), (5.5, 2.0), (1.3, 30.0)):
        for tensor in (C, a, b):
            tensor.grad = None
        sources, targets = torch.tensor(pair[0], **double), torch.tensor(pair[1], **double)
        plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(sources), deblais.TV(targets))
        plan.cost.backward()
        dense = plan.dense().detach()
        torch.testing.assert_close(C.grad, dense)
        torch.testing.assert_close(a.grad, plan.f.detach())
        torch.testing.assert_close(b.grad, plan.g.detach())
        assert sources.grad.item() == pytest.approx(abs(dense.sum(1) - a.detach()).sum().item())
        assert targets.grad.item() == pytest.approx(abs(dense.sum(0) - b.detach()).sum().item())
        eps = 1e-6
        values = [a.detach().numpy(), b.detach().numpy(), np.array(pair[0]), np.array(pair[1])]
        for slot, gradient in enumerate((a.grad, b.grad, sources.grad, targets.grad)):
            for index in range(values[slot].size):
                moved = [v.copy() for v in values]
                moved[slot].reshape(-1)[index] += eps
                q = deblais.unbalanced.solve_matrix(
                    C.detach().numpy(), moved[0], moved[1], deblais.TV(float(moved[2])), deblais.TV(float(moved[3]))
                )
                assert (q.cost - plan.cost.item()) / eps == pytest.approx(gradient.flatten()[index].item(), abs=1e-6)
    # A fixed side has no derivative in its penalty; the other one keeps its own.
    lone = torch.tensor(2.0, **double)
    plan = deblais.unbalanced.solve_matrix(C.detach(), a.detach(), b.detach(), deblais.TV(lone), deblais.Fixed())
    plan.cost.backward()
    assert lone.grad.item() == pytest.approx(abs(plan.dense().sum(1) - a.detach()).sum().item())

    x = torch.tensor([[0.0, 0.0], [1.0, 0.2], [5.0, 5.0]], **double)
    y = torch.tensor([[0.1, 0.1], [1.2, 0.0]], dtype=torch.float64)
    weights = torch.tensor([1.0, 2.0, 1.0], **double)
    plan = deblais.unbalanced.solve(
        x, y, weights, torch.tensor([1.5, 4.0], dtype=torch.float64), deblais.TV(0.5), deblais.TV(3.0)
    )
    plan.cost.backward()
    dense = plan.dense().detach()
    expected = 2 * (dense[:, :, None] * (x.detach()[:, None] - y)).sum(1)
    torch.testing.assert_close(x.grad, expected)
    torch.testing.assert_close(weights.grad, plan.f.detach())
