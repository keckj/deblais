# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with total variation penalties, against an independent linear program."""
import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
from penalties import sides


def reference(cost, a, b, penalty, allowed=None):
    """The penalized problem itself: a plan and four slacks, with no bound on the marginals of the plan."""
    n, m = cost.shape
    i, j = np.nonzero(np.ones_like(cost, dtype=bool) if allowed is None else allowed)
    rows, cols = np.eye(n)[i].T, np.eye(m)[j].T
    # P1 - a = s+ - s-  and  P^T1 - b = t+ - t-
    equalities = np.block(
        [[rows, -np.eye(n), np.eye(n), np.zeros((n, 2 * m))], [cols, np.zeros((m, 2 * n)), -np.eye(m), np.eye(m)]]
    )
    result = linprog(
        np.r_[cost[i, j], np.full(2 * (n + m), penalty)], A_eq=equalities, b_eq=np.r_[a, b], bounds=(0, None)
    )
    assert result.status == 0
    return result.fun


def objective(P, cost, a, b, penalty):
    return (P * cost).sum() + penalty * (abs(P.sum(1) - a).sum() + abs(P.sum(0) - b).sum())


def check_plan(plan, cost, a, b, penalty, expected, allowed=None):
    assert plan.status == "optimal"
    assert plan.shape == cost.shape
    assert plan.potential_mass is None
    assert np.all(plan.mass > 0) and np.all(np.isfinite(plan.mass))
    assert list(zip(plan.source, plan.target)) == sorted(set(zip(plan.source, plan.target)))
    if allowed is not None:
        assert np.all(allowed[plan.source, plan.target])
    P = plan.dense()
    scale = max(float(a.sum()), float(b.sum()), np.finfo(float).tiny)
    value = max(abs(expected), penalty * scale, np.finfo(float).tiny)
    assert abs(plan.transported_mass - P.sum()) <= 2e-12 * scale
    assert np.all(P.sum(1) <= a + 2e-12 * scale) and np.all(P.sum(0) <= b + 2e-12 * scale)
    assert abs(plan.cost - expected) <= 2e-9 * value
    assert abs(objective(P, cost, a, b, penalty) - plan.cost) <= 2e-12 * value
    # The dual of the penalized problem: potentials within the penalty, below the costs.
    f, g = plan.f, plan.g
    assert np.all(abs(f) <= penalty) and np.all(abs(g) <= penalty)
    slack = cost - f[:, None] - g
    assert np.min(slack if allowed is None else slack[allowed]) >= -2e-12 * max(1.0, abs(cost).max())
    assert abs(a @ f + b @ g - plan.cost) <= 2e-10 * value
    np.testing.assert_allclose(plan.mass * slack[plan.source, plan.target], 0, atol=2e-10 * value, rtol=0)
    # A source that keeps mass has the potential of the penalty.
    np.testing.assert_allclose((a - P.sum(1)) * (penalty - f), 0, atol=2e-10 * value, rtol=0)
    np.testing.assert_allclose((b - P.sum(0)) * (penalty - g), 0, atol=2e-10 * value, rtol=0)


def problem(rng, n, m, integer=False):
    cost = rng.integers(0, 9, (n, m)).astype(float) if integer else rng.random((n, m)) * rng.choice([1e-3, 1.0, 40.0])
    a = rng.integers(0, 5, n).astype(float) if integer else rng.random(n) * (rng.random(n) > 0.2)
    b = rng.integers(0, 5, m).astype(float) if integer else 1.7 * rng.random(m) * (rng.random(m) > 0.2)
    return cost, a, b


@pytest.mark.parametrize("seed", range(40))
def test_unbalanced_matrix_against_lp(seed):
    rng = np.random.default_rng(seed + 9100)
    n, m = rng.integers(1, 9, 2)
    cost, a, b = problem(rng, n, m, integer=seed % 4 == 0)
    top = cost.max() if cost.max() > 0 else 1.0
    # Half of a price of the matrix makes a tie; past half the largest price everything ships.
    penalties = [0.0, 0.05 * top, 0.31 * top, 0.5 * float(rng.choice(cost.ravel())), 0.5 * top, 3.0 * top]
    for penalty in penalties:
        expected = reference(cost, a, b, penalty)
        plan = deblais.unbalanced.solve_matrix(cost, a, b, *sides(penalty))
        check_plan(plan, cost, a, b, penalty, expected)
        transposed = deblais.unbalanced.solve_matrix(cost.T.copy(), b, a, *sides(penalty, "tv"))
        assert transposed.cost == pytest.approx(plan.cost, rel=1e-12, abs=1e-300)
    assert deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(3.0 * top)).transported_mass == pytest.approx(
        min(a.sum(), b.sum()), rel=1e-12
    )


@pytest.mark.parametrize("seed", range(20))
def test_unbalanced_sparse_against_lp(seed):
    rng = np.random.default_rng(seed + 9200)
    n, m = rng.integers(2, 9, 2)
    cost, a, b = problem(rng, n, m)
    allowed = rng.random((n, m)) < 0.45
    stored = sparse.csr_matrix((cost[allowed], np.nonzero(allowed)), shape=(n, m))
    for penalty in (0.0, 0.2 * cost.max(), 0.5 * cost.max(), 5.0 * cost.max()):
        expected = reference(cost, a, b, penalty, allowed)
        plan = deblais.unbalanced.solve_matrix(stored, a, b, *sides(penalty))
        check_plan(plan, cost, a, b, penalty, expected, allowed)


def test_unbalanced_reads_like_the_example_of_the_documentation():
    x, y = np.array([0.0, 1.0, 2.0, 10.0]), np.array([0.1, 1.3, 2.6])
    a, b = np.ones(4), np.ones(3)
    # The pairs cost 0.01, 0.09 and 0.36: one ships while it costs less than twice the penalty.
    for penalty, shipped, cost in (
        (0.004, 0, 0.028),
        (0.02, 1, 0.11),
        (0.1, 2, 0.4),
        (0.2, 3, 0.66),
        (100.0, 3, 100.46),
    ):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty))
        assert plan.status == "optimal" and plan.transported_mass == shipped
        assert plan.cost == pytest.approx(cost, rel=1e-12)
        assert len(plan.mass) == shipped and np.all(plan.source == plan.target)
        assert plan.f[3] == penalty  # the outlier keeps its mass


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("p", [1, 2, 1.5, 0.5])
@pytest.mark.parametrize("method", ["auto", "simplex", "line", "multiscale", "decomposition"])
def test_unbalanced_geometry_against_lp(dim, p, method):
    if method == "line" and (dim != 1 or p < 1):
        pytest.skip("the line needs dimension 1 and a convex cost")
    rng = np.random.default_rng(9300 + 10 * dim + int(4 * p))
    n, m = 23, 17
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.15
    a, b = rng.random(n) * (rng.random(n) > 0.15), rng.random(m) * (rng.random(m) > 0.15)
    cost = np.linalg.norm(x[:, None] - y, axis=-1) ** p
    for penalty in (0.0, 0.02, 0.5 * np.median(cost), 10.0):
        expected = reference(cost, a, b, penalty)
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty), p=p, options=deblais.Options(method=method))
        check_plan(plan, cost, a, b, penalty, expected)
        assert plan.p == p
        auto = "multiscale"
        assert plan.method == (auto if method == "auto" else method)
        swapped = deblais.unbalanced.solve(
            y, x, b, a, *sides(penalty), p=p, options=deblais.Options(method=method, orientation="swapped")
        )
        assert swapped.cost == pytest.approx(plan.cost, rel=1e-11, abs=1e-300)


@pytest.mark.parametrize("seed", range(12))
def test_unbalanced_hierarchy_matches_the_simplex(seed):
    # Small levels and cells: the coarse levels and the sweeps of the cells
    # carry the price. Seed 0 has aligned points at p = 1, whose arcs tie.
    rng = np.random.default_rng(9350 + seed)
    dim, p = (1, 1) if seed == 0 else (1 + seed % 3, (1, 2, 1.5)[seed % 3])
    n, m = rng.integers(300, 600, 2)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.1
    integer = seed % 2 == 1
    a = rng.integers(1, 5, n).astype(float) if integer else rng.random(n)
    b = rng.integers(1, 5, m).astype(float) if integer else rng.random(m) * 1.3
    a[: n // 5] *= seed % 4 == 0
    penalty = 10.0 if seed == 0 else (0.005, 0.03, 0.2, 1.0, 8.0)[seed % 5]
    reference_plan = deblais.unbalanced.solve(
        x, y, a, b, *sides(penalty), p=p, options=deblais.Options(method="simplex")
    )
    assert reference_plan.status == "optimal"
    for method in ("multiscale", "decomposition"):
        plan = deblais.unbalanced.solve(
            x, y, a, b, *sides(penalty), p=p, options=deblais.Options(method=method, min_size=16, cell=64)
        )
        assert plan.status == "optimal" and plan.method == method
        assert plan.cost == pytest.approx(reference_plan.cost, rel=1e-11, abs=1e-12)
        assert plan.transported_mass <= min(a.sum(), b.sum()) * (1 + 1e-12)


def test_unbalanced_matches_the_partial_plan_of_its_amount():
    rng = np.random.default_rng(9400)
    x, y = rng.random((60, 2)), rng.random((45, 2)) + 0.3
    a, b = rng.random(60), rng.random(45)
    previous = 0.0
    for penalty in (0.01, 0.05, 0.2, 0.6, 5.0):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty))
        amount = plan.transported_mass
        assert amount >= previous
        previous = amount
        linear = plan.cost - penalty * (a.sum() + b.sum() - 2 * amount)
        if 0 < amount < min(a.sum(), b.sum()) * (1 - 1e-9):
            partial = deblais.solve(x, y, a, b, mass=amount)
            assert partial.cost == pytest.approx(linear, rel=1e-9)
            # The last unit costs twice the penalty: one for each side it leaves alone otherwise.
            assert partial.potential_mass <= 2 * penalty * (1 + 1e-9)
            more = deblais.solve(x, y, a, b, mass=min(amount * 1.02, min(a.sum(), b.sum())))
            assert more.potential_mass >= 2 * penalty * (1 - 1e-9)
    # A large penalty ships all it can and pays for the difference of the totals.
    full = deblais.solve(x, y, a, b, mass=min(a.sum(), b.sum()))
    assert plan.cost == pytest.approx(full.cost + 5.0 * abs(a.sum() - b.sum()), rel=1e-10)
    balanced = deblais.solve(x, y, a, b * a.sum() / b.sum())
    scaled = deblais.unbalanced.solve(x, y, a, b * a.sum() / b.sum(), deblais.TV(1e3))
    assert scaled.cost == pytest.approx(balanced.cost, rel=1e-9)


def test_unbalanced_wrappers_grid_jit_and_implicit_masses():
    rng = np.random.default_rng(9500)
    a, b = rng.random((6, 7)) * (rng.random((6, 7)) > 0.4), rng.random((5, 8)) * (rng.random((5, 8)) > 0.4)
    x = np.stack(np.meshgrid(np.arange(6.0), np.arange(7.0), indexing="ij"), -1).reshape(-1, 2)
    y = np.stack(np.meshgrid(np.arange(5.0), np.arange(8.0), indexing="ij"), -1).reshape(-1, 2)
    cost = ((x[:, None] - y) ** 2).sum(-1)
    for penalty in (0.5, 4.0):
        expected = reference(cost, a.ravel(), b.ravel(), penalty)
        plan = deblais.unbalanced.solve_grid(a, b, *sides(penalty))
        check_plan(plan, cost, a.ravel(), b.ravel(), penalty, expected)
        cloud = deblais.unbalanced.solve(x, y, a.ravel(), b.ravel(), *sides(penalty))
        assert cloud.cost == pytest.approx(expected, rel=1e-9)
    # Omitted masses are uniform probabilities on each side.
    cost = rng.random((4, 6))
    plan = deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(0.2))
    check_plan(
        plan, cost, np.full(4, 0.25), np.full(6, 1 / 6), 0.2, reference(cost, np.full(4, 0.25), np.full(6, 1 / 6), 0.2)
    )
    assert deblais.recipe(2, 10**6, 10**6, unbalanced=True).method == "decomposition"
    assert deblais.recipe(2, 1000, 1000, unbalanced=True).method == "multiscale"
    assert deblais.recipe(1, 10**6, 10**6, unbalanced=True).method == "multiscale"
    tuned = deblais.unbalanced.tune(x, y, a.ravel(), b.ravel(), deblais.TV(0.5), max_seconds=1)
    assert isinstance(tuned.options, deblais.Options) and len(tuned.trials) >= 1
    assert deblais.unbalanced.solve(x, y, a.ravel(), b.ravel(), deblais.TV(0.5), options=tuned).cost == tuned.plan.cost
    assert tuned.plan.cost == pytest.approx(
        reference(((x[:, None] - y) ** 2).sum(-1), a.ravel(), b.ravel(), 0.5), rel=1e-9
    )


def test_unbalanced_jit():
    pytest.importorskip("symox", minversion="0.1.2")
    rng = np.random.default_rng(9600)
    x, y = rng.random((9, 2)), rng.random((7, 2))
    a, b = rng.random(9), rng.random(7)
    u, v = deblais.symbols(2)
    try:
        plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.3), cost=4 * (u[0] - v[0]) ** 2 + abs(u[1] - v[1]))
    except RuntimeError as error:  # no compiler
        pytest.skip(str(error))
    cost = 4 * (x[:, None, 0] - y[:, 0]) ** 2 + abs(x[:, None, 1] - y[:, 1])
    check_plan(plan, cost, a, b, 0.3, reference(cost, a, b, 0.3))
    with pytest.raises(ValueError, match="nonnegative costs"):
        deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.3), cost=(u[0] - v[0]) ** 2 - 1)


def test_unbalanced_degenerate_sides_and_integer_flows():
    cost = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]])
    for a, b in (
        (np.zeros(2), np.array([1.0, 2.0, 3.0])),
        (np.array([1.0, 2.0]), np.zeros(3)),
        (np.zeros(2), np.zeros(3)),
    ):
        plan = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(10.0))
        assert plan.status == "optimal" and len(plan.mass) == 0 and plan.transported_mass == 0
        assert plan.cost == 10.0 * (a.sum() + b.sum())
        assert a @ plan.f + b @ plan.g == plan.cost
    a, b = np.array([3.0, 4.0]), np.array([2.0, 2.0, 5.0])
    plan = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(1.6), options=deblais.Options(flows="integer"))
    check_plan(plan, cost, a, b, 1.6, reference(cost, a, b, 1.6))
    assert plan.stats["integer_flows"] and np.all(plan.mass == np.round(plan.mass))
    assert deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(1.6)).stats["integer_flows"]
    assert not deblais.unbalanced.solve_matrix(
        cost, a, b, deblais.TV(1.6), options=deblais.Options(flows="real")
    ).stats["integer_flows"]
    with pytest.raises(ValueError, match="integer masses"):
        deblais.unbalanced.solve_matrix(cost, a + 0.5, b, deblais.TV(1.6), options=deblais.Options(flows="integer"))
    without = deblais.unbalanced.solve_matrix(cost, a, b, deblais.TV(1.6), options=deblais.Options(potentials=False))
    assert without.f is None and without.g is None and without.cost == plan.cost


def test_unbalanced_validation():
    cost = np.array([[1.0, 2.0], [3.0, 4.0]])
    for penalty in (-1.0, np.inf, np.nan, 1e308):
        with pytest.raises(ValueError, match="penalty"):
            deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(penalty))
        with pytest.raises(ValueError, match="penalty"):
            deblais.unbalanced.solve(np.zeros((2, 2)), np.ones((2, 2)), None, None, deblais.TV(penalty))
    with pytest.raises(TypeError, match="partial transport"):
        deblais.unbalanced.solve_matrix(cost, None, None, deblais.TV(1.0), mass=0.5)
    for wrong in ("TV", "KL", "", 1.0):  # the penalty is an object
        with pytest.raises(TypeError, match="penalty is"):
            deblais.unbalanced.solve_matrix(cost, None, None, wrong)
    with pytest.raises(TypeError, match="needs the penalty"):
        deblais.unbalanced.solve_matrix(cost)
    # A negative price would pay to ship more than the masses: another problem.
    with pytest.raises(ValueError, match="nonnegative costs"):
        deblais.unbalanced.solve_matrix(cost - 2, None, None, deblais.TV(1.0))
    with pytest.raises(ValueError, match="nonnegative costs"):
        deblais.unbalanced.solve_matrix(sparse.csr_matrix(cost - 2.5), None, None, deblais.TV(1.0))


def test_unbalanced_gradients():
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    # Unique optimum near these values: the pairs (0, 0) and (1, 1) ship, the third target is too far.
    C = torch.tensor([[1.0, 5.0, 9.0], [6.0, 2.0, 8.0]], **double)
    a, b = torch.tensor([1.0, 3.0], **double), torch.tensor([2.0, 2.5, 1.0], **double)
    penalty = torch.tensor(2.0, **double)
    plan = deblais.unbalanced.solve_matrix(C, a, b, *sides(penalty))
    plan.cost.backward()
    assert plan.cost.item() == pytest.approx(1 + 5 + 2 * (0.5 + 1 + 1))
    torch.testing.assert_close(C.grad, plan.dense())
    torch.testing.assert_close(a.grad, plan.f.detach())
    torch.testing.assert_close(b.grad, plan.g.detach())
    assert penalty.grad.item() == pytest.approx(a.sum().item() + b.sum().item() - 2 * plan.transported_mass)
    eps = 1e-6
    values = [a.detach().numpy(), b.detach().numpy(), np.array(penalty.item())]
    for slot, gradient in enumerate((a.grad, b.grad, penalty.grad)):
        for index in range(values[slot].size):
            moved = [v.copy() for v in values]
            moved[slot].reshape(-1)[index] += eps
            q = deblais.unbalanced.solve_matrix(C.detach().numpy(), moved[0], moved[1], *sides(float(moved[2])))
            assert (q.cost - plan.cost.item()) / eps == pytest.approx(gradient.flatten()[index].item(), abs=1e-6)
    # The gradient of the penalty needs no potentials, the ones of the masses do.
    lone = torch.tensor(0.3, **double)
    q = deblais.unbalanced.solve_matrix(C.detach(), None, None, *sides(lone), options=deblais.Options(potentials=False))
    q.cost.backward()
    assert lone.grad.item() == pytest.approx(2 - 2 * q.transported_mass)
    with pytest.raises(ValueError, match="potentials"):
        deblais.unbalanced.solve_matrix(C.detach(), a, b, deblais.TV(1.0), options=deblais.Options(potentials=False))

    x = torch.tensor([[0.0, 0.0], [1.0, 0.2], [5.0, 5.0]], **double)
    y = torch.tensor([[0.1, 0.1], [1.2, 0.0]], dtype=torch.float64)
    weights = torch.tensor([1.0, 2.0, 1.0], **double)
    plan = deblais.unbalanced.solve(x, y, weights, torch.tensor([1.5, 1.0], dtype=torch.float64), deblais.TV(0.5))
    plan.cost.backward()
    dense = plan.dense().detach()
    expected = 2 * (dense[:, :, None] * (x.detach()[:, None] - y)).sum(1)
    torch.testing.assert_close(x.grad, expected)
    assert torch.all(x.grad[2] == 0)  # the far source ships nothing
    torch.testing.assert_close(weights.grad, plan.f.detach())
