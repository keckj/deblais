# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent LP oracles and invariants across partial solver strategies."""
import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog


def reference(cost, a, b, amount, allowed=None):
    n, m = cost.shape
    i, j = np.nonzero(np.ones_like(cost, dtype=bool) if allowed is None else allowed)
    return linprog(
        cost[i, j],
        A_ub=np.vstack((np.eye(n)[i].T, np.eye(m)[j].T)),
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, len(i))),
        b_eq=[amount],
        bounds=(0, None),
    )


def check_plan(plan, cost, a, b, amount, expected, allowed=None):
    assert plan.status == "optimal"
    assert plan.shape == cost.shape
    assert np.all(plan.mass > 0) and np.all(np.isfinite(plan.mass))
    assert list(zip(plan.source, plan.target)) == sorted(set(zip(plan.source, plan.target)))
    if allowed is not None:
        assert np.all(allowed[plan.source, plan.target])
    P = plan.dense()
    scale = max(float(a.max()), float(b.max()), amount)
    atol = 2e-12 * scale
    assert abs(P.sum() - amount) <= atol
    assert np.all(P.sum(1) <= a + atol) and np.all(P.sum(0) <= b + atol)
    objective_scale = max(abs(expected), np.max(abs(cost)) * amount, np.finfo(float).tiny)
    assert abs(plan.cost - expected) <= 2e-10 * objective_scale
    assert abs((P * cost).sum() - plan.cost) <= 2e-12 * objective_scale
    assert np.all(plan.f <= 0) and np.all(plan.g <= 0)
    slack = cost - plan.f[:, None] - plan.g - plan.potential_mass
    assert np.min(slack if allowed is None else slack[allowed]) >= -2e-12 * max(1.0, abs(cost).max())
    dual = a @ plan.f + b @ plan.g + amount * plan.potential_mass
    assert abs(dual - plan.cost) <= 2e-10 * objective_scale
    np.testing.assert_allclose((a - P.sum(1)) * plan.f, 0, atol=2e-10 * objective_scale, rtol=0)
    np.testing.assert_allclose((b - P.sum(0)) * plan.g, 0, atol=2e-10 * objective_scale, rtol=0)
    np.testing.assert_allclose(plan.mass * slack[plan.source, plan.target], 0, atol=2e-10 * objective_scale, rtol=0)


@pytest.mark.parametrize("method", ["simplex", "line", "multiscale", "decomposition"])
@pytest.mark.parametrize("seed", range(12))
def test_random_partial_strategies_against_lp(method, seed):
    rng = np.random.default_rng(seed + 481)
    dim = 1 if method == "line" else [1, 2, 3, 8][seed % 4]
    n, m = [(1, 19), (23, 1), (17, 29), (21, 13)][seed % 4]
    x, y = rng.normal(size=(n, dim)), rng.normal(size=(m, dim)) + (seed % 3) * 2
    if seed % 3 == 0:
        x, y = np.round(x), np.round(y)  # duplicates and tied costs
    a, b = rng.integers(0, 9, n) / 4.0, rng.integers(0, 9, m) / 4.0
    a[0], b[-1] = 2.0, 1.0
    amount = min(a.sum(), b.sum()) * [0.0, 1.0, 0.375][seed // 4]
    power = [1.0, 2.0, 4.0][seed % 3] if method == "line" else [0.5, 1.0, 2.0, 3.0][seed % 4]
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** power
    ref = reference(C, a, b, amount)
    assert ref.success
    plan = deblais.solve(
        x,
        y,
        a,
        b,
        mass=amount,
        p=power,
        options=deblais.Options(
            method=method,
            min_size=2,
            cell=1,
            sweeps=3,
            orientation="swapped" if seed % 2 else "as_given",
            auction=False,
            threads=2,
        ),
    )
    check_plan(plan, C, a, b, amount, ref.fun)
    if amount and method in ("multiscale", "decomposition"):
        assert plan.stats["levels"] > 0


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
@pytest.mark.parametrize("exponent", [-20, 0, 20])
def test_partial_permutation_transpose_translation_and_scaling(method, exponent):
    rng = np.random.default_rng(42)
    dim = 1 if method == "line" else 3
    x, y = rng.normal(size=(19, dim)), rng.normal(size=(27, dim))
    a, b = rng.integers(1, 9, 19) / 4.0, rng.integers(1, 9, 27) / 4.0
    amount = min(a.sum(), b.sum()) * 0.375
    options = deblais.Options(method=method, min_size=2, cell=1, auction=False, threads=2)
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** 2
    ref = reference(C, a, b, amount)
    assert ref.success
    si, tj = rng.permutation(len(a)), rng.permutation(len(b))
    scale = 2.0**exponent
    # Swap the sides, permute both, translate both and scale all capacities.
    plan = deblais.solve(y[tj] + 8, x[si] + 8, b[tj] * scale, a[si] * scale, mass=amount * scale, options=options)
    check_plan(plan, C[np.ix_(si, tj)].T, b[tj] * scale, a[si] * scale, amount * scale, ref.fun * scale)


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
def test_partial_full_mass_recovers_balanced_and_mass_value_is_convex(method):
    rng = np.random.default_rng(75)
    dim = 1 if method == "line" else 2
    x, y = rng.normal(size=(32, dim)), rng.normal(size=(24, dim))
    a, b = np.ones(32) * 3, np.ones(24) * 4
    options = deblais.Options(method=method, min_size=3, cell=2, threads=2, auction=False)
    amounts = np.linspace(0, a.sum(), 9)
    plans = [deblais.solve(x, y, a, b, mass=m, options=options) for m in amounts]
    costs = np.array([p.cost for p in plans])
    assert np.all(np.diff(costs) >= -1e-12)
    assert np.all(np.diff(costs, n=2) >= -1e-10)
    for mass, plan in zip(amounts, plans):
        assert np.all(costs >= plan.cost + plan.potential_mass * (amounts - mass) - 1e-9)
    balanced = deblais.solve(x, y, a, b, options=options)
    assert plans[-1].cost == pytest.approx(balanced.cost, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(plans[-1].dense().sum(1), a, atol=1e-12)
    np.testing.assert_allclose(plans[-1].dense().sum(0), b, atol=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_random_sparse_partial_feasibility_and_negative_costs(seed):
    rng = np.random.default_rng(seed + 509)
    n, m = 9, 7
    C = rng.normal(size=(n, m))
    allowed = rng.random((n, m)) < 0.2
    allowed[0, 0] = True
    a, b = rng.integers(1, 9, n) / 4.0, rng.integers(1, 9, m) / 4.0
    amount = min(a.sum(), b.sum()) * ([0.125, 0.5, 1.0][seed % 3])
    ref = reference(C, a, b, amount, allowed)
    i, j = np.nonzero(allowed)
    csr = sparse.coo_array((C[i, j], (i, j)), shape=(n, m)).tocsr()
    if ref.status == 2:
        with pytest.raises(ValueError, match="infeasible"):
            deblais.solve_matrix(csr, a, b, mass=amount, options=deblais.Options(threads=2))
    else:
        assert ref.success
        check_plan(
            deblais.solve_matrix(csr, a, b, mass=amount, options=deblais.Options(threads=2)),
            C,
            a,
            b,
            amount,
            ref.fun,
            allowed,
        )


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
def test_partial_value_gradcheck_all_inputs(method):
    torch = pytest.importorskip("torch")
    # Distinct competing prices and unequal active capacities keep the value
    # differentiable under the small central perturbations used by gradcheck.
    x = torch.tensor([[0.2], [3.8], [7.3], [9.9]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.1], [5.2], [8.4]], dtype=x.dtype, requires_grad=True)
    a = torch.tensor([1.1, 2.2, 2.6, 3.4], dtype=x.dtype, requires_grad=True)
    b = torch.tensor([2.1, 1.2, 1.3], dtype=x.dtype, requires_grad=True)
    m = torch.tensor(2.7, dtype=x.dtype, requires_grad=True)

    def value(x, y, a, b, m):
        return deblais.solve(
            x, y, a, b, mass=m, options=deblais.Options(method=method, min_size=1, cell=1, threads=1)
        ).cost

    assert torch.autograd.gradcheck(value, (x, y, a, b, m), atol=1e-5, rtol=1e-4)
