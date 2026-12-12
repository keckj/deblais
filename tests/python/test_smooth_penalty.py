# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with the Kullback-Leibler and quadratic penalties.

Every plan is held to the optimality conditions of its problem, which need no solver, and the
small ones to an independent minimization as well.
"""
import deblais
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import LinearConstraint, minimize
from penalties import sides

KINDS = ("KL", "L2")


def costs(x, y, p=2):
    return (((x[:, None] - y[None]) ** 2).sum(-1)) ** (p / 2)


def penalty_of(kind, penalty, r, masses):
    """The penalty of a marginal r of the plan against the masses given; none on a fixed or a free side."""
    if penalty in (0, np.inf):
        return 0.0
    if kind == "L2":
        return penalty / 2 * ((r - masses) ** 2).sum()
    some = r > 0
    return penalty * ((r[some] * np.log(r[some] / masses[some])).sum() - r.sum() + masses.sum())


def dual_of(kind, penalty, potential, masses):
    """The largest of m f - penalty(r) - r f over r >= 0, summed."""
    if penalty == np.inf:
        return (masses * potential).sum()
    if penalty == 0:
        return 0.0
    if kind == "L2":
        return np.where(
            potential <= penalty * masses, masses * potential - potential**2 / (2 * penalty), penalty * masses**2 / 2
        ).sum()
    some = masses > 0
    return -penalty * (masses[some] * np.expm1(-potential[some] / penalty)).sum()


def asked(kind, penalty, potential, masses):
    """The marginal that a potential asks for: the derivative of the dual value."""
    if penalty == np.inf:
        return masses
    if kind == "L2":
        return np.maximum(masses - potential / penalty, 0)
    return np.where(masses > 0, masses * np.exp(-np.where(masses > 0, potential, 0) / penalty), 0)


def both(penalty):
    """The penalties of the sources and of the targets."""
    return tuple(penalty) if isinstance(penalty, (tuple, list)) else (penalty, penalty)


def check_plan(plan, C, a, b, kind, penalty):
    """Feasible potentials, tight on the arcs, marginals that the potentials ask for, no duality gap."""
    assert plan.status == "optimal" and plan.method == "simplex"
    assert plan.shape == C.shape and plan.potential_mass is None
    assert np.all(plan.mass > 0) and np.all(np.isfinite(plan.mass))
    assert list(zip(plan.source, plan.target)) == sorted(set(zip(plan.source, plan.target)))
    f, g = plan.f, plan.g
    tight = 1e-9 * max(C.max(), np.finfo(float).tiny)
    assert np.all(f[:, None] + g[None] <= C + tight)
    assert np.all(abs(f[plan.source] + g[plan.target] - C[plan.source, plan.target]) <= tight)
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    close = 1e-8 * max(a.max(), b.max())
    primal, dual, rounding = (plan.mass * C[plan.source, plan.target]).sum(), 0.0, 0.0
    for weight, potential, held, masses in zip(both(penalty), (f, g), (r, s), (a, b)):
        if weight == 0:
            # Free of charge: the potential is not negative, save where the Kullback-Leibler penalty lets nothing be.
            assert np.all((potential >= -tight) | ((masses == 0) & (held == 0) & (kind == "KL")))
        else:
            assert np.all(abs(held - asked(kind, weight, potential, masses)) <= close)
        primal += penalty_of(kind, weight, held, masses)
        dual += dual_of(kind, weight, potential, masses)
        if weight < np.inf:
            rounding += 64 * np.finfo(float).eps * weight * masses.sum()
    assert plan.cost == pytest.approx(primal, rel=1e-11, abs=rounding)
    assert plan.cost == pytest.approx(dual, rel=1e-9, abs=1e-300)
    assert plan.transported_mass == pytest.approx(plan.mass.sum(), rel=1e-12)
    return r, s


def problem(seed, n, m, dim, moved=0.0):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


def reference(C, a, b, kind, penalty):
    """The penalized problem itself, minimized over the plans by a solver of bounded problems."""
    n, m = C.shape
    if kind == "L2":

        def value(v):
            P = v.reshape(n, m)
            da, db = P.sum(1) - a, P.sum(0) - b
            return (P * C).sum() + penalty / 2 * (da @ da + db @ db), (C + penalty * (da[:, None] + db[None])).ravel()

        result = minimize(
            value,
            np.outer(a, b).ravel() / b.sum(),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * (n * m),
            options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12),
        )
        return result.fun

    # Kullback-Leibler: the plan has entries at zero, where the penalty has no slope. Its dual is
    # smooth, under the linear constraints f_i + g_j <= C_ij.
    def value(v):
        f, g = v[:n], v[n:]
        return (
            penalty * (a * np.expm1(-f / penalty)).sum() + penalty * (b * np.expm1(-g / penalty)).sum(),
            -np.r_[a * np.exp(-f / penalty), b * np.exp(-g / penalty)],
        )

    i, j = np.divmod(np.arange(n * m), m)
    jacobian = np.zeros((n * m, n + m))
    jacobian[np.arange(n * m), i] = -1
    jacobian[np.arange(n * m), n + j] = -1
    result = minimize(
        value,
        np.zeros(n + m),
        jac=True,
        method="SLSQP",
        constraints=dict(type="ineq", fun=lambda v: C.ravel() - v[i] - v[n + j], jac=lambda v: jacobian),
        options=dict(maxiter=2000, ftol=1e-14),
    )
    # The exit 8 is that of a line search with nothing left to gain at this tolerance, and the last bits of
    # the machine decide between it and 0. A point that meets the constraints bounds the optimum from below
    # whatever the exit, and the caller sets it against the cost of a plan, which bounds it from above: the
    # two agree at the optimum alone.
    assert result.status in (0, 8), result.message
    assert (C.ravel() - result.x[i] - result.x[n + j]).min() >= -1e-9
    return -result.fun


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(12))
def test_smooth_penalty_against_a_minimization(kind, seed):
    rng = np.random.default_rng(seed)
    n, m, dim = rng.integers(1, 7), rng.integers(1, 7), rng.integers(1, 4)
    x, y, a, b = problem(100 + seed, n, m, dim, moved=0.3 * (seed % 3))
    a, b = a * n, b * m
    penalty = (0.05, 0.5, 5.0)[seed % 3]
    C = costs(x, y)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind))
    check_plan(plan, C, a, b, kind, penalty)
    assert plan.cost == pytest.approx(reference(C, a, b, kind, penalty), rel=2e-6, abs=1e-9)


def dual_reference(C, a, b, kind, penalty):
    """The dual of the penalized problem with a penalty for each side, maximized under f_i + g_j <= C_ij."""
    n, m = C.shape
    weights = both(penalty)

    def value(v):
        f, g = v[:n], v[n:]
        return (
            -dual_of(kind, weights[0], f, a) - dual_of(kind, weights[1], g, b),
            -np.r_[asked(kind, weights[0], f, a), asked(kind, weights[1], g, b)],
        )

    i, j = np.divmod(np.arange(n * m), m)
    pairs = np.zeros((n * m, n + m))
    pairs[np.arange(n * m), i] = 1
    pairs[np.arange(n * m), n + j] = 1
    # An interior point method: the dual is stiff under a small penalty, and flat under an infinite one.
    result = minimize(
        value,
        np.zeros(n + m),
        jac=True,
        method="trust-constr",
        constraints=LinearConstraint(pairs, -np.inf, C.ravel()),
        options=dict(maxiter=5000, gtol=1e-12, xtol=1e-14, barrier_tol=1e-13),
    )
    assert result.status in (1, 2)
    return -result.fun


PAIRS = ((0.3, 4.0), (2.0, 0.02), (0.5, np.inf), (np.inf, 0.5), (0.02, np.inf), (np.inf, 30.0))


# Where the L2 dual is linear (a node that asks for no mass), the quasi-Newton update of the
# reference minimization has nothing to learn and SciPy says so: the reference is not affected.
@pytest.mark.filterwarnings("ignore:delta_grad == 0.0:UserWarning")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(12))
def test_smooth_penalty_sides_against_a_minimization(kind, seed):
    rng = np.random.default_rng(seed)
    n, m, dim = rng.integers(1, 7), rng.integers(1, 7), rng.integers(1, 4)
    x, y, a, b = problem(200 + seed, n, m, dim, moved=0.3 * (seed % 3))
    a, b = a * n, b * m
    pair = PAIRS[seed % len(PAIRS)]
    C = costs(x, y)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(pair, kind))
    r, s = check_plan(plan, C, a, b, kind, pair)
    assert plan.cost == pytest.approx(dual_reference(C, a, b, kind, pair), rel=2e-6, abs=1e-9)
    # A fixed side ships or receives its masses, to the rounding of a sum.
    if pair[0] == np.inf:
        np.testing.assert_allclose(r, a, rtol=1e-12)
    if pair[1] == np.inf:
        np.testing.assert_allclose(s, b, rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_sides(kind):
    for seed, (n, m) in enumerate([(1, 7), (6, 1), (40, 55), (700, 900)]):
        for dim, p in ((1, 2), (2, 2), (2, 1), (3, 1.5)):
            for pair in PAIRS + ((0.0, 0.7), (0.7, 0.0), (0.0, np.inf), (np.inf, 0.0)):
                x, y, a, b = problem(seed, n, m, dim, moved=0.25 * (seed % 2))
                if n == 40:
                    a[[3, 17]], b[5] = 0, 0  # points without mass, on a fixed side too
                C = costs(x, y, p)
                plan = deblais.unbalanced.solve(x, y, a, b, *sides(pair, kind), p=p)
                check_plan(plan, C, a, b, kind, pair)
                # The same problem read the other way.
                back = deblais.unbalanced.solve(y, x, b, a, *sides(pair[::-1], kind), p=p)
                assert back.cost == pytest.approx(plan.cost, rel=1e-10)
    # A pair of equal penalties is one penalty.
    x, y, a, b = problem(9, 80, 70, 2)
    one = deblais.unbalanced.solve(x, y, a, b, *sides((0.3, 4.0), kind))
    assert (
        deblais.unbalanced.solve(x, y, a, b, *sides((0.3, 0.3), kind)).cost
        == deblais.unbalanced.solve(x, y, a, b, *sides(0.3, kind)).cost
    )
    # A side free of charge: every point of the other one deals with its closest point.
    C = costs(x, y)
    free = deblais.unbalanced.solve(x, y, a, b, *sides((0.0, 0.7), kind))
    np.testing.assert_array_equal(free.source, np.sort(C.argmin(0)[np.unique(free.target)]))
    np.testing.assert_allclose(free.g, C.min(0), rtol=1e-12)
    # A fixed side with nothing to take from, and one with nothing to receive.
    if kind == "KL":
        with pytest.raises(ValueError, match="fixed"):
            deblais.unbalanced.solve(x, y, 0 * a, b, *sides((1.0, np.inf), kind))
    lone = deblais.unbalanced.solve(x, y, a, 0 * b, *sides((3.0, np.inf), kind))
    assert len(lone.mass) == 0
    assert lone.cost == pytest.approx(3 * a.sum() if kind == "KL" else 1.5 * (a**2).sum(), rel=1e-12)
    # Tuning and grids carry the pair.
    tuned = deblais.unbalanced.tune(x, y, a, b, *sides((0.3, 4.0), kind))
    assert tuned.plan.cost == pytest.approx(one.cost, rel=1e-12)
    again = deblais.unbalanced.solve(x, y, a, b, *sides((0.3, 4.0), kind), options=tuned)
    assert again.cost == pytest.approx(one.cost, rel=1e-12)
    grid = deblais.unbalanced.solve_grid(np.ones((6, 5)), np.ones((4, 7)), *sides((0.3, np.inf), kind))
    assert grid.transported_mass == pytest.approx(28, rel=1e-12)


def test_smooth_penalty_growth():
    # The descendants of each cell: the targets are fixed, the sources grow under the Kullback-Leibler penalty.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12000, 2)) * [0.8, 0.5]
    parent = np.repeat(np.arange(len(x)), rng.poisson(0.3 + 2.7 / (1 + np.exp(-4 * x[:, 0]))))
    y = x[parent] + [0.0, 0.15] + 0.08 * rng.normal(size=(len(parent), 2))
    a, b = np.ones(len(x)), np.ones(len(y))
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.Fixed())
    assert plan.status == "optimal" and plan.transported_mass == pytest.approx(len(y), rel=1e-12)
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(x))
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(y))
    np.testing.assert_allclose(s, 1, rtol=1e-10)
    np.testing.assert_allclose(r, np.exp(-plan.f / 0.1), rtol=1e-7)
    rows = np.arange(0, len(x), 53)
    assert np.all(plan.f[rows, None] + plan.g[None] <= costs(x[rows], y) + 1e-9)
    assert plan.cost == pytest.approx(dual_of("KL", 0.1, plan.f, a) + plan.g.sum(), rel=1e-9)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dim", range(1, 6))
@pytest.mark.parametrize("p", [2, 1, 1.5])
def test_smooth_penalty_optimality(kind, dim, p):
    if dim > deblais._core.max_dim:
        pytest.skip("dimension beyond the build")
    for seed, (n, m) in enumerate([(1, 1), (1, 7), (8, 1), (40, 55), (300, 260)]):
        for penalty in (0.02, 1.0, 50.0):
            x, y, a, b = problem(seed, n, m, dim, moved=0.25 * (seed % 2))
            plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind), p=p)
            check_plan(plan, costs(x, y, p), a, b, kind, penalty)


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_on_large_clouds(kind):
    # Large enough for the plan to start from a predicted one.
    x, y, a, b = problem(7, 21000, 23000, 2, moved=0.1)
    rows = np.arange(0, len(x), 97)
    for penalty in (0.05, 4.0):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind))
        assert plan.status == "optimal"
        f, g = plan.f, plan.g
        assert np.all(f[rows, None] + g[None] <= costs(x[rows], y) + 1e-9)
        r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
        s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
        np.testing.assert_allclose(r, asked(kind, penalty, f, a), atol=1e-8 * a.max())
        np.testing.assert_allclose(s, asked(kind, penalty, g, b), atol=1e-8 * b.max())
        assert plan.cost == pytest.approx(dual_of(kind, penalty, f, a) + dual_of(kind, penalty, g, b), rel=1e-9)
        # The same problem read the other way.
        back = deblais.unbalanced.solve(y, x, b, a, *sides(penalty, kind))
        assert back.cost == pytest.approx(plan.cost, rel=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_limits(kind):
    x, y, a, b = problem(3, 200, 240, 2)
    b *= a.sum() / b.sum()
    balanced = deblais.solve(x, y, a, b).cost
    previous = 0.0
    # The cost grows with the penalty, up to the cost of balanced transport.
    for penalty in (1e-3, 1e-1, 10.0, 1e3, 1e7):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind))
        check_plan(plan, costs(x, y), a, b, kind, penalty)
        assert previous <= plan.cost <= balanced * (1 + 1e-9)
        previous = plan.cost
    assert previous == pytest.approx(balanced, rel=1e-4)
    free = deblais.unbalanced.solve(x, y, a, b, *sides(0.0, kind))
    assert free.status == "optimal" and free.cost == 0 and free.transported_mass == 0 and len(free.mass) == 0
    # Without masses, each side is the uniform probability.
    uniform = deblais.unbalanced.solve(x, y, None, None, *sides(0.5, kind))
    check_plan(uniform, costs(x, y), np.full(200, 1 / 200), np.full(240, 1 / 240), kind, 0.5)
    # Lower case, and the three penalties are three problems.
    assert deblais.unbalanced.solve(x, y, None, None, *sides(0.5, kind.lower())).cost == uniform.cost
    assert deblais.unbalanced.solve(x, y, None, None, deblais.TV(0.5)).cost != uniform.cost


def test_smooth_penalty_points_without_mass():
    x, y, a, b = problem(5, 60, 50, 2)
    a[::3] = 0
    b[1::4] = 0
    C = costs(x, y)
    # Kullback-Leibler: a point without mass ships nothing, and its potential is the largest left to it.
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.3))
    r, s = check_plan(plan, C, a, b, "KL", 0.3)
    assert np.all(r[a == 0] == 0) and np.all(s[b == 0] == 0)
    np.testing.assert_allclose(plan.f[a == 0], (C[a == 0][:, b > 0] - plan.g[b > 0]).min(1), rtol=1e-12)
    kept = deblais.unbalanced.solve(x[a > 0], y[b > 0], a[a > 0], b[b > 0], deblais.KL(0.3))
    assert kept.cost == pytest.approx(plan.cost, rel=1e-12)
    # Quadratic: it may ship what it does not hold.
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.L2(0.3))
    r, s = check_plan(plan, C, a, b, "L2", 0.3)
    assert r[a == 0].sum() > 0 or s[b == 0].sum() > 0
    # A side without mass: the other pays for all it holds, as with the total variation.
    for kind in ("KL", "TV"):
        empty = deblais.unbalanced.solve(x, y, 0 * a, b, *sides(2.0, kind))
        assert empty.status == "optimal" and len(empty.mass) == 0 and empty.cost == pytest.approx(2 * b.sum())
    assert deblais.unbalanced.solve(x, y, 0 * a, 0 * b, deblais.KL(2.0)).cost == 0
    assert deblais.unbalanced.solve(x, y, 0 * a, 0 * b, deblais.L2(2.0)).cost == 0


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_degenerate_clouds(kind):
    rng = np.random.default_rng(11)
    a, b = (0.2 + rng.random(90)) / 90, (0.2 + rng.random(70)) / 70
    same = np.full((90, 2), 0.25), np.full((70, 2), 0.25)
    line = np.c_[rng.random(90), np.full(90, 0.5)], np.c_[rng.random(70), np.full(70, 0.5)]
    twins = np.repeat(rng.random((45, 2)), 2, axis=0), np.repeat(rng.random((35, 2)), 2, axis=0)
    for x, y in (same, line, twins, (twins[0], twins[0][:70])):
        for penalty in (0.05, 3.0):
            check_plan(deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind)), costs(x, y), a, b, kind, penalty)
    # One place: the problem of two numbers, whatever the cost between the others.
    plan = deblais.unbalanced.solve(*same, a, b, *sides(1.0, kind))
    A, B = a.sum(), b.sum()
    if kind == "KL":
        assert plan.transported_mass == pytest.approx(np.sqrt(A * B))


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_grids_and_tuning(kind):
    rng = np.random.default_rng(2)
    a, b = rng.random((12, 9)), 1.4 * rng.random((10, 11))
    plan = deblais.unbalanced.solve_grid(a, b, *sides(0.4, kind))
    x = np.stack(np.meshgrid(np.arange(12.0), np.arange(9.0), indexing="ij"), -1).reshape(-1, 2)
    y = np.stack(np.meshgrid(np.arange(10.0), np.arange(11.0), indexing="ij"), -1).reshape(-1, 2)
    same = deblais.unbalanced.solve(x, y, a.ravel(), b.ravel(), *sides(0.4, kind))
    assert plan.cost == pytest.approx(same.cost, rel=1e-12)
    check_plan(same, costs(x, y), a.ravel(), b.ravel(), kind, 0.4)
    # Nothing to tune: one method, and the options solve the same problem again.
    tuned = deblais.unbalanced.tune(x, y, a.ravel(), b.ravel(), *sides(0.4, kind))
    assert len(tuned.trials) == 1 and tuned.plan.cost == pytest.approx(same.cost, rel=1e-12)
    again = deblais.unbalanced.solve(x, y, a.ravel(), b.ravel(), *sides(0.4, kind), options=tuned)
    assert again.cost == pytest.approx(same.cost, rel=1e-12)


def test_smooth_penalty_validation():
    x, y, a, b = problem(0, 6, 5, 2)
    for kind in KINDS:
        penalty = {"KL": deblais.KL, "L2": deblais.L2}[kind]
        for weight in (-1.0, np.inf, np.nan):
            with pytest.raises(ValueError, match="penalty"):
                deblais.unbalanced.solve(x, y, a, b, penalty(weight))
        with pytest.raises(TypeError, match="partial transport"):
            deblais.unbalanced.solve(x, y, a, b, penalty(1.0), mass=0.1)
        with pytest.raises(ValueError, match="real flows"):
            deblais.unbalanced.solve(x, y, a, b, *sides(1.0, kind), options=deblais.Options(flows="integer"))
        with pytest.raises(ValueError, match="one method"):
            deblais.unbalanced.solve(x, y, a, b, *sides(1.0, kind), options=deblais.Options(method="multiscale"))
        for wrong in (None, (1.0, 2.0), [1.0], "1", penalty(1.0)):
            with pytest.raises(TypeError, match="is a number"):
                penalty(wrong)
        for wrong in (kind, 1.0, (penalty(1.0), penalty(2.0))):  # the penalty is an object, one a side
            with pytest.raises(TypeError, match="penalty is"):
                deblais.unbalanced.solve(x, y, a, b, wrong)
        with pytest.raises(TypeError, match="positional"):
            deblais.unbalanced.solve(x, y, a, b, penalty(1.0), penalty(2.0), penalty(3.0))
        for pair in ((1.0, -1.0), (np.nan, 1.0)):
            with pytest.raises(ValueError, match="penalty"):
                deblais.unbalanced.solve(x, y, a, b, *sides(pair, kind))
        for fixed in ((deblais.Fixed(),), (deblais.Fixed(), deblais.Fixed()), (penalty(np.inf), deblais.Fixed())):
            with pytest.raises(ValueError, match="two fixed sides|must be finite"):
                deblais.unbalanced.solve(x, y, a, b, *fixed)
        with pytest.raises(ValueError):
            deblais.unbalanced.solve(x, y, a, b, penalty(np.ones(3)))
        # A dense matrix of costs takes them (test_matrix_penalty.py), a sparse one does not.
        with pytest.raises(ValueError, match="dense cost matrix"):
            deblais.unbalanced.solve_matrix(sparse.csr_array(costs(x, y)), a, b, *sides(1.0, kind))
        # A cost of one's own takes them (test_cost_penalty.py), when it is nonnegative.
        with pytest.raises(ValueError, match="nonnegative"):
            deblais.unbalanced.solve(x, y, a, b, *sides(1.0, kind), cost="[](auto u, auto v) { return u[0] - v[0]; }")
        with pytest.raises(ValueError, match="non negative"):
            deblais.unbalanced.solve(x, y, -a, b, *sides(1.0, kind))
        with pytest.raises(ValueError):
            deblais.unbalanced.solve(x, y, a, b, *sides(1.0, kind), p=0)
    with pytest.raises(TypeError, match="needs the penalty"):
        deblais.unbalanced.solve(x, y, a, b)
    # The total variation takes a pair as well (test_sided_penalty.py), never two infinite penalties.
    assert deblais.unbalanced.solve(x, y, a, b, deblais.TV(1.0), deblais.TV(2.0)).status == "optimal"
    assert deblais.unbalanced.solve_matrix(costs(x, y), a, b, deblais.TV(1.0), deblais.TV(2.0)).status == "optimal"
    with pytest.raises(ValueError, match="two fixed sides"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.Fixed())
    for wrong in ("", "tv2", 2):
        with pytest.raises(TypeError, match="penalty is"):
            deblais.unbalanced.solve(x, y, a, b, wrong)


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_penalty_gradients(kind):
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    x0, y0, a0, b0 = problem(4, 9, 7, 2)
    a0, b0 = 9 * a0, 7 * b0
    b0[2] = 0  # a point without mass has a gradient too
    x, y = torch.tensor(x0, **double), torch.tensor(y0, **double)
    a, b = torch.tensor(a0, **double), torch.tensor(b0, **double)
    penalty = torch.tensor(0.7, **double)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind))
    plan.cost.backward()

    def value(x_=x0, y_=y0, a_=a0, b_=b0, penalty_=0.7):
        return deblais.unbalanced.solve(x_, y_, a_, b_, *sides(penalty_, kind)).cost

    assert plan.cost.item() == pytest.approx(value(), rel=1e-14)
    eps = 1e-6
    for name, start, gradient in (("x_", x0, x.grad), ("y_", y0, y.grad), ("a_", a0, a.grad), ("b_", b0, b.grad)):
        for index in range(start.size):
            if kind == "KL" and name == "b_" and index == 2:
                continue  # the cost has no derivative where a mass is born
            up, down = start.copy(), start.copy()
            up.reshape(-1)[index] += eps
            down.reshape(-1)[index] -= eps
            if name == "b_" and index == 2:
                down, scale = start, eps
            else:
                scale = 2 * eps
            slope = (value(**{name: up}) - value(**{name: down})) / scale
            assert slope == pytest.approx(gradient.reshape(-1)[index].item(), abs=2e-5), (name, index)
    slope = (value(penalty_=0.7 + eps) - value(penalty_=0.7 - eps)) / (2 * eps)
    assert slope == pytest.approx(penalty.grad.item(), abs=1e-6)
    # The gradients of the masses are those of the dual value: what a unit of mass more is worth.
    dense = plan.dense().detach()
    expected = 2 * (dense[:, :, None] * (x.detach()[:, None] - y.detach())).sum(1)
    torch.testing.assert_close(x.grad, expected)
    # The gradient of the penalty needs no potentials, the ones of the masses do.
    lone = torch.tensor(0.7, **double)
    q = deblais.unbalanced.solve(x0, y0, a0, b0, *sides(lone, kind), options=deblais.Options(potentials=False))
    q.cost.backward()
    assert q.f is None and lone.grad.item() == pytest.approx(penalty.grad.item(), rel=1e-9)
    with pytest.raises(ValueError, match="potentials"):
        deblais.unbalanced.solve(x0, y0, a, b, *sides(1.0, kind), options=deblais.Options(potentials=False))
    # Single precision in, single precision out.
    single = deblais.unbalanced.solve(
        x.detach().float(), y.detach().float(), a.detach().float(), b.detach().float(), *sides(0.7, kind)
    )
    assert single.cost.dtype == torch.float32 and single.cost.item() == pytest.approx(plan.cost.item(), rel=1e-5)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pair", [(0.7, 2.5), (0.7, np.inf), (np.inf, 0.4)])
def test_smooth_penalty_gradients_of_sides(kind, pair):
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    x0, y0, a0, b0 = problem(6, 8, 7, 2)
    a0, b0 = 8 * a0, 7 * b0
    a, b = torch.tensor(a0, **double), torch.tensor(b0, **double)
    weights = [torch.tensor(v, **double) for v in pair]
    plan = deblais.unbalanced.solve(x0, y0, a, b, *sides(tuple(weights), kind))
    plan.cost.backward()

    def value(a_=a0, b_=b0, pair_=pair):
        return deblais.unbalanced.solve(x0, y0, a_, b_, *sides(pair_, kind)).cost

    assert plan.cost.item() == pytest.approx(value(), rel=1e-14)
    eps = 1e-6
    for name, start, gradient in (("a_", a0, a.grad), ("b_", b0, b.grad)):
        for index in range(start.size):
            up, down = start.copy(), start.copy()
            up[index] += eps
            down[index] -= eps
            slope = (value(**{name: up}) - value(**{name: down})) / (2 * eps)
            assert slope == pytest.approx(gradient[index].item(), abs=2e-5), (name, index)
    # The masses of a fixed side have their potentials as gradients, as in balanced transport.
    if pair[1] == np.inf:
        torch.testing.assert_close(b.grad, plan.g.detach())
    for side in range(2):
        if pair[side] == np.inf:
            assert weights[side].grad is None or weights[side].grad.item() == 0
            continue
        up, down = list(pair), list(pair)
        up[side] += eps
        down[side] -= eps
        slope = (value(pair_=tuple(up)) - value(pair_=tuple(down))) / (2 * eps)
        assert slope == pytest.approx(weights[side].grad.item(), abs=1e-6)
    # One tensor of two penalties.
    if np.inf not in pair:
        tensor = torch.tensor(pair, **double)
        q = deblais.unbalanced.solve(x0, y0, a0, b0, *sides(tensor, kind))
        q.cost.backward()
        assert tensor.grad.tolist() == pytest.approx([w.grad.item() for w in weights], rel=1e-12)
