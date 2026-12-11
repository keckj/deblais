# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport on a dense matrix of costs under the Kullback-Leibler and quadratic
penalties, and under a divergence of one's own.

Every plan is held to the optimality conditions of its problem, which need no solver, and to the
solve of the clouds when the costs come from some.
"""
import deblais
import numpy as np
import penalties
import pytest
from scipy import sparse

KINDS = ("KL", "L2")
PENALTY = {"KL": deblais.KL, "L2": deblais.L2}


def sides(kind, weight):
    """The penalties of a solve: one weight for both sides, or one for each; an infinite one fixes its side."""

    def one(value):
        return deblais.Fixed() if value == np.inf else PENALTY[kind](value)

    return tuple(one(value) for value in weight) if isinstance(weight, (tuple, list)) else (one(weight),)


def penalty_of(kind, penalty, r, masses):
    if penalty in (0, np.inf):
        return 0.0
    if kind == "L2":
        return penalty / 2 * ((r - masses) ** 2).sum()
    some = r > 0
    return penalty * ((r[some] * np.log(r[some] / masses[some])).sum() - r.sum() + masses.sum())


def dual_of(kind, penalty, potential, masses):
    if penalty == np.inf:
        return (masses[masses > 0] * potential[masses > 0]).sum()
    if penalty == 0:
        return 0.0
    if kind == "L2":
        return np.where(
            potential <= penalty * masses, masses * potential - potential**2 / (2 * penalty), penalty * masses**2 / 2
        ).sum()
    some = masses > 0
    return -penalty * (masses[some] * np.expm1(-potential[some] / penalty)).sum()


def asked(kind, penalty, potential, masses):
    if penalty == np.inf:
        return masses
    if kind == "L2":
        return np.maximum(masses - potential / penalty, 0)
    return np.where(masses > 0, masses * np.exp(-np.where(masses > 0, potential, 0) / penalty), 0)


def both(penalty):
    return tuple(penalty) if isinstance(penalty, (tuple, list)) else (penalty, penalty)


def check_plan(plan, C, a, b, kind, penalty):
    """Feasible potentials, tight on the arcs, marginals that the potentials ask for, no duality gap."""
    assert plan.status == "optimal" and plan.method == "simplex"
    assert plan.shape == C.shape and plan.potential_mass is None and plan.p is None
    assert np.all(plan.mass > 0) and np.all(np.isfinite(plan.mass))
    assert list(zip(plan.source, plan.target)) == sorted(set(zip(plan.source, plan.target)))
    f, g = plan.f, plan.g
    tight = 1e-9 * max(C.max(), np.finfo(float).tiny)
    with np.errstate(invalid="ignore"):  # a side without mass at all has potentials at minus infinity
        reduced = C - f[:, None] - g[None]
    assert np.all((reduced >= -tight) | (np.isinf(f[:, None]) & np.isinf(g[None])))
    assert np.all(abs(f[plan.source] + g[plan.target] - C[plan.source, plan.target]) <= tight)
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    close = 1e-8 * max(a.max(), b.max())
    primal, dual, rounding = (plan.mass * C[plan.source, plan.target]).sum(), 0.0, 0.0
    for weight, potential, held, masses in zip(both(penalty), (f, g), (r, s), (a, b)):
        if weight == 0:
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


def table(seed, n, m, shape=0, holes=False):
    """Costs that come from no geometry: each drawn alone (0), a price per node and a little per pair (1),
    small integers with many ties (2)."""
    rng = np.random.default_rng(seed)
    C = (
        rng.random((n, m)),
        rng.random((n, 1)) + rng.random((1, m)) + 0.1 * rng.random((n, m)),
        np.floor(4 * rng.random((n, m))),
    )[shape]
    a, b = (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m
    if holes:
        a[::3] = 0
        b[1::4] = 0
    return C, a, b


def clouds(seed, n, m, dim=2):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.2
    return x, y, ((x[:, None] - y[None]) ** 2).sum(-1), (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


@pytest.mark.parametrize("kind", KINDS)
def test_matrix_penalty_by_hand(kind):
    # Each source ships to the target in front of it, and the two potentials of a pair share its cost.
    C, a = np.array([[1.0, 36.0], [9.0, 4.0]]), np.array([0.5, 0.5])
    plan = deblais.unbalanced.solve_matrix(C, a, a, PENALTY[kind](5.0))
    check_plan(plan, C, a, a, kind, 5.0)
    expected = 0.5 * np.exp([-0.1, -0.4]) if kind == "KL" else [0.4, 0.1]
    assert list(plan.source) == list(plan.target) == [0, 1]
    assert plan.mass == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", (0, 1, 2))
@pytest.mark.parametrize("size", ((1, 1), (1, 7), (7, 1), (30, 40), (200, 150)))
def test_matrix_penalty_optimality(kind, shape, size):
    for holes in (False, True):
        C, a, b = table(3, *size, shape, holes)
        for penalty in (0.01, 0.3, 10.0, 1e4, (0.3, 2.0), (np.inf, 0.5), (0.5, np.inf), (0.0, 0.5), (0.5, 0.0)):
            # Masses to keep, and nothing to ship them from: a quadratic penalty lets a source without mass
            # hold some, the Kullback-Leibler one does not.
            if kind == "KL" and penalty == (0.5, np.inf) and not a.any():
                with pytest.raises(ValueError, match="the other side has no mass"):
                    deblais.unbalanced.solve_matrix(C, a, b, *sides(kind, penalty))
                continue
            plan = deblais.unbalanced.solve_matrix(C, a, b, *sides(kind, penalty))
            check_plan(plan, C, a, b, kind, penalty)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("penalty", (0.02, 1.0))
def test_matrix_penalty_is_the_one_of_the_clouds(kind, penalty):
    x, y, C, a, b = clouds(7, 400, 500)
    expected = deblais.unbalanced.solve(x, y, a, b, PENALTY[kind](penalty))
    for threads in (1, 2, 0):
        plan = deblais.unbalanced.solve_matrix(
            C, a, b, PENALTY[kind](penalty), options=deblais.Options(threads=threads)
        )
        check_plan(plan, C, a, b, kind, penalty)
        assert plan.cost == pytest.approx(expected.cost, rel=1e-9)
        assert plan.transported_mass == pytest.approx(expected.transported_mass, rel=1e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_matrix_penalty_other_inputs(kind):
    C, a, b = table(5, 40, 30)
    expected = deblais.unbalanced.solve_matrix(C, a, b, PENALTY[kind](0.2))
    # Costs in another layout or type, masses left out.
    for other in (np.asfortranarray(C), C.tolist(), C.astype(np.longdouble)):
        plan = deblais.unbalanced.solve_matrix(other, a, b, PENALTY[kind](0.2))
        assert plan.cost == pytest.approx(expected.cost, rel=1e-12)
    single = C.astype(np.float32)
    assert deblais.unbalanced.solve_matrix(single, a, b, PENALTY[kind](0.2)).cost == pytest.approx(
        deblais.unbalanced.solve_matrix(single.astype(np.float64), a, b, PENALTY[kind](0.2)).cost, rel=1e-12
    )
    uniform = deblais.unbalanced.solve_matrix(C, penalty=PENALTY[kind](0.2))
    check_plan(uniform, C, np.full(40, 1 / 40), np.full(30, 1 / 30), kind, 0.2)
    without = deblais.unbalanced.solve_matrix(C, a, b, PENALTY[kind](0.2), options=deblais.Options(potentials=False))
    assert without.cost == pytest.approx(expected.cost, rel=1e-12) and without.potential_source is None


def test_matrix_penalty_validation():
    C, a, b = table(1, 6, 5)
    solve = deblais.unbalanced.solve_matrix
    for kind in KINDS:
        penalty = PENALTY[kind](1.0)
        with pytest.raises(ValueError, match="dense cost matrix"):
            solve(sparse.csr_array(C), a, b, penalty)
        with pytest.raises(ValueError, match="nonnegative costs"):
            solve(C - 1, a, b, penalty)
        with pytest.raises(ValueError, match="real flows"):
            solve(C, a, b, penalty, options=deblais.Options(flows="integer"))
        with pytest.raises(ValueError, match="no use for the option method"):
            solve(C, a, b, penalty, options=deblais.Options(method="simplex"))
        for pair in ((np.inf, np.inf), (1.0, -1.0), (np.nan, 1.0)):
            with pytest.raises(ValueError, match="penalt"):
                solve(C, a, b, PENALTY[kind](pair[0]), PENALTY[kind](pair[1]))
    with pytest.raises(TypeError, match="needs the penalty"):
        solve(C, a, b)
    with pytest.raises(TypeError, match="not 1.0"):
        solve(C, a, b, 1.0)
    with pytest.raises(TypeError, match="partial transport"):
        solve(C, a, b, deblais.KL(1.0), m=0.1)
    with pytest.raises(TypeError, match="it comes after the masses"):
        solve(C, deblais.KL(1.0))
    with pytest.raises(ValueError, match="balanced transport"):
        solve(C, a, b, deblais.Fixed(), deblais.Fixed())
    with pytest.raises(TypeError, match=r"deblais.unbalanced.solve_matrix\(cost, a, b, penalty\)"):
        deblais.solve_matrix(C, a, deblais.KL(1.0))
    with pytest.raises(TypeError, match=r"unbalanced transport is deblais.unbalanced.solve_matrix"):
        deblais.solve_matrix(C, a, b, unbalanced=1.0)


@pytest.mark.parametrize("kind", KINDS)
def test_matrix_penalty_of_ones_own(kind):
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, m = deblais.penalty_symbols()
    expression = r * symox.log(r / m) - r + m if kind == "KL" else (r - m) ** 2 / 2
    C, a, b = table(11, 120, 90)
    for law in (None, False):  # the law of terms of the engine, read from the expression, and the function alone
        plan = deblais.unbalanced.solve_matrix(C, a, b, *penalties.sides((0.05, 0.08), expression, law=law))
        check_plan(plan, C, a, b, kind, (0.05, 0.08))
    # A divergence that the library does not hold, against the solve of the clouds.
    x, y, C, a, b = clouds(13, 300, 200)
    burg = r - m - m * symox.log(r / m)
    expected = deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(burg, 0.1))
    plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.Divergence(burg, 0.1))
    assert plan.status == expected.status == "optimal"
    assert plan.cost == pytest.approx(expected.cost, rel=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_matrix_penalty_gradients(kind):
    torch = pytest.importorskip("torch")
    C, a, b = table(17, 25, 20)
    tC = torch.tensor(C, requires_grad=True)
    ta, tb = torch.tensor(a, requires_grad=True), torch.tensor(b, requires_grad=True)
    weight = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    plan = deblais.unbalanced.solve_matrix(tC, ta, tb, PENALTY[kind](weight))
    plan.cost.backward()
    # The plan is the derivative by the costs; the others are held to finite differences.
    dense = np.zeros_like(C)
    dense[plan.source.numpy(), plan.target.numpy()] = plan.mass.detach().numpy()
    assert tC.grad.numpy() == pytest.approx(dense, abs=1e-12)

    def cost(a_, b_, w_):
        return deblais.unbalanced.solve_matrix(C, a_, b_, PENALTY[kind](w_)).cost

    h = 1e-6
    for i in (0, 7, 24):
        e = np.zeros_like(a)
        e[i] = h * a[i]
        assert ta.grad[i].item() == pytest.approx((cost(a + e, b, 0.3) - cost(a - e, b, 0.3)) / (2 * e[i]), rel=1e-5)
    for j in (0, 9, 19):
        e = np.zeros_like(b)
        e[j] = h * b[j]
        assert tb.grad[j].item() == pytest.approx((cost(a, b + e, 0.3) - cost(a, b - e, 0.3)) / (2 * e[j]), rel=1e-5)
    assert weight.grad.item() == pytest.approx((cost(a, b, 0.3 + h) - cost(a, b, 0.3 - h)) / (2 * h), rel=1e-5)


@pytest.mark.parametrize("pair", (("KL", "L2"), ("L2", "KL"), ("KL", "TV"), ("TV", "L2")))
def test_matrix_penalty_of_two_kinds(pair):
    # Each side its own kind: no compiler is asked for, and the plan is the one of the same
    # divergences written by hand.
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, m = deblais.penalty_symbols()
    native = {"KL": deblais.KL, "L2": deblais.L2, "TV": deblais.TV}
    written = {"KL": r * symox.log(r / m) - r + m, "L2": (r - m) ** 2 / 2}
    C, a, b = table(19, 60, 50)
    plan = deblais.unbalanced.solve_matrix(C, a, b, native[pair[0]](0.3), native[pair[1]](0.2))
    assert plan.status == "optimal"
    f, g = plan.f, plan.g
    tight = 1e-9 * C.max()
    assert np.all(f[:, None] + g[None] <= C + tight)
    assert np.all(abs(f[plan.source] + g[plan.target] - C[plan.source, plan.target]) <= tight)
    held = (
        np.bincount(plan.source, weights=plan.mass, minlength=60),
        np.bincount(plan.target, weights=plan.mass, minlength=50),
    )
    for kind, weight, potential, r_, masses in zip(pair, (0.3, 0.2), (f, g), held, (a, b)):
        if kind == "TV":  # a marginal under its masses where the potential is under the weight, at them above
            assert np.all(abs(potential) <= weight + tight)
            assert np.all((abs(r_ - masses) <= 1e-9 * masses.max()) | (abs(abs(potential) - weight) <= tight))
        else:
            assert np.all(abs(r_ - asked(kind, weight, potential, masses)) <= 1e-8 * masses.max())
    if "TV" not in pair:
        same = deblais.unbalanced.solve_matrix(
            C, a, b, deblais.Divergence(written[pair[0]], 0.3), deblais.Divergence(written[pair[1]], 0.2)
        )
        assert plan.cost == pytest.approx(same.cost, rel=1e-9)
