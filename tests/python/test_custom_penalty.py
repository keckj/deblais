# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with a penalty given by its function.

The divergence comes as a symbolic expression, as C++ lambdas or as Python functions. Every plan
is held to the optimality conditions of its problem, which need no solver, and the small ones to
an independent maximization of the dual problem as well.
"""
import deblais
import numpy as np
import pytest
from scipy.optimize import minimize
from penalties import sides


def _kl(r, m):
    some = r > 0
    return np.where(some, r * np.log(np.where(some, r, 1) / m), 0) - r + m


# Each divergence D(r | a): its value, the marginal that a slope y asks for (the inverse of its
# derivative in r, zero below the slope at zero), the slope that it never reaches, then the three
# forms of its function: an expression of the symbols, C++ lambdas and Python functions (value,
# derivative, second derivative).
DIVERGENCES = {
    "KL": dict(
        value=_kl,
        mass=lambda y, m: m * np.exp(y),
        top=np.inf,
        symbolic=lambda s, r, a: r * s.log(r / a) - r + a,
        cxx=(
            "[](double r, double a) { return r > 0 ? r * std::log(r / a) - r + a : a; }",
            "[](double r, double a) { return std::log(r / a); }",
            "[](double r, double a) { return 1 / r; }",
        ),
        python=(lambda r, a: r * np.log(r / a) - r + a, lambda r, a: np.log(r / a), lambda r, a: 1 / r),
    ),
    "L2": dict(
        value=lambda r, m: (r - m) ** 2 / 2,
        mass=lambda y, m: np.maximum(m + y, 0),
        top=np.inf,
        symbolic=lambda s, r, a: (r - a) ** 2 / 2,
        cxx=(
            "[](double r, double a) { return (r - a) * (r - a) / 2; }",
            "[](double r, double a) { return r - a; }",
            "[](double, double) { return 1.; }",
        ),
        python=(lambda r, a: (r - a) ** 2 / 2, lambda r, a: r - a, lambda r, a: 1.0),
    ),
    "Hellinger": dict(
        value=lambda r, m: 2 * (np.sqrt(r) - np.sqrt(m)) ** 2,
        mass=lambda y, m: m / (1 - y / 2) ** 2,
        top=2.0,
        symbolic=lambda s, r, a: 2 * (s.sqrt(r) - s.sqrt(a)) ** 2,
        cxx=(
            "[](double r, double a) { const double q = std::sqrt(r) - std::sqrt(a); return 2 * q * q; }",
            "[](double r, double a) { return 2 * (1 - std::sqrt(a / r)); }",
            "[](double r, double a) { return std::sqrt(a / r) / r; }",
        ),
        python=(
            lambda r, a: 2 * (np.sqrt(r) - np.sqrt(a)) ** 2,
            lambda r, a: 2 * (1 - np.sqrt(a / r)),
            lambda r, a: np.sqrt(a / r) / r,
        ),
    ),
    "reverse KL": dict(
        value=lambda r, m: m * np.log(m / r) + r - m,
        mass=lambda y, m: m / (1 - y),
        top=1.0,
        symbolic=lambda s, r, a: a * s.log(a / r) + r - a,
        cxx=(
            "[](double r, double a) { return a * std::log(a / r) + r - a; }",
            "[](double r, double a) { return 1 - a / r; }",
            "[](double r, double a) { return a / (r * r); }",
        ),
        python=(lambda r, a: a * np.log(a / r) + r - a, lambda r, a: 1 - a / r, lambda r, a: a / (r * r)),
    ),
    "power 3": dict(
        value=lambda r, m: m * ((r / m) ** 3 - 3 * (r / m - 1) - 1) / 6,
        mass=lambda y, m: m * np.sqrt(np.maximum(1 + 2 * y, 0)),
        top=np.inf,
        symbolic=lambda s, r, a: a * ((r / a) ** 3 - 3 * (r / a - 1) - 1) / 6,
        cxx=(
            "[](double r, double a) { const double s = r / a; return a * (s * s * s - 3 * (s - 1) - 1) / 6; }",
            "[](double r, double a) { const double s = r / a; return (s * s - 1) / 2; }",
            "[](double r, double a) { return r / (a * a); }",
        ),
        python=(
            lambda r, a: a * ((r / a) ** 3 - 3 * (r / a - 1) - 1) / 6,
            lambda r, a: ((r / a) ** 2 - 1) / 2,
            lambda r, a: r / (a * a),
        ),
    ),
}
NAMES = tuple(DIVERGENCES)


def expression(name):
    symbolic = pytest.importorskip("symox", minversion="0.1.2")
    return DIVERGENCES[name]["symbolic"](symbolic, *deblais.penalty_symbols())


def lambdas(name, hess=True):
    value, grad, curvature = DIVERGENCES[name]["cxx"]
    return dict(function=value, grad=grad, **(dict(hess=curvature) if hess else {}))


def costs(x, y, p=2):
    return (((x[:, None] - y[None]) ** 2).sum(-1)) ** (p / 2)


def both(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def dual_of(name, weight, potential, masses):
    """The least of weight D(r | m) + r f over r >= 0, summed over the points, and the marginals that reach it."""
    if weight == np.inf:
        return (masses * potential).sum(), masses
    d = DIVERGENCES[name]
    r = d["mass"](-potential / weight, masses)
    return (weight * d["value"](r, masses) + r * potential).sum(), r


def check_plan(plan, C, a, b, names, penalty):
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
    primal, dual = (plan.mass * C[plan.source, plan.target]).sum(), 0.0
    for name, weight, potential, held, masses in zip(both(names), both(penalty), (f, g), (r, s), (a, b)):
        some = masses > 0  # a point without mass takes no part
        assert np.all(held[~some] == 0)
        potential, held, masses = potential[some], held[some], masses[some]
        if weight == 0:  # free of charge: what comes is taken, at a potential that is not negative
            assert np.all(potential >= -tight)
            continue
        assert np.all(potential > -weight * DIVERGENCES[name]["top"])
        value, want = dual_of(name, weight, potential, masses)
        assert np.all(abs(held - want) <= close + 1e-7 * want)
        dual += value
        if weight < np.inf:
            primal += weight * DIVERGENCES[name]["value"](held, masses).sum()
    assert plan.cost == pytest.approx(primal, rel=1e-9, abs=1e-300)
    assert plan.cost == pytest.approx(dual, rel=1e-8, abs=1e-300)
    assert plan.transported_mass == pytest.approx(plan.mass.sum(), rel=1e-12)
    return r, s


def problem(seed, n, m, dim, moved=0.0):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


def reference(C, a, b, names, penalty):
    """The dual problem, concave and smooth under the constraints f_i + g_j <= C_ij, by a general solver."""
    n, m = C.shape
    names, weights = both(names), both(penalty)

    def value(v):
        left, r = dual_of(names[0], weights[0], v[:n], a)
        right, s = dual_of(names[1], weights[1], v[n:], b)
        return -(left + right), -np.r_[r, s]

    i, j = np.divmod(np.arange(n * m), m)
    jacobian = np.zeros((n * m, n + m))
    jacobian[np.arange(n * m), i] = -1
    jacobian[np.arange(n * m), n + j] = -1
    # A potential stays above the slope that its divergence never reaches.
    bounds = [
        (-0.999 * weight * DIVERGENCES[name]["top"] if weight * DIVERGENCES[name]["top"] < np.inf else None, None)
        for name, weight, count in zip(names, weights, (n, m))
        for _ in range(count)
    ]
    # Where a mass reaches zero the slope of the dual may have no bound (the cubic divergence), and
    # a line search gives up near its end: the search starts again from there. The value it reaches
    # is a lower bound of the cost whatever its status, and the test asks for the cost itself.
    start = np.zeros(n + m)
    for _ in range(4):
        result = minimize(
            value,
            start,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=dict(type="ineq", fun=lambda v: C.ravel() - v[i] - v[n + j], jac=lambda v: jacobian),
            options=dict(maxiter=3000, ftol=1e-14),
        )
        if result.status == 0:
            break
        start = result.x
    assert np.all(C.ravel() - result.x[i] - result.x[n + j] >= -1e-9)
    return -result.fun


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", range(9))
def test_custom_penalty_against_a_maximization(name, seed):
    rng = np.random.default_rng(seed)
    n, m, dim = rng.integers(1, 7), rng.integers(1, 7), rng.integers(1, 4)
    x, y, a, b = problem(200 + seed, n, m, dim, moved=0.3 * (seed % 3))
    a, b = a * n, b * m
    penalty = (0.05, 0.5, 5.0)[seed % 3]
    C = costs(x, y)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, expression(name)))
    check_plan(plan, C, a, b, name, penalty)
    assert plan.cost == pytest.approx(reference(C, a, b, name, penalty), rel=2e-6, abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_custom_penalty_sides_against_a_maximization(seed):
    rng = np.random.default_rng(50 + seed)
    n, m, dim = rng.integers(2, 7), rng.integers(2, 7), rng.integers(1, 4)
    x, y, a, b = problem(300 + seed, n, m, dim, moved=0.2 * (seed % 2))
    a, b = a * n, b * m
    names = (NAMES[seed % 5], NAMES[(seed + 2) % 5])
    penalty = ((0.3, 0.05), (2.0, np.inf), (np.inf, 0.4), (0.05, 1.0))[seed % 4]
    C = costs(x, y)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, tuple(expression(name) for name in names)))
    check_plan(plan, C, a, b, names, penalty)
    assert plan.cost == pytest.approx(reference(C, a, b, names, penalty), rel=2e-6, abs=1e-9)


@pytest.mark.parametrize("kind", ("KL", "L2"))
@pytest.mark.parametrize("penalty", (1e-3, 0.05, 1.0, 300.0, (0.2, np.inf), (np.inf, 0.05), (0.5, 0.02)))
def test_custom_penalty_against_the_penalties_of_the_library(kind, penalty):
    x, y, a, b = problem(7, 400, 350, 2, moved=0.2)
    known = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, kind))
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, expression(kind)))
    check_plan(plan, costs(x, y), a, b, kind, penalty)
    assert plan.cost == pytest.approx(known.cost, rel=1e-11)
    assert plan.transported_mass == pytest.approx(known.transported_mass, rel=1e-9)
    # The arcs themselves may differ where one plan ships a mass that is rounding for the other.
    assert plan.shape == known.shape
    np.testing.assert_allclose(plan.dense(), known.dense(), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_forms(name):
    """The same divergence as a symbolic expression and as C++ lambdas, with and without its curvature."""
    x, y, a, b = problem(11, 220, 260, 2, moved=0.25)
    C = costs(x, y)
    expected = deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(expression(name), 0.08))
    check_plan(expected, C, a, b, name, 0.08)
    for form in (lambdas(name), lambdas(name, hess=False)):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.08, **form))
        check_plan(plan, C, a, b, name, 0.08)
        assert plan.cost == pytest.approx(expected.cost, rel=1e-11)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_python_functions(name):
    pytest.importorskip("numba")
    x, y, a, b = problem(12, 180, 150, 3, moved=0.1)
    C = costs(x, y)
    expected = deblais.unbalanced.solve(x, y, a, b, *sides(0.3, **lambdas(name)))
    value, grad, hess = DIVERGENCES[name]["python"]
    for functions in (dict(function=value, grad=grad, hess=hess), dict(function=value, grad=grad)):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.3, **functions))
        check_plan(plan, C, a, b, name, 0.3)
        assert plan.cost == pytest.approx(expected.cost, rel=1e-11)


def test_custom_penalty_python_functions_already_compiled():
    numba = pytest.importorskip("numba")
    x, y, a, b = problem(13, 60, 50, 2)
    value, grad, _ = DIVERGENCES["Hellinger"]["python"]
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(numba.njit(value), 0.3, grad=numba.njit(grad)))
    check_plan(plan, costs(x, y), a, b, "Hellinger", 0.3)
    with pytest.raises(ValueError, match="penalty_grad"):
        deblais.unbalanced.solve(x, y, a, b, *sides(0.3, value))
    with pytest.raises(ValueError, match="penalty_hess"):
        deblais.unbalanced.solve(x, y, a, b, *sides(0.3, value, grad=grad, hess="[](double, double) { return 1.; }"))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dim", range(1, 5))
@pytest.mark.parametrize("p", [2, 1, 1.5])
def test_custom_penalty_optimality(name, dim, p):
    for seed, penalty in enumerate((1e-3, 0.05, 1.0, 300.0)):
        x, y, a, b = problem(20 * dim + seed, 130, 170, dim, moved=0.2 * (seed % 2))
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, **lambdas(name)), p=p)
        check_plan(plan, costs(x, y, p), a, b, name, penalty)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_sides(name):
    x, y, a, b = problem(5, 150, 120, 2, moved=0.3)
    C = costs(x, y)
    other = "Hellinger" if name != "Hellinger" else "power 3"
    pair = dict(
        function=(DIVERGENCES[name]["cxx"][0], DIVERGENCES[other]["cxx"][0]),
        grad=(DIVERGENCES[name]["cxx"][1], DIVERGENCES[other]["cxx"][1]),
    )
    for penalty in ((0.3, 0.02), (0.02, 0.3), (0.3, np.inf), (np.inf, 0.3), (0.3, 0.0), (0.0, 0.3)):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, **pair))
        r, s = check_plan(plan, C, a, b, (name, other), penalty)
        if penalty[1] == np.inf:
            np.testing.assert_allclose(s, b, rtol=1e-9)
        if penalty[0] == np.inf:
            np.testing.assert_allclose(r, a, rtol=1e-9)
    # A side free of charge on both sides ships nothing; one divergence for both sides is the pair of it twice.
    assert len(deblais.unbalanced.solve(x, y, a, b, *sides((0.0, 0.0), **pair)).mass) == 0
    once = deblais.unbalanced.solve(x, y, a, b, *sides(0.1, **lambdas(name)))
    side = deblais.Divergence(DIVERGENCES[name]["cxx"][0], 0.1, grad=DIVERGENCES[name]["cxx"][1])
    twice = deblais.unbalanced.solve(x, y, a, b, side, side)
    assert once.cost == pytest.approx(twice.cost, rel=1e-12)
    # An expression for the sources and C++ lambdas for the targets.
    mixed = deblais.unbalanced.solve(
        x,
        y,
        a,
        b,
        *sides(
            (0.3, 0.02), (expression(name), DIVERGENCES[other]["cxx"][0]), grad=(None, DIVERGENCES[other]["cxx"][1])
        ),
    )
    assert mixed.cost == pytest.approx(
        deblais.unbalanced.solve(x, y, a, b, *sides((0.3, 0.02), **pair)).cost, rel=1e-11
    )


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_points_without_mass(name):
    x, y, a, b = problem(6, 80, 90, 2, moved=0.2)
    a[::5] = 0
    b[3::7] = 0
    C = costs(x, y)
    for penalty in (0.05, (0.05, np.inf), (np.inf, 2.0)):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, **lambdas(name)))
        check_plan(plan, C, a, b, name, penalty)
        keep, kept = a > 0, b > 0
        alone = deblais.unbalanced.solve(x[keep], y[kept], a[keep], b[kept], *sides(penalty, **lambdas(name)))
        assert plan.cost == pytest.approx(alone.cost, rel=1e-11)
    # A side without any mass: nothing is shipped, and the other side pays for its masses, where it can.
    nothing = deblais.unbalanced.solve(x, y, a, np.zeros_like(b), *sides(0.5, **lambdas(name)))
    assert len(nothing.mass) == 0 and nothing.transported_mass == 0
    at_zero = dict(
        KL=a.sum(), L2=(a**2).sum() / 2, Hellinger=2 * a.sum(), **{"reverse KL": np.inf, "power 3": a.sum() / 3}
    )
    assert nothing.cost == pytest.approx(0.5 * at_zero[name], rel=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_on_large_clouds(name):
    x, y, a, b = problem(8, 30000, 26000, 2, moved=0.15)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.05, **lambdas(name)))
    assert plan.status == "optimal"
    f, g = plan.f, plan.g
    rows = np.arange(0, 30000, 97)
    C = costs(x[rows], y)
    assert np.all(f[rows, None] + g[None] <= C + 1e-9 * C.max())
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    for potential, held, masses in ((f, r, a), (g, s, b)):
        want = DIVERGENCES[name]["mass"](-potential / 0.05, masses)
        assert np.all(abs(held - want) <= 1e-8 * masses.max() + 1e-7 * want)
    one = deblais.unbalanced.solve(x, y, a, b, *sides(0.05, **lambdas(name)), options=deblais.Options(threads=1))
    assert one.cost == pytest.approx(plan.cost, rel=1e-11)


def test_custom_penalty_parameters_and_cache():
    """A parameter of the divergence is substituted in the expression; each value is its own compiled function."""
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, a = deblais.penalty_symbols()
    q = symox.Symbol("q", positive=True)
    power = a * ((r / a) ** q - q * (r / a - 1) - 1) / (q * (q - 1))
    x, y, m, w = problem(9, 120, 100, 2, moved=0.2)
    with pytest.raises(ValueError, match="unexpected penalty symbol q"):
        deblais.unbalanced.solve(x, y, m, w, *sides(0.1, power))
    cube = deblais.unbalanced.solve(x, y, m, w, deblais.Divergence(power.subs(q, 3), 0.1))
    check_plan(cube, costs(x, y), m, w, "power 3", 0.1)
    # At q = 2 it is (r - a)^2 / (2 a), the quadratic penalty of the library over the mass of each point.
    square = deblais.unbalanced.solve(x, y, m, w, deblais.Divergence(power.subs(q, 2), 0.1))
    same = deblais.unbalanced.solve(
        x,
        y,
        m,
        w,
        deblais.Divergence(
            "[](double r, double a) { return (r - a) * (r - a) / (2 * a); }",
            0.1,
            grad="[](double r, double a) { return (r - a) / a; }",
            hess="[](double r, double a) { return 1 / a; }",
        ),
    )
    assert square.cost == pytest.approx(same.cost, rel=1e-11)
    assert same.stats["local_problems"] == 1  # the first quadratic problem is the problem itself
    # Close to q = 1 the power divergence is the Kullback-Leibler one.
    near = deblais.unbalanced.solve(
        x, y, m, w, deblais.Divergence(power.subs(q, symox.Rational(1000001, 1000000)), 0.1)
    )
    assert near.cost == pytest.approx(deblais.unbalanced.solve(x, y, m, w, deblais.KL(0.1)).cost, rel=1e-5)
    again = deblais.unbalanced.solve(x, y, m, w, deblais.Divergence(power.subs(q, 3), 0.1))
    assert again.cost == cube.cost


def test_custom_penalty_validation():
    x, y, a, b = problem(3, 12, 10, 2)
    value, grad, hess = DIVERGENCES["Hellinger"]["cxx"]
    good = deblais.Divergence(value, 0.5, grad=grad)
    # A divergence is a penalty of deblais.unbalanced, and the old keywords say where they went.
    with pytest.raises(TypeError, match="since version 2"):
        deblais.solve(x, y, a, b, penalty=value, penalty_grad=grad)
    with pytest.raises(TypeError, match="since version 2"):
        deblais.unbalanced.solve(x, y, a, b, good, penalty_grad=grad)
    with pytest.raises(TypeError, match="positional"):
        deblais.solve(x, y, a, b, good)
    with pytest.raises(TypeError, match="it comes after the masses"):
        deblais.unbalanced.solve(x, y, good)
    with pytest.raises(TypeError, match="needs the penalty"):
        deblais.unbalanced.solve(x, y, a, b)
    with pytest.raises(ValueError, match="needs grad"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(value, 0.5))
    with pytest.raises(ValueError, match="nonempty"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(value, 0.5, grad=" "))
    with pytest.raises(ValueError, match="function of a divergence must be"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(3.0, 0.5))
    with pytest.raises(ValueError, match="C\\+\\+ penalty compilation failed"):
        deblais.unbalanced.solve(
            x, y, a, b, deblais.Divergence("[](double r, double a) { return nothing; }", 0.5, grad=grad)
        )
    # A function whose derivative is never positive has no best marginal; neither has one that is not convex.
    with pytest.raises(ValueError, match="derivative of a penalty function"):
        deblais.unbalanced.solve(
            x,
            y,
            a,
            b,
            deblais.Divergence("[](double r, double) { return -r; }", 0.5, grad="[](double, double) { return -1.; }"),
        )
    with pytest.raises(ValueError, match="must be convex"):
        deblais.unbalanced.solve(
            x,
            y,
            a,
            b,
            deblais.Divergence(
                "[](double r, double a) { return -(r - a) * (r - a); }",
                0.5,
                grad="[](double r, double a) { return -2 * (r - a); }",
            ),
        )
    # The two sides cannot both keep their masses, and a weight is not negative.
    with pytest.raises(ValueError):
        deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.Fixed())
    with pytest.raises(ValueError):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(value, -1.0, grad=grad))
    # Real flows and the method of the smooth penalties only.
    with pytest.raises(ValueError, match="real flows"):
        deblais.unbalanced.solve(x, y, a, b, good, options=deblais.Options(flows="integer"))
    with pytest.raises(ValueError, match="one method"):
        deblais.unbalanced.solve(x, y, a, b, good, options=deblais.Options(method="multiscale"))
    # Tuning has nothing to choose for a divergence: it has one method.
    with pytest.raises(ValueError, match="one method only"):
        deblais.unbalanced.tune(x, y, a, b, good)
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, m = deblais.penalty_symbols()
    with pytest.raises(ValueError, match="differentiated symbolically"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence((r - m) ** 2, 0.5, grad=grad))
    with pytest.raises(ValueError, match="depend on the marginal"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(m**2, 0.5))
    with pytest.raises(ValueError, match="unexpected penalty symbol"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence((symox.Symbol("s") - m) ** 2, 0.5))
    with pytest.raises(ValueError, match="backend"):
        deblais.penalty_symbols("numpy")


def test_custom_penalty_gradients():
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    x0, y0, a0, b0 = problem(4, 9, 7, 2)
    a0, b0 = 9 * a0, 7 * b0
    form = lambdas("Hellinger")
    x, y = torch.tensor(x0, **double), torch.tensor(y0, **double)
    plan = deblais.unbalanced.solve(x, y, a0, b0, *sides(0.7, **form))
    plan.cost.backward()

    def value(x_=x0, y_=y0):
        return deblais.unbalanced.solve(x_, y_, a0, b0, *sides(0.7, **form)).cost

    assert plan.cost.item() == pytest.approx(value(), rel=1e-14)
    eps = 1e-6
    for name, start, gradient in (("x_", x0, x.grad), ("y_", y0, y.grad)):
        for index in range(start.size):
            up, down = start.copy(), start.copy()
            up.reshape(-1)[index] += eps
            down.reshape(-1)[index] -= eps
            slope = (value(**{name: up}) - value(**{name: down})) / (2 * eps)
            assert slope == pytest.approx(gradient.reshape(-1)[index].item(), abs=2e-5), (name, index)
    dense = plan.dense().detach()
    torch.testing.assert_close(x.grad, 2 * (dense[:, :, None] * (x.detach()[:, None] - y.detach())).sum(1))
    # The masses and the weights: the derivative of the divergence in a, at the marginal of the plan.
    grad_a = "[](double r, double a) { return 2 * (1 - std::sqrt(r / a)); }"
    with pytest.raises(ValueError, match="needs grad_a"):
        deblais.unbalanced.solve(x0, y0, torch.tensor(a0, **double), b0, *sides(0.7, **form))
    a, b = torch.tensor(a0, **double), torch.tensor(b0, **double)
    weights = torch.tensor(0.7, **double), torch.tensor(0.4, **double)
    deblais.unbalanced.solve(x0, y0, a, b, *sides(weights, **form, grad_a=grad_a)).cost.backward()

    def priced(a_=a0, b_=b0, w=(0.7, 0.4)):
        return deblais.unbalanced.solve(x0, y0, a_, b_, *sides(w, **form)).cost

    for name, start, gradient in (("a_", a0, a.grad), ("b_", b0, b.grad)):
        for index in range(start.size):
            up, down = start.copy(), start.copy()
            up[index] += eps
            down[index] -= eps
            slope = (priced(**{name: up}) - priced(**{name: down})) / (2 * eps)
            assert slope == pytest.approx(gradient[index].item(), abs=2e-6), (name, index)
    for side, weight in enumerate(weights):
        up, down = [0.7, 0.4], [0.7, 0.4]
        up[side] += eps
        down[side] -= eps
        slope = (priced(w=tuple(up)) - priced(w=tuple(down))) / (2 * eps)
        assert slope == pytest.approx(weight.grad.item(), abs=2e-6), side
    # A point without mass is left out of the solve: its derivative is not that of the formula.
    empty = a0.copy()
    empty[0] = 0
    with pytest.raises(ValueError, match="where they are positive"):
        deblais.unbalanced.solve(
            x0, y0, torch.tensor(empty, **double), b0, *sides(0.7, **form, grad_a=grad_a)
        ).cost.backward()
    # Tensors that ask for no gradient pass, and the plan comes back in their type.
    plain = deblais.unbalanced.solve(
        torch.tensor(x0),
        torch.tensor(y0),
        torch.tensor(a0),
        torch.tensor(b0),
        *sides(torch.tensor(0.7, dtype=torch.float64), **form),
    )
    assert torch.is_tensor(plain.cost) and plain.cost.item() == pytest.approx(plan.cost.item(), rel=1e-12)


@pytest.mark.parametrize(
    "case", ["KL+L2", "KL+TV", "TV+L2", "chi2", "chi2 C++", "chi2+KL", "fixed+chi2", "grid", "matrix"]
)
def test_tangent_gradients_of_masses_and_weights(case):
    """The masses and the weights of the tangent path, by the envelope theorem, against central differences."""
    torch = pytest.importorskip("torch")
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, m = deblais.penalty_symbols()
    chi2 = (r**2 / m - 2 * r + m) / 2
    cxx = dict(
        function="[](double r, double a) { return (r * r / a - 2 * r + a) / 2; }",
        grad="[](double r, double a) { return r / a - 1; }",
        grad_a="[](double r, double a) { return (1 - r * r / (a * a)) / 2; }",
    )
    pairs = {
        "KL+L2": lambda w: sides(w, ("KL", "L2")),
        "KL+TV": lambda w: sides(w, ("KL", "TV")),
        "TV+L2": lambda w: sides(w, ("TV", "L2")),
        "chi2": lambda w: sides(w, chi2),
        "chi2 C++": lambda w: sides(w, cxx["function"], grad=cxx["grad"], grad_a=cxx["grad_a"]),
        "chi2+KL": lambda w: (deblais.Divergence(chi2, w[0]), deblais.KL(w[1])),
        "fixed+chi2": lambda w: (deblais.Fixed(), deblais.Divergence(chi2, w[1])),
        "grid": lambda w: (deblais.Divergence(chi2, w[0]), deblais.L2(w[1])),
        "matrix": lambda w: (deblais.KL(w[0]), deblais.Divergence(chi2, w[1])),
    }
    x0, y0, a0, b0 = problem(5, 7, 6, 2)
    a0, b0 = 7 * a0, 6 * b0
    if case == "grid":
        a0, b0 = a0[:6].reshape(2, 3), b0.reshape(3, 2)
    C0 = costs(x0, y0)

    def cost(a_, b_, w):
        if case == "grid":
            return deblais.unbalanced.solve_grid(a_, b_, *pairs[case](w), spacing=0.3).cost
        if case == "matrix":
            return deblais.unbalanced.solve_matrix(C0, a_, b_, *pairs[case](w)).cost
        return deblais.unbalanced.solve(x0, y0, a_, b_, *pairs[case](w)).cost

    double = dict(dtype=torch.float64, requires_grad=True)
    a, b = torch.tensor(a0, **double), torch.tensor(b0, **double)
    w = torch.tensor(0.4, **double), torch.tensor(0.7, **double)
    plan_cost = cost(a, b, w)
    plan_cost.backward()
    assert plan_cost.item() == pytest.approx(cost(a0, b0, (0.4, 0.7)), rel=1e-13)
    eps = 1e-6
    for name, start, gradient in (("a", a0, a.grad), ("b", b0, b.grad)):
        for index in range(start.size):
            up, down = start.copy(), start.copy()
            up.reshape(-1)[index] += eps
            down.reshape(-1)[index] -= eps
            given = dict(a_=a0, b_=b0, w=(0.4, 0.7))
            slope = (cost(**{**given, name + "_": up}) - cost(**{**given, name + "_": down})) / (2 * eps)
            assert slope == pytest.approx(gradient.reshape(-1)[index].item(), abs=1e-7), (name, index)
    for side in range(2):
        if case == "fixed+chi2" and side == 0:
            continue
        up, down = [0.4, 0.7], [0.4, 0.7]
        up[side] += eps
        down[side] -= eps
        slope = (cost(a0, b0, tuple(up)) - cost(a0, b0, tuple(down))) / (2 * eps)
        assert slope == pytest.approx(w[side].grad.item(), abs=1e-7), side


def _range_entropy(least, most):
    """The entropy of a marginal held between least and most times its mass, with a wall at each end."""
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, a = deblais.penalty_symbols()
    u = r / a
    return a * ((u - least) * symox.log((u - least) / (1 - least)) + (most - u) * symox.log((most - u) / (most - 1)))


@pytest.mark.parametrize("weight", (0.5, 0.05, 5e-3, 5e-4, 5e-6))
def test_custom_penalty_with_a_wall(weight):
    """No marginal passes the wall, the cost is a number on it, and the plan tends to a partial transport."""
    most = 3.0
    x, y, a, b = problem(41, 150, 120, 2, moved=0.4)
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.Divergence(_range_entropy(0, most), weight))
    assert plan.status == "optimal"
    C = ((x[:, None] - y[None]) ** 2).sum(-1)
    tight = 1e-9 * C.max()
    assert np.all(plan.f[:, None] + plan.g[None] <= C + tight)
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    u = np.bincount(plan.target, weights=plan.mass, minlength=len(b)) / b
    assert r == pytest.approx(a, rel=1e-9)
    assert np.all(u <= most * (1 + 1e-12))
    # The marginal that each potential asks for, a law of Fermi-Dirac.
    with np.errstate(over="ignore"):
        want = most / (1 + (most - 1) * np.exp(plan.g / weight))
    assert u == pytest.approx(want, rel=1e-6, abs=1e-8)
    inside = np.minimum(u, most)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(inside > 0, inside * np.log(inside), 0) + np.where(
            inside < most, (most - inside) * np.log((most - inside) / (most - 1)), 0
        )
    shipping = (plan.mass * C[plan.source, plan.target]).sum()
    assert np.isfinite(plan.cost)
    assert plan.cost == pytest.approx(shipping + weight * (b * value).sum(), rel=1e-8)
    # Between the transport into the range and the same with the most that the penalty can cost.
    capacity = deblais.solve(x, y, a, most * b, mass=a.sum())
    assert (
        capacity.cost * (1 - 1e-9) <= plan.cost <= capacity.cost + weight * most * np.log(most) * b.sum() * (1 + 1e-9)
    )


@pytest.mark.parametrize("weight", (0.05, 5e-4, 5e-6))
def test_custom_penalty_with_a_wall_on_the_sources(weight):
    """The sides exchanged: the same cost, the fixed marginals on the targets and the wall on the sources."""
    most = 3.0
    x, y, a, b = problem(41, 150, 120, 2, moved=0.4)
    entropy = _range_entropy(0, most)
    plan = deblais.unbalanced.solve(y, x, b, a, *sides((weight, np.inf), entropy))
    mirror = deblais.unbalanced.solve(x, y, a, b, *sides((np.inf, weight), entropy))
    assert plan.status == mirror.status == "optimal"
    assert plan.cost == pytest.approx(mirror.cost, rel=1e-9)
    assert np.bincount(plan.target, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.all(np.bincount(plan.source, weights=plan.mass, minlength=len(b)) <= most * b * (1 + 1e-12))


def test_custom_penalty_with_a_range_above_zero():
    """A range that starts above zero has no value on a target that receives nothing: every target receives its share."""
    least, most, weight = 0.5, 3.0, 0.05
    x, y, a, b = problem(43, 150, 120, 2, moved=0.4)
    plan = deblais.unbalanced.solve(
        x, y, a, b, deblais.Fixed(), deblais.Divergence(_range_entropy(least, most), weight)
    )
    assert plan.status == "optimal"
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(b)) / b
    assert np.bincount(plan.source, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.all(load > least) and np.all(load < most) and load.min() < least + 1e-3
    # No source would pay less elsewhere, at the price that each target asks for one more unit.
    price = weight * (np.log((load - least) / (1 - least)) - np.log((most - load) / (most - 1)))
    paid = ((x[:, None] - y[None]) ** 2).sum(-1) + price[None]
    regret = paid[plan.source, plan.target] - paid.min(1)[plan.source]
    assert regret.max() <= 1e-6 * (1 + np.abs(paid).min(1).max())


def _queues(times):
    """The queue of a counter that serves at the rate of times its mass, and the wait there summed over its customers."""
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, a = deblais.penalty_symbols()
    return {"queue": r / (times * a - r), "wait": -symox.log(1 - r / (times * a))}


@pytest.mark.parametrize("weight", (1e-2, 1e-5, 1e-8))
@pytest.mark.parametrize("name", ("queue", "wait"))
def test_custom_penalty_with_a_pole(name, weight):
    """A pole past which the formula still has values, as the queue of a counter does at its rate of service.

    Far past the pole such a formula is flat, and close to it concave: neither is a mass that the marginal may take.
    These penalties are the least on an empty target, not at its mass.
    """
    times = 1.25
    x, y, a, b = problem(47, 150, 120, 2, moved=0.4)
    rate = times * b
    assert a.sum() < rate.sum()
    plan = deblais.unbalanced.solve(x, y, a, b, *sides((np.inf, weight), _queues(times)[name]))
    assert plan.status == "optimal"
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    assert np.bincount(plan.source, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.all(load < rate)
    # No source gains by another target, at the price that one more unit of mass has there.
    price = weight * (rate / (rate - load) ** 2 if name == "queue" else 1 / (rate - load))
    paid = ((x[:, None] - y[None]) ** 2).sum(-1) + price[None]
    regret = paid[plan.source, plan.target] - paid.min(1)[plan.source]
    assert regret.max() <= 1e-7 * (1 + paid.min(1).max())


@pytest.mark.parametrize("name", ("queue", "wait"))
def test_custom_penalty_with_a_pole_under_the_mass(name):
    """A counter that serves less than its mass: the penalty has no value there, and the plan stays under the rate."""
    times, weight = 0.9, 1e-2
    x, y, a, b = problem(47, 150, 120, 2, moved=0.4)
    rate = times * b
    assert a.sum() < rate.sum()
    plan = deblais.unbalanced.solve(x, y, a, b, *sides((np.inf, weight), _queues(times)[name]))
    assert plan.status == "optimal"
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    assert np.bincount(plan.source, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.all(load < rate)
    price = weight * (rate / (rate - load) ** 2 if name == "queue" else 1 / (rate - load))
    paid = ((x[:, None] - y[None]) ** 2).sum(-1) + price[None]
    regret = paid[plan.source, plan.target] - paid.min(1)[plan.source]
    assert regret.max() <= 1e-7 * (1 + paid.min(1).max())


SHELF = (0.1, 1.0, 0.25)  # a unit left over, a sale missed, the spread of the demand of a shop of unit mean


def _shelf():
    """What a shop expects to pay for r units when its demand is random: units left over, sales missed.

    A pinball loss that the spread of the demand rounds. It grows like a line on both sides: its slope has a
    limit, which no mass reaches.
    """
    symox = pytest.importorskip("symox", minversion="0.1.2")
    left, missed, spread = SHELF
    r, a = deblais.penalty_symbols()
    return (left + missed) / 2 * (symox.sqrt(spread**2 * a + (r - a) ** 2) + (r - a)) - missed * (r - a)


@pytest.mark.parametrize("times", (0.6, 1.0, 2.5, 6.0, 40.0))
def test_custom_penalty_that_grows_like_a_line(times):
    """A fixed side that holds several times what the other asks for, against a penalty whose slope has a limit.

    The targets that take the excess come to that limit to nine digits and more, where the mass that a price asks
    for is no longer a number that means anything: the mass of the fixed side bounds it.
    """
    left, missed, spread = SHELF
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.unbalanced.solve(
        x, y, a, b, deblais.Fixed(), deblais.Divergence(_shelf(), 1.0), p=1, options=deblais.Options(potentials=True)
    )
    assert plan.status == "optimal"
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    assert np.bincount(plan.source, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.isfinite(plan.cost) and load.max() <= a.sum()
    # The potentials are feasible, tight where mass moves, and the slope of each penalty is minus its potential.
    way = np.linalg.norm(x[:, None] - y[None], axis=-1)
    slack = way - plan.f[:, None] - plan.g[None]
    assert slack.min() >= -1e-12
    assert np.abs(slack[plan.source, plan.target]).max() <= 1e-12
    z = (load - b) / (spread * np.sqrt(b))
    slope = (left + missed) / 2 * (1 + z / np.sqrt(1 + z * z)) - missed
    assert np.abs(slope + plan.g)[load > 0].max() <= 1e-9
    assert np.all((slope + plan.g)[load == 0] >= -1e-9)
    assert np.all(-plan.g < left)


@pytest.mark.parametrize("weight", (1e3, 1e6))
@pytest.mark.parametrize("times", (1.0, 2.5, 40.0))
def test_custom_penalty_with_a_side_held_by_a_heavy_weight(weight, times):
    """No side is fixed, and one is all but: what it holds is bounded by what the empty plan pays.

    Without that bound the first prices ask the targets for more than any number holds, and the solve stops
    there with an infinite cost.
    """
    left, missed, spread = SHELF
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.unbalanced.solve(
        x,
        y,
        a,
        b,
        deblais.Divergence(_shelf(), weight),
        deblais.Divergence(_shelf(), 1.0),
        p=1,
        options=deblais.Options(potentials=True),
    )
    assert plan.status == "optimal" and np.isfinite(plan.cost)
    way = np.linalg.norm(x[:, None] - y[None], axis=-1)
    slack = way - plan.f[:, None] - plan.g[None]
    assert slack.min() >= -1e-12
    assert np.abs(slack[plan.source, plan.target]).max() <= 1e-12

    def slope(held, masses):
        z = (held - masses) / (spread * np.sqrt(masses))
        return (left + missed) / 2 * (1 + z / np.sqrt(1 + z * z)) - missed

    sent = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    assert np.all(sent > 0)
    assert np.abs(weight * slope(sent, a) + plan.f).max() <= 1e-9 * weight
    assert np.abs(slope(load, b) + plan.g)[load > 0].max() <= 1e-9
    assert np.all((slope(load, b) + plan.g)[load == 0] >= -1e-9)
    # No more than the plan that ships nothing: the bound on the masses rests on it.
    nothing = weight * (left + missed) / 2 * (np.sqrt(spread**2 * a + a * a) - a) + missed * weight * a
    nothing = nothing.sum() + ((left + missed) / 2 * (np.sqrt(spread**2 * b + b * b) - b) + missed * b).sum()
    assert plan.cost <= nothing


HUBER = (
    "[](double r, double a) { double z = (r - a) / a; return a * (std::abs(z) <= 1 ? z * z / 2 : std::abs(z) - .5); }",
    "[](double r, double a) { double z = (r - a) / a; return z < -1 ? -1. : z > 1 ? 1. : z; }",
    "[](double r, double a) { double z = (r - a) / a; return std::abs(z) <= 1 ? 1 / a : 0.; }",
)


@pytest.mark.parametrize("hess", (True, False))
@pytest.mark.parametrize(
    "penalty, times, ends",
    (
        ((np.inf, 1.0), 0.3, True),
        ((np.inf, 0.2), 0.3, True),
        ((1.0, 1.0), 2.5, True),
        ((np.inf, 1.0), 2.5, False),
        ((np.inf, 0.2), 1.8, False),
    ),
)
def test_custom_penalty_with_a_line_is_optimal_or_says_it_is_not(penalty, times, ends, hess):
    """A penalty that is a line past twice the mass of its point: there a price allows many masses.

    Where no point is on the line the plan is the optimal one. Where some are, the masses are no longer a
    function of the prices: the plan is called optimal only if it is, and stalled otherwise.
    """
    value, grad, curvature = HUBER
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.unbalanced.solve(
        x,
        y,
        a,
        b,
        *sides(penalty, value, grad=grad, **dict(hess=curvature) if hess else {}),
        p=1,
        options=deblais.Options(potentials=True),
    )
    assert plan.status in ("optimal", "stalled")
    if ends:
        assert plan.status == "optimal"
    if plan.status != "optimal":
        return
    way = np.linalg.norm(x[:, None] - y[None], axis=-1)
    slack = way - plan.f[:, None] - plan.g[None]
    assert slack.min() >= -1e-11
    assert np.abs(slack[plan.source, plan.target]).max() <= 1e-11
    for held, masses, potential, weight in (
        (np.bincount(plan.source, weights=plan.mass, minlength=len(a)), a, plan.f, penalty[0]),
        (np.bincount(plan.target, weights=plan.mass, minlength=len(b)), b, plan.g, penalty[1]),
    ):
        if weight == np.inf:
            assert held == pytest.approx(masses, rel=1e-9)
            continue
        z = (held - masses) / masses
        inside = np.abs(z) < 1 - 1e-9
        assert np.abs(weight * z + potential)[inside & (held > 0)].max(initial=0) <= 1e-9
        assert np.all((weight * z + potential)[held == 0] >= -1e-9)
        assert np.abs(potential + weight)[z > 1 + 1e-9].max(initial=0) <= 1e-9  # on the line: the slope of the line


def test_custom_penalty_with_a_corner_past_a_flat_slope():
    """A slope that is nearly flat where the first model reads it, and steep a little further.

    The curvature there promises that a shift of the potentials within their rounding moves any
    mass: the plan of the first model once passed for the optimal one on that promise, at 0.96
    against 0.28. The masses that the potentials allow are now read from the function itself.
    """
    start = """const double eps = 1e-20, A = 2 / (2e12 + 1) - eps / 2;
        double b0, b1, b2;
        if (r <= 1.6) { b0 = A * (1.75 - r); b1 = -A; b2 = 0; }
        else if (r >= 1.9) { b0 = b1 = b2 = 0; }
        else {
            const double t = (r - 1.6) / 0.3;
            b0 = 0.3 * A * (0.5 - t + t * t * t - t * t * t * t / 2);
            b1 = A * (-1 + 3 * t * t - 2 * t * t * t);
            b2 = A * (6 * t - 6 * t * t) / 0.3;
        }
        const double q = 1.4 - r > 0 ? 1.4 - r : 0;"""
    value = (
        "[](double r, double a) { %s return a > 1.5 ? eps / 2 * (r - 2) * (r - 2) + b0 + q * q * q * q / 4 "
        ": (r - 1) * (r - 1) / 2; }" % start
    )
    grad = "[](double r, double a) { %s return a > 1.5 ? eps * (r - 2) + b1 - q * q * q : r - 1; }" % start
    hess = "[](double r, double a) { %s return a > 1.5 ? eps + b2 + 3 * q * q : 1.0; }" % start

    def cost(first):
        return max(1.4 - first, 0.0) ** 4 / 4 + (1 - first - 1) ** 2 / 2  # the terms in eps and A are under 1e-11

    best = min(cost(first) for first in np.linspace(0, 1, 100001))
    for curvature in (dict(hess=hess), {}):
        plan = deblais.unbalanced.solve(
            np.zeros((1, 2)),
            np.zeros((2, 2)),
            np.array([1.0]),
            np.array([2.0, 1.0]),
            *sides((np.inf, 1.0), value, grad=grad, **curvature),
            options=deblais.Options(threads=1),
        )
        assert plan.status in ("optimal", "stalled")
        if plan.status == "optimal":
            assert plan.cost == pytest.approx(best, abs=1e-8)


def _huber(r, a):
    z = (r - a) / a
    return a * (z * z / 2 if abs(z) <= 0.3 else 0.3 * (abs(z) - 0.15)), min(max(z, -0.3), 0.3)


def _flat(r, a):
    z = r / a
    if z < 0.5:
        return a * ((z - 0.5) ** 2 / 2 - 0.3 * (z - 0.5) + 0.15), z - 0.8
    if z <= 1:
        return a * 0.3 * (1 - z), -0.3
    return a * ((z - 1) ** 2 / 2 - 0.3 * (z - 1)), z - 1.3


# Divergences that are not smooth, or that do not hold every mass: C++ lambdas (value, slope,
# curvature), the value and the slope again in Python for the check, and the range of masses
# that the divergence holds, in masses of its point.
SHAPES = {
    "a line past a mass": dict(  # of Huber: the masses on the line share one price
        cxx=(
            "[](double r, double a) { const double z = (r - a) / a, t = std::abs(z); return a * (t <= .3 ? z * z / 2 : .3 * (t - .15)); }",
            "[](double r, double a) { const double z = (r - a) / a; return z < -.3 ? -.3 : z > .3 ? .3 : z; }",
            "[](double r, double a) { return std::abs(r - a) <= .3 * a ? 1 / a : 0.; }",
        ),
        python=_huber,
        range=(0.0, np.inf),
    ),
    "a line between two masses": dict(
        cxx=(
            "[](double r, double a) { const double z = r / a; return a * (z < .5 ? (z - .5) * (z - .5) / 2 - .3 * (z - .5) + .15 "
            ": z <= 1 ? .3 * (1 - z) : (z - 1) * (z - 1) / 2 - .3 * (z - 1)); }",
            "[](double r, double a) { const double z = r / a; return z < .5 ? z - .8 : z <= 1 ? -.3 : z - 1.3; }",
            "[](double r, double a) { return r < a / 2 || r > a ? 1 / a : 0.; }",
        ),
        python=_flat,
        range=(0.0, np.inf),
    ),
    "two lines": dict(  # the total variation
        cxx=(
            "[](double r, double a) { return std::abs(r - a); }",
            "[](double r, double a) { return r > a ? 1. : r < a ? -1. : 0.; }",
            "[](double, double) { return 0.; }",
        ),
        python=lambda r, a: (abs(r - a), float(np.sign(r - a))),
        range=(0.0, np.inf),
    ),
    "a corner": dict(
        cxx=(
            "[](double r, double a) { return std::abs(r - a) / 2 + (r - a) * (r - a) / (2 * a); }",
            "[](double r, double a) { return (r - a) / a + (r > a ? .5 : r < a ? -.5 : 0.); }",
            "[](double, double a) { return 1 / a; }",
        ),
        python=lambda r, a: (abs(r - a) / 2 + (r - a) ** 2 / (2 * a), (r - a) / a + np.sign(r - a) / 2),
        range=(0.0, np.inf),
    ),
    "a ceiling at the mass": dict(
        cxx=(
            "[](double r, double a) { return r > a ? HUGE_VAL : (r - a) * (r - a) / (2 * a); }",
            "[](double r, double a) { return r > a ? HUGE_VAL : (r - a) / a; }",
            "[](double, double a) { return 1 / a; }",
        ),
        python=lambda r, a: ((r - a) ** 2 / (2 * a), (r - a) / a),
        range=(0.0, 1.0),
    ),
    "a floor and a ceiling": dict(
        cxx=(
            "[](double r, double a) { return r > 2 * a || r < a / 2 ? HUGE_VAL : (r - a) * (r - a) / (2 * a); }",
            "[](double r, double a) { return r > 2 * a ? HUGE_VAL : r < a / 2 ? -HUGE_VAL : (r - a) / a; }",
            "[](double, double a) { return 1 / a; }",
        ),
        python=lambda r, a: ((r - a) ** 2 / (2 * a), (r - a) / a),
        range=(0.5, 2.0),
    ),
    "a wall above zero": dict(  # no value at half the mass or under: the penalty grows without bound towards it
        cxx=(
            "[](double r, double a) { const double z = 2 * r / a - 1; return z > 0 ? a * (z - std::log(z) - 1) / 2 : HUGE_VAL; }",
            "[](double r, double a) { const double z = 2 * r / a - 1; return z > 0 ? 1 - 1 / z : -HUGE_VAL; }",
            "[](double r, double a) { const double z = 2 * r / a - 1; return 2 / (z * z * a); }",
        ),
        python=lambda r, a: (a * (2 * r / a - 1 - np.log(2 * r / a - 1) - 1) / 2, 1 - 1 / (2 * r / a - 1)),
        range=(0.5, np.inf),
    ),
    "a pole under the mass": dict(
        cxx=(
            "[](double r, double a) { const double z = .8 - r / a; return z > 0 ? a * (r / a - std::log(z)) : HUGE_VAL; }",
            "[](double r, double a) { const double z = .8 - r / a; return z > 0 ? 1 + 1 / z : HUGE_VAL; }",
            "[](double r, double a) { const double z = .8 - r / a; return 1 / (z * z * a); }",
        ),
        python=lambda r, a: (a * (r / a - np.log(0.8 - r / a)), 1 + 1 / (0.8 - r / a)),
        range=(0.0, 0.8),
    ),
}


@pytest.mark.parametrize("hess", (True, False))
@pytest.mark.parametrize("weight", (0.02, 1.0))
@pytest.mark.parametrize("fixed", (None, 0, 1))
@pytest.mark.parametrize("name", tuple(SHAPES))
def test_custom_penalty_shapes(name, fixed, weight, hess):
    """Lines, corners, floors, ceilings and poles: the plan is the optimal one.

    On a line a price allows many masses, and at a corner or at an end of its range a mass allows many
    prices: the check holds each potential between the slopes of the divergence on both sides of
    the marginal of its point, with every slope allowed past an end of the range.
    """
    shape = SHAPES[name]
    value, grad, curvature = shape["cxx"]
    least, most = shape["range"]
    x, y, a, b = problem(61, 60, 50, 2, moved=0.3)
    penalty = [weight, weight]
    if fixed is not None:  # the fixed side ships a total that the other one holds
        penalty[fixed] = np.inf
        total = (least + min(most, 3.0)) / 2
        if fixed == 0:
            a = a * total * b.sum() / a.sum()
        else:
            b = b * total * a.sum() / b.sum()
    plan = deblais.unbalanced.solve(
        x,
        y,
        a,
        b,
        *sides(tuple(penalty), value, grad=grad, **dict(hess=curvature) if hess else {}),
        options=deblais.Options(potentials=True, threads=2),
    )
    assert plan.status == "optimal"
    C = costs(x, y)
    scale = C.max()
    assert (plan.f[:, None] + plan.g[None] - C).max() <= 1e-9 * scale
    if len(plan.mass):  # a penalty that grows from zero on both sides ships nothing
        assert np.abs(C[plan.source, plan.target] - plan.f[plan.source] - plan.g[plan.target]).max() <= 1e-9 * scale
    cost = (plan.mass * C[plan.source, plan.target]).sum()
    marginals = (
        np.bincount(plan.source, weights=plan.mass, minlength=len(a)),
        np.bincount(plan.target, weights=plan.mass, minlength=len(b)),
    )
    for w, potentials, marginal, masses in zip(penalty, (plan.f, plan.g), marginals, (a, b)):
        if w == np.inf:
            assert marginal == pytest.approx(masses, rel=1e-9)
            continue
        for potential, r, m in zip(potentials, marginal, masses):
            near = 1e-7 * m
            assert least * m - near <= r <= most * m + near
            r = min(max(r, least * m), most * m)
            cost += w * shape["python"](r, m)[0]
            below = -np.inf if r - near < least * m else shape["python"](r - near, m)[1]
            above = np.inf if r + near > most * m else shape["python"](r + near, m)[1]
            assert w * below - 1e-6 * scale <= -potential <= w * above + 1e-6 * scale
    assert plan.cost == pytest.approx(cost, rel=1e-7)


def test_custom_penalty_without_a_plan():
    """Two sides whose penalties leave them no total mass in common: an error that says so at once."""
    value, grad, curvature = SHAPES["a floor and a ceiling"]["cxx"]  # each point holds from half its mass to twice
    x, y, a, b = problem(3, 30, 40, 2)
    functions = dict(function=value, grad=grad, hess=curvature)
    with pytest.raises(ValueError, match="no total mass in common"):
        deblais.unbalanced.solve(x, y, a, 5 * b * a.sum() / b.sum(), *sides(1.0, **functions))
    with pytest.raises(ValueError, match="no total mass in common"):
        deblais.unbalanced.solve(x, y, a, 3 * b * a.sum() / b.sum(), *sides((np.inf, 1.0), **functions))
    with pytest.raises(ValueError, match="no total mass in common"):
        deblais.unbalanced.solve(x, y, 3 * a * b.sum() / a.sum(), b, *sides((1.0, np.inf), **functions))
    assert deblais.unbalanced.solve(x, y, a, 3 * b * a.sum() / b.sum(), *sides(1.0, **functions)).status == "optimal"


def test_sympy_expressions_are_refused_with_the_way_out():
    """deblais reads the expressions of symox alone: one of SymPy, or its name as a backend, says what to write."""
    sympy = pytest.importorskip("sympy")
    x, y, a, b = problem(3, 20, 20, 2)
    r, m = sympy.symbols("r a", positive=True)
    with pytest.raises(ValueError, match="built with symox"):
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(m * (r / m - 1) ** 2, 0.5))
    with pytest.raises(ValueError, match="built with symox"):
        deblais.unbalanced.solve(x, y, a, b, *sides((0.5, 0.5), (m * (r / m - 1) ** 2, m * (r / m - 1) ** 2)))
    with pytest.raises(ValueError, match="built with symox"):
        deblais.solve(x, y, cost=sympy.Symbol("x[0]") ** 2)
    with pytest.raises(ValueError, match="built with symox"):
        deblais.penalty_symbols("sympy")
    with pytest.raises(ValueError, match="built with symox"):
        deblais.symbols(2, backend="sympy")


@pytest.mark.parametrize("p", ["3/2", "4/3", "-1/2", "5", "3/4", "7/5"])
def test_symbolic_powers_go_by_roots_and_products(p):
    """A power printed as products of a root gives the plan of std::pow: the last one has no root and keeps it."""
    from deblais import _jit

    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, m = deblais.penalty_symbols()
    q = symox.Rational(p)
    penalty = m * ((r / m) ** q - q * (r / m - 1) - 1) / (q * (q - 1))
    assert ("std::pow" in _jit._statements(penalty)) == (p == "7/5")
    e = float(q)
    form = "[](double r, double a) { const double s = r / a, p = %r; return %%s; }" % e
    x, y, a, b = problem(17, 150, 170, 2, moved=0.2)
    expected = deblais.unbalanced.solve(
        x,
        y,
        a,
        b,
        deblais.Divergence(
            form % "a * (std::pow(s, p) - p * (s - 1) - 1) / (p * (p - 1))",
            0.1,
            grad=form % "(std::pow(s, p - 1) - 1) / (p - 1)",
            hess=form % "std::pow(s, p - 2) / a",
        ),
    )
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.1, penalty))
    assert plan.status == expected.status == "optimal"
    assert plan.cost == pytest.approx(expected.cost, rel=1e-10)
    received = [np.bincount(p.target, weights=p.mass, minlength=len(b)) for p in (plan, expected)]
    np.testing.assert_allclose(*received, rtol=1e-7, atol=1e-12)


def test_symbolic_penalty_is_prepared_once(monkeypatch):
    """Derivatives, their simplification and their C++ are the work of the first solve with an expression."""
    from deblais import _jit

    prepared = []
    prepare = _jit._symbolic_penalty
    monkeypatch.setattr(
        _jit, "_symbolic_penalty", lambda penalty, backend: prepared.append(penalty) or prepare(penalty, backend)
    )
    monkeypatch.setattr(_jit, "_SOURCES", {})
    x, y, a, b = problem(5, 40, 50, 2)
    costs_ = {
        deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(expression("Hellinger"), 0.2)).cost for _ in range(3)
    }
    assert len(prepared) == 1 and len(costs_) == 1
    deblais.unbalanced.solve(x, y, a, b, deblais.Divergence(expression("power 3"), 0.2))
    assert len(prepared) == 2


def test_python_penalty_is_compiled_once_and_again_when_what_it_reads_changes(monkeypatch):
    """Numba compiles a function with the values it reads outside: the kernel is kept as long as they are the same."""
    pytest.importorskip("numba")
    from deblais import _jit

    built = []
    build = _jit._NumbaKernel.__init__
    monkeypatch.setattr(
        _jit._NumbaKernel, "__init__", lambda self, *functions: built.append(functions) or build(self, *functions)
    )
    monkeypatch.setattr(_jit, "_NUMBA", {})
    weight = 1.0

    def value(r, a):
        return weight * (r - a) ** 2 / (2 * a)

    def grad(r, a):
        return weight * (r - a) / a

    def lambdas_of(w):
        return dict(
            function="[](double r, double a) { return %r * (r - a) * (r - a) / (2 * a); }" % w,
            grad="[](double r, double a) { return %r * (r - a) / a; }" % w,
        )

    x, y, a, b = problem(6, 60, 70, 2, moved=0.3)
    first = deblais.unbalanced.solve(x, y, a, b, *sides(0.2, value, grad=grad))
    again = deblais.unbalanced.solve(x, y, a, b, *sides(0.2, value, grad=grad))
    assert len(built) == 1 and again.cost == first.cost
    assert first.cost == pytest.approx(
        deblais.unbalanced.solve(x, y, a, b, *sides(0.2, **lambdas_of(1.0))).cost, rel=1e-11
    )
    weight = 3.0
    other = deblais.unbalanced.solve(x, y, a, b, *sides(0.2, value, grad=grad))
    assert len(built) == 2
    assert other.cost == pytest.approx(
        deblais.unbalanced.solve(x, y, a, b, *sides(0.2, **lambdas_of(3.0))).cost, rel=1e-11
    )
    assert other.cost > first.cost * 1.5


@pytest.mark.parametrize("form", ["lambdas", "python"])
def test_custom_penalty_without_curvature_on_masses_that_underflow(form):
    """A mass so small that a step of its hundred-thousandth is zero has the curvature of a point without mass."""
    if form == "python":
        pytest.importorskip("numba")
    value, grad, _ = DIVERGENCES["L2"]["cxx" if form == "lambdas" else "python"]
    x, y, a, b = problem(8, 12, 14, 2)
    a[:3] = 1e-320
    b[:2] = 1e-310
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.3, value, grad=grad))
    assert plan.status == "optimal" and np.isfinite(plan.cost)
