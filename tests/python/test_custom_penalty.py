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


def _kl(r, m):
    some = r > 0
    return np.where(some, r * np.log(np.where(some, r, 1) / m), 0) - r + m


# Each divergence D(r | a): its value, the marginal that a slope y asks for (the inverse of its
# derivative in r, zero below the slope at zero), the slope that it never reaches, then the three
# forms of its function: an expression of the symbols, C++ lambdas and Python functions (value,
# derivative, second derivative).
DIVERGENCES = {
    "KL": dict(
        value=_kl, mass=lambda y, m: m * np.exp(y), top=np.inf,
        symbolic=lambda s, r, a: r * s.log(r / a) - r + a,
        cxx=("[](double r, double a) { return r > 0 ? r * std::log(r / a) - r + a : a; }",
             "[](double r, double a) { return std::log(r / a); }",
             "[](double r, double a) { return 1 / r; }"),
        python=(lambda r, a: r * np.log(r / a) - r + a, lambda r, a: np.log(r / a), lambda r, a: 1 / r)),
    "L2": dict(
        value=lambda r, m: (r - m) ** 2 / 2, mass=lambda y, m: np.maximum(m + y, 0), top=np.inf,
        symbolic=lambda s, r, a: (r - a) ** 2 / 2,
        cxx=("[](double r, double a) { return (r - a) * (r - a) / 2; }",
             "[](double r, double a) { return r - a; }",
             "[](double, double) { return 1.; }"),
        python=(lambda r, a: (r - a) ** 2 / 2, lambda r, a: r - a, lambda r, a: 1.)),
    "Hellinger": dict(
        value=lambda r, m: 2 * (np.sqrt(r) - np.sqrt(m)) ** 2, mass=lambda y, m: m / (1 - y / 2) ** 2, top=2.,
        symbolic=lambda s, r, a: 2 * (s.sqrt(r) - s.sqrt(a)) ** 2,
        cxx=("[](double r, double a) { const double q = std::sqrt(r) - std::sqrt(a); return 2 * q * q; }",
             "[](double r, double a) { return 2 * (1 - std::sqrt(a / r)); }",
             "[](double r, double a) { return std::sqrt(a / r) / r; }"),
        python=(lambda r, a: 2 * (np.sqrt(r) - np.sqrt(a)) ** 2, lambda r, a: 2 * (1 - np.sqrt(a / r)),
                lambda r, a: np.sqrt(a / r) / r)),
    "reverse KL": dict(
        value=lambda r, m: m * np.log(m / r) + r - m, mass=lambda y, m: m / (1 - y), top=1.,
        symbolic=lambda s, r, a: a * s.log(a / r) + r - a,
        cxx=("[](double r, double a) { return a * std::log(a / r) + r - a; }",
             "[](double r, double a) { return 1 - a / r; }",
             "[](double r, double a) { return a / (r * r); }"),
        python=(lambda r, a: a * np.log(a / r) + r - a, lambda r, a: 1 - a / r, lambda r, a: a / (r * r))),
    "power 3": dict(
        value=lambda r, m: m * ((r / m) ** 3 - 3 * (r / m - 1) - 1) / 6,
        mass=lambda y, m: m * np.sqrt(np.maximum(1 + 2 * y, 0)), top=np.inf,
        symbolic=lambda s, r, a: a * ((r / a) ** 3 - 3 * (r / a - 1) - 1) / 6,
        cxx=("[](double r, double a) { const double s = r / a; return a * (s * s * s - 3 * (s - 1) - 1) / 6; }",
             "[](double r, double a) { const double s = r / a; return (s * s - 1) / 2; }",
             "[](double r, double a) { return r / (a * a); }"),
        python=(lambda r, a: a * ((r / a) ** 3 - 3 * (r / a - 1) - 1) / 6, lambda r, a: ((r / a) ** 2 - 1) / 2,
                lambda r, a: r / (a * a))),
}
NAMES = tuple(DIVERGENCES)


def expression(name, backend="sympy"):
    symbolic = pytest.importorskip(backend)
    return DIVERGENCES[name]["symbolic"](symbolic, *deblais.penalty_symbols(backend))


def lambdas(name, hess=True):
    value, grad, curvature = DIVERGENCES[name]["cxx"]
    return dict(penalty=value, penalty_grad=grad, **(dict(penalty_hess=curvature) if hess else {}))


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
    primal, dual = (plan.mass * C[plan.source, plan.target]).sum(), 0.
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


def problem(seed, n, m, dim, moved=0.):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (.2 + rng.random(n)) / n, 1.3 * (.2 + rng.random(m)) / m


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
    bounds = [(-.999 * weight * DIVERGENCES[name]["top"] if weight * DIVERGENCES[name]["top"] < np.inf else None, None)
              for name, weight, count in zip(names, weights, (n, m)) for _ in range(count)]
    # Where a mass reaches zero the slope of the dual may have no bound (the cubic divergence), and
    # a line search gives up near its end: the search starts again from there. The value it reaches
    # is a lower bound of the cost whatever its status, and the test asks for the cost itself.
    start = np.zeros(n + m)
    for _ in range(4):
        result = minimize(value, start, jac=True, method="SLSQP", bounds=bounds,
                          constraints=dict(type="ineq", fun=lambda v: C.ravel() - v[i] - v[n + j], jac=lambda v: jacobian),
                          options=dict(maxiter=3000, ftol=1e-14))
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
    x, y, a, b = problem(200 + seed, n, m, dim, moved=.3 * (seed % 3))
    a, b = a * n, b * m
    penalty = (.05, .5, 5.)[seed % 3]
    C = costs(x, y)
    plan = deblais.solve(x, y, a, b, unbalanced=penalty, penalty=expression(name))
    check_plan(plan, C, a, b, name, penalty)
    assert plan.cost == pytest.approx(reference(C, a, b, name, penalty), rel=2e-6, abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_custom_penalty_sides_against_a_maximization(seed):
    rng = np.random.default_rng(50 + seed)
    n, m, dim = rng.integers(2, 7), rng.integers(2, 7), rng.integers(1, 4)
    x, y, a, b = problem(300 + seed, n, m, dim, moved=.2 * (seed % 2))
    a, b = a * n, b * m
    names = (NAMES[seed % 5], NAMES[(seed + 2) % 5])
    penalty = ((.3, .05), (2., np.inf), (np.inf, .4), (.05, 1.))[seed % 4]
    C = costs(x, y)
    plan = deblais.solve(x, y, a, b, unbalanced=penalty, penalty=tuple(expression(name) for name in names))
    check_plan(plan, C, a, b, names, penalty)
    assert plan.cost == pytest.approx(reference(C, a, b, names, penalty), rel=2e-6, abs=1e-9)


@pytest.mark.parametrize("kind", ("KL", "L2"))
@pytest.mark.parametrize("penalty", (1e-3, .05, 1., 300., (.2, np.inf), (np.inf, .05), (.5, .02)))
def test_custom_penalty_against_the_penalties_of_the_library(kind, penalty):
    x, y, a, b = problem(7, 400, 350, 2, moved=.2)
    known = deblais.solve(x, y, a, b, unbalanced=penalty, unbalanced_type=kind)
    plan = deblais.solve(x, y, a, b, unbalanced=penalty, penalty=expression(kind))
    check_plan(plan, costs(x, y), a, b, kind, penalty)
    assert plan.cost == pytest.approx(known.cost, rel=1e-11)
    assert plan.transported_mass == pytest.approx(known.transported_mass, rel=1e-9)
    # The arcs themselves may differ where one plan ships a mass that is rounding for the other.
    assert plan.shape == known.shape
    np.testing.assert_allclose(plan.dense(), known.dense(), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_forms(name):
    """The same divergence as an expression of two backends, as C++ lambdas and as Python functions."""
    x, y, a, b = problem(11, 220, 260, 2, moved=.25)
    C = costs(x, y)
    expected = deblais.solve(x, y, a, b, unbalanced=.08, penalty=expression(name))
    check_plan(expected, C, a, b, name, .08)
    forms = [lambdas(name), lambdas(name, hess=False)]
    if pytest.importorskip("symox"):
        forms.append(dict(penalty=expression(name, "symox")))
    for form in forms:
        plan = deblais.solve(x, y, a, b, unbalanced=.08, **form)
        check_plan(plan, C, a, b, name, .08)
        assert plan.cost == pytest.approx(expected.cost, rel=1e-11)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_python_functions(name):
    pytest.importorskip("numba")
    x, y, a, b = problem(12, 180, 150, 3, moved=.1)
    C = costs(x, y)
    expected = deblais.solve(x, y, a, b, unbalanced=.3, **lambdas(name))
    value, grad, hess = DIVERGENCES[name]["python"]
    for functions in (dict(penalty=value, penalty_grad=grad, penalty_hess=hess), dict(penalty=value, penalty_grad=grad)):
        plan = deblais.solve(x, y, a, b, unbalanced=.3, **functions)
        check_plan(plan, C, a, b, name, .3)
        assert plan.cost == pytest.approx(expected.cost, rel=1e-11)


def test_custom_penalty_python_functions_already_compiled():
    numba = pytest.importorskip("numba")
    x, y, a, b = problem(13, 60, 50, 2)
    value, grad, _ = DIVERGENCES["Hellinger"]["python"]
    plan = deblais.solve(x, y, a, b, unbalanced=.3, penalty=numba.njit(value), penalty_grad=numba.njit(grad))
    check_plan(plan, costs(x, y), a, b, "Hellinger", .3)
    with pytest.raises(ValueError, match="penalty_grad"):
        deblais.solve(x, y, a, b, unbalanced=.3, penalty=value)
    with pytest.raises(ValueError, match="penalty_hess"):
        deblais.solve(x, y, a, b, unbalanced=.3, penalty=value, penalty_grad=grad, penalty_hess="[](double, double) { return 1.; }")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dim", range(1, 5))
@pytest.mark.parametrize("p", [2, 1, 1.5])
def test_custom_penalty_optimality(name, dim, p):
    for seed, penalty in enumerate((1e-3, .05, 1., 300.)):
        x, y, a, b = problem(20 * dim + seed, 130, 170, dim, moved=.2 * (seed % 2))
        plan = deblais.solve(x, y, a, b, p=p, unbalanced=penalty, **lambdas(name))
        check_plan(plan, costs(x, y, p), a, b, name, penalty)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_sides(name):
    x, y, a, b = problem(5, 150, 120, 2, moved=.3)
    C = costs(x, y)
    other = "Hellinger" if name != "Hellinger" else "power 3"
    pair = dict(penalty=(DIVERGENCES[name]["cxx"][0], DIVERGENCES[other]["cxx"][0]),
                penalty_grad=(DIVERGENCES[name]["cxx"][1], DIVERGENCES[other]["cxx"][1]))
    for penalty in ((.3, .02), (.02, .3), (.3, np.inf), (np.inf, .3), (.3, 0.), (0., .3)):
        plan = deblais.solve(x, y, a, b, unbalanced=penalty, **pair)
        r, s = check_plan(plan, C, a, b, (name, other), penalty)
        if penalty[1] == np.inf:
            np.testing.assert_allclose(s, b, rtol=1e-9)
        if penalty[0] == np.inf:
            np.testing.assert_allclose(r, a, rtol=1e-9)
    # A side free of charge on both sides ships nothing; one divergence for both sides is the pair of it twice.
    assert len(deblais.solve(x, y, a, b, unbalanced=(0., 0.), **pair).mass) == 0
    once = deblais.solve(x, y, a, b, unbalanced=.1, **lambdas(name))
    twice = deblais.solve(x, y, a, b, unbalanced=(.1, .1), penalty=(DIVERGENCES[name]["cxx"][0],) * 2,
                          penalty_grad=(DIVERGENCES[name]["cxx"][1],) * 2)
    assert once.cost == pytest.approx(twice.cost, rel=1e-12)
    # An expression for the sources and C++ lambdas for the targets.
    mixed = deblais.solve(x, y, a, b, unbalanced=(.3, .02), penalty=(expression(name), DIVERGENCES[other]["cxx"][0]),
                          penalty_grad=(None, DIVERGENCES[other]["cxx"][1]))
    assert mixed.cost == pytest.approx(deblais.solve(x, y, a, b, unbalanced=(.3, .02), **pair).cost, rel=1e-11)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_points_without_mass(name):
    x, y, a, b = problem(6, 80, 90, 2, moved=.2)
    a[::5] = 0
    b[3::7] = 0
    C = costs(x, y)
    for penalty in (.05, (.05, np.inf), (np.inf, 2.)):
        plan = deblais.solve(x, y, a, b, unbalanced=penalty, **lambdas(name))
        check_plan(plan, C, a, b, name, penalty)
        keep, kept = a > 0, b > 0
        alone = deblais.solve(x[keep], y[kept], a[keep], b[kept], unbalanced=penalty, **lambdas(name))
        assert plan.cost == pytest.approx(alone.cost, rel=1e-11)
    # A side without any mass: nothing is shipped, and the other side pays for its masses, where it can.
    nothing = deblais.solve(x, y, a, np.zeros_like(b), unbalanced=.5, **lambdas(name))
    assert len(nothing.mass) == 0 and nothing.transported_mass == 0
    at_zero = dict(KL=a.sum(), L2=(a ** 2).sum() / 2, Hellinger=2 * a.sum(), **{"reverse KL": np.inf, "power 3": a.sum() / 3})
    assert nothing.cost == pytest.approx(.5 * at_zero[name], rel=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_custom_penalty_on_large_clouds(name):
    x, y, a, b = problem(8, 30000, 26000, 2, moved=.15)
    plan = deblais.solve(x, y, a, b, unbalanced=.05, **lambdas(name))
    assert plan.status == "optimal"
    f, g = plan.f, plan.g
    rows = np.arange(0, 30000, 97)
    C = costs(x[rows], y)
    assert np.all(f[rows, None] + g[None] <= C + 1e-9 * C.max())
    r = np.bincount(plan.source, weights=plan.mass, minlength=len(a))
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    for potential, held, masses in ((f, r, a), (g, s, b)):
        want = DIVERGENCES[name]["mass"](-potential / .05, masses)
        assert np.all(abs(held - want) <= 1e-8 * masses.max() + 1e-7 * want)
    one = deblais.solve(x, y, a, b, unbalanced=.05, threads=1, **lambdas(name))
    assert one.cost == pytest.approx(plan.cost, rel=1e-11)


def test_custom_penalty_parameters_and_cache():
    """A parameter of the divergence is substituted in the expression; each value is its own compiled function."""
    sympy = pytest.importorskip("sympy")
    r, a = deblais.penalty_symbols()
    q = sympy.Symbol("q", positive=True)
    power = a * ((r / a) ** q - q * (r / a - 1) - 1) / (q * (q - 1))
    x, y, m, w = problem(9, 120, 100, 2, moved=.2)
    with pytest.raises(ValueError, match="unexpected penalty symbol q"):
        deblais.solve(x, y, m, w, unbalanced=.1, penalty=power)
    cube = deblais.solve(x, y, m, w, unbalanced=.1, penalty=power.subs(q, 3))
    check_plan(cube, costs(x, y), m, w, "power 3", .1)
    # At q = 2 it is (r - a)^2 / (2 a), the quadratic penalty of the library over the mass of each point.
    square = deblais.solve(x, y, m, w, unbalanced=.1, penalty=power.subs(q, 2))
    same = deblais.solve(x, y, m, w, unbalanced=.1, penalty="[](double r, double a) { return (r - a) * (r - a) / (2 * a); }",
                         penalty_grad="[](double r, double a) { return (r - a) / a; }",
                         penalty_hess="[](double r, double a) { return 1 / a; }")
    assert square.cost == pytest.approx(same.cost, rel=1e-11)
    assert same.stats["local_problems"] == 1  # the first quadratic problem is the problem itself
    # Close to q = 1 the power divergence is the Kullback-Leibler one.
    near = deblais.solve(x, y, m, w, unbalanced=.1, penalty=power.subs(q, sympy.Rational(1000001, 1000000)))
    assert near.cost == pytest.approx(deblais.solve(x, y, m, w, unbalanced=.1, unbalanced_type="KL").cost, rel=1e-5)
    again = deblais.solve(x, y, m, w, unbalanced=.1, penalty=power.subs(q, 3))
    assert again.cost == cube.cost


def test_custom_penalty_validation():
    x, y, a, b = problem(3, 12, 10, 2)
    value, grad, hess = DIVERGENCES["Hellinger"]["cxx"]
    good = dict(penalty=value, penalty_grad=grad)
    with pytest.raises(ValueError, match="needs its weight"):
        deblais.solve(x, y, a, b, **good)
    with pytest.raises(ValueError, match="replaces unbalanced_type"):
        deblais.solve(x, y, a, b, unbalanced=.5, unbalanced_type="KL", **good)
    with pytest.raises(ValueError, match="go with penalty"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty_grad=grad)
    with pytest.raises(ValueError, match="needs penalty_grad"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=value)
    with pytest.raises(ValueError, match="needs its function"):
        deblais.solve(x, y, a, b, unbalanced=.5, unbalanced_type="custom")
    with pytest.raises(ValueError, match="nonempty"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=value, penalty_grad=" ")
    with pytest.raises(ValueError, match="a pair"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=(value, value, value), penalty_grad=grad)
    with pytest.raises(ValueError, match="penalty must be"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=3.)
    with pytest.raises(ValueError, match="C\\+\\+ penalty compilation failed"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty="[](double r, double a) { return nothing; }", penalty_grad=grad)
    # A function whose derivative is never positive has no best marginal; neither has one that is not convex.
    with pytest.raises(ValueError, match="derivative of a penalty function"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty="[](double r, double) { return -r; }",
                      penalty_grad="[](double, double) { return -1.; }")
    with pytest.raises(ValueError, match="must be convex"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty="[](double r, double a) { return -(r - a) * (r - a); }",
                      penalty_grad="[](double r, double a) { return -2 * (r - a); }")
    # The penalties of the two sides cannot both be infinite, nor negative.
    with pytest.raises(ValueError):
        deblais.solve(x, y, a, b, unbalanced=(np.inf, np.inf), **good)
    with pytest.raises(ValueError):
        deblais.solve(x, y, a, b, unbalanced=-1., **good)
    # Real flows and the method of the smooth penalties only.
    with pytest.raises(ValueError, match="real flows"):
        deblais.solve(x, y, a, b, unbalanced=.5, flows="integer", **good)
    with pytest.raises(ValueError, match="one method"):
        deblais.solve(x, y, a, b, unbalanced=.5, method="multiscale", **good)
    # The other entry points do not take a penalty function.
    with pytest.raises(TypeError, match="solve only"):
        deblais.tune(x, y, a, b, unbalanced=.5, **good)
    with pytest.raises(TypeError):
        deblais.solve_grid(np.ones((4, 4)), np.ones((4, 4)), unbalanced=.5, **good)
    with pytest.raises(TypeError):
        deblais.solve_matrix(costs(x, y), a, b, unbalanced=.5, **good)
    with pytest.raises(ValueError, match="penalty function"):
        deblais.solve_matrix(costs(x, y), a, b, unbalanced=.5, unbalanced_type="custom")
    sympy = pytest.importorskip("sympy")
    r, m = deblais.penalty_symbols()
    with pytest.raises(ValueError, match="differentiated symbolically"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=(r - m) ** 2, penalty_grad=grad)
    with pytest.raises(ValueError, match="depend on the marginal"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=m ** 2)
    with pytest.raises(ValueError, match="unexpected penalty symbol"):
        deblais.solve(x, y, a, b, unbalanced=.5, penalty=(sympy.Symbol("s") - m) ** 2)
    with pytest.raises(ValueError, match="backend"):
        deblais.penalty_symbols("numpy")


def test_custom_penalty_gradients():
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    x0, y0, a0, b0 = problem(4, 9, 7, 2)
    a0, b0 = 9 * a0, 7 * b0
    form = lambdas("Hellinger")
    x, y = torch.tensor(x0, **double), torch.tensor(y0, **double)
    plan = deblais.solve(x, y, a0, b0, unbalanced=.7, **form)
    plan.cost.backward()

    def value(x_=x0, y_=y0):
        return deblais.solve(x_, y_, a0, b0, unbalanced=.7, **form).cost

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
    # The masses and the weight of the penalty are not differentiated.
    for masses in (dict(a=torch.tensor(a0, **double), b=b0), dict(a=a0, b=torch.tensor(b0, **double))):
        with pytest.raises(ValueError, match="with respect to the points"):
            deblais.solve(x0, y0, masses["a"], masses["b"], unbalanced=.7, **form)
    with pytest.raises(ValueError, match="with respect to the points"):
        deblais.solve(x0, y0, a0, b0, unbalanced=torch.tensor(.7, **double), **form)
    # Tensors that ask for no gradient pass, and the plan comes back in their type.
    plain = deblais.solve(torch.tensor(x0), torch.tensor(y0), torch.tensor(a0), torch.tensor(b0),
                          unbalanced=torch.tensor(.7, dtype=torch.float64), **form)
    assert torch.is_tensor(plain.cost) and plain.cost.item() == pytest.approx(plan.cost.item(), rel=1e-12)


def _range_entropy(least, most):
    """The entropy of a marginal held between least and most times its mass, with a wall at each end."""
    sympy = pytest.importorskip("sympy")
    r, a = deblais.penalty_symbols("sympy")
    u = r / a
    return a * ((u - least) * sympy.log((u - least) / (1 - least)) + (most - u) * sympy.log((most - u) / (most - 1)))


@pytest.mark.parametrize("weight", (.5, .05, 5e-3, 5e-4, 5e-6))
def test_custom_penalty_with_a_wall(weight):
    """No marginal passes the wall, the cost is a number on it, and the plan tends to a partial transport."""
    most = 3.
    x, y, a, b = problem(41, 150, 120, 2, moved=.4)
    plan = deblais.solve(x, y, a, b, unbalanced=(np.inf, weight), penalty=_range_entropy(0, most))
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
            inside < most, (most - inside) * np.log((most - inside) / (most - 1)), 0)
    shipping = (plan.mass * C[plan.source, plan.target]).sum()
    assert np.isfinite(plan.cost)
    assert plan.cost == pytest.approx(shipping + weight * (b * value).sum(), rel=1e-8)
    # Between the transport into the range and the same with the most that the penalty can cost.
    capacity = deblais.solve(x, y, a, most * b, m=a.sum())
    assert capacity.cost * (1 - 1e-9) <= plan.cost <= capacity.cost + weight * most * np.log(most) * b.sum() * (1 + 1e-9)


@pytest.mark.parametrize("weight", (.05, 5e-4, 5e-6))
def test_custom_penalty_with_a_wall_on_the_sources(weight):
    """The sides exchanged: the same cost, the fixed marginals on the targets and the wall on the sources."""
    most = 3.
    x, y, a, b = problem(41, 150, 120, 2, moved=.4)
    entropy = _range_entropy(0, most)
    plan = deblais.solve(y, x, b, a, unbalanced=(weight, np.inf), penalty=entropy)
    mirror = deblais.solve(x, y, a, b, unbalanced=(np.inf, weight), penalty=entropy)
    assert plan.status == mirror.status == "optimal"
    assert plan.cost == pytest.approx(mirror.cost, rel=1e-9)
    assert np.bincount(plan.target, weights=plan.mass, minlength=len(a)) == pytest.approx(a, rel=1e-9)
    assert np.all(np.bincount(plan.source, weights=plan.mass, minlength=len(b)) <= most * b * (1 + 1e-12))


def test_custom_penalty_without_a_value_at_zero():
    """A range that starts above zero has no value on the marginals that receive nothing: an error says so."""
    x, y, a, b = problem(43, 150, 120, 2, moved=.4)
    with pytest.raises(ValueError, match="not a number"):
        deblais.solve(x, y, a, b, unbalanced=(np.inf, .05), penalty=_range_entropy(.5, 3.))


def _queues(times):
    """The queue of a counter that serves at the rate of times its mass, and the wait there summed over its customers."""
    sympy = pytest.importorskip("sympy")
    r, a = deblais.penalty_symbols("sympy")
    return {"queue": r / (times * a - r), "wait": -sympy.log(1 - r / (times * a))}


@pytest.mark.parametrize("weight", (1e-2, 1e-5, 1e-8))
@pytest.mark.parametrize("name", ("queue", "wait"))
def test_custom_penalty_with_a_pole(name, weight):
    """A pole past which the formula still has values, as the queue of a counter does at its rate of service.

    Far past the pole such a formula is flat, and close to it concave: neither is a mass that the marginal may take.
    These penalties are the least on an empty target, not at its mass.
    """
    times = 1.25
    x, y, a, b = problem(47, 150, 120, 2, moved=.4)
    rate = times * b
    assert a.sum() < rate.sum()
    plan = deblais.solve(x, y, a, b, unbalanced=(np.inf, weight), penalty=_queues(times)[name])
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
    """A penalty must have a value at the mass of each point: a pole under it is an error that says so."""
    x, y, a, b = problem(47, 150, 120, 2, moved=.4)
    with pytest.raises(ValueError, match="at the mass of each point"):
        deblais.solve(x, y, a, b, unbalanced=(np.inf, .01), penalty=_queues(.9)[name])


SHELF = (.1, 1., .25)  # a unit left over, a sale missed, the spread of the demand of a shop of unit mean


def _shelf():
    """What a shop expects to pay for r units when its demand is random: units left over, sales missed.

    A pinball loss that the spread of the demand rounds. It grows like a line on both sides: its slope has a
    limit, which no mass reaches.
    """
    sympy = pytest.importorskip("sympy")
    left, missed, spread = SHELF
    r, a = deblais.penalty_symbols("sympy")
    return (left + missed) / 2 * (sympy.sqrt(spread ** 2 * a + (r - a) ** 2) + (r - a)) - missed * (r - a)


@pytest.mark.parametrize("times", (.6, 1., 2.5, 6., 40.))
def test_custom_penalty_that_grows_like_a_line(times):
    """A fixed side that holds several times what the other asks for, against a penalty whose slope has a limit.

    The targets that take the excess come to that limit to nine digits and more, where the mass that a price asks
    for is no longer a number that means anything: the mass of the fixed side bounds it.
    """
    left, missed, spread = SHELF
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.solve(x, y, a, b, unbalanced=(np.inf, 1.), penalty=_shelf(), p=1, potentials=True)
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
@pytest.mark.parametrize("times", (1., 2.5, 40.))
def test_custom_penalty_with_a_side_held_by_a_heavy_weight(weight, times):
    """No side is fixed, and one is all but: what it holds is bounded by what the empty plan pays.

    Without that bound the first prices ask the targets for more than any number holds, and the solve stops
    there with an infinite cost.
    """
    left, missed, spread = SHELF
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.solve(x, y, a, b, unbalanced=(weight, 1.), penalty=_shelf(), p=1, potentials=True)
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
    nothing = weight * (left + missed) / 2 * (np.sqrt(spread ** 2 * a + a * a) - a) + missed * weight * a
    nothing = nothing.sum() + ((left + missed) / 2 * (np.sqrt(spread ** 2 * b + b * b) - b) + missed * b).sum()
    assert plan.cost <= nothing


HUBER = ("[](double r, double a) { double z = (r - a) / a; return a * (std::abs(z) <= 1 ? z * z / 2 : std::abs(z) - .5); }",
         "[](double r, double a) { double z = (r - a) / a; return z < -1 ? -1. : z > 1 ? 1. : z; }",
         "[](double r, double a) { double z = (r - a) / a; return std::abs(z) <= 1 ? 1 / a : 0.; }")


@pytest.mark.parametrize("hess", (True, False))
@pytest.mark.parametrize("penalty, times, ends", (((np.inf, 1.), .3, True), ((np.inf, .2), .3, True), ((1., 1.), 2.5, True),
                                                  ((np.inf, 1.), 2.5, False), ((np.inf, .2), 1.8, False)))
def test_custom_penalty_with_a_line_is_optimal_or_says_it_is_not(penalty, times, ends, hess):
    """A penalty that is a line past twice the mass of its point: there a price allows many masses.

    Where no point is on the line the plan is the optimal one. Where some are, the masses are no longer a
    function of the prices: the plan is called optimal only if it is, and stalled otherwise.
    """
    value, grad, curvature = HUBER
    x, y, a, b = problem(53, 5, 400, 2)
    a = times * b.sum() * a / a.sum()
    plan = deblais.solve(x, y, a, b, unbalanced=penalty, penalty=value, penalty_grad=grad, p=1, potentials=True,
                         **(dict(penalty_hess=curvature) if hess else {}))
    assert plan.status in ("optimal", "stalled")
    if ends:
        assert plan.status == "optimal"
    if plan.status != "optimal":
        return
    way = np.linalg.norm(x[:, None] - y[None], axis=-1)
    slack = way - plan.f[:, None] - plan.g[None]
    assert slack.min() >= -1e-11
    assert np.abs(slack[plan.source, plan.target]).max() <= 1e-11
    for held, masses, potential, weight in ((np.bincount(plan.source, weights=plan.mass, minlength=len(a)), a, plan.f, penalty[0]),
                                            (np.bincount(plan.target, weights=plan.mass, minlength=len(b)), b, plan.g, penalty[1])):
        if weight == np.inf:
            assert held == pytest.approx(masses, rel=1e-9)
            continue
        z = (held - masses) / masses
        inside = np.abs(z) < 1 - 1e-9
        assert np.abs(weight * z + potential)[inside & (held > 0)].max(initial=0) <= 1e-9
        assert np.all((weight * z + potential)[held == 0] >= -1e-9)
        assert np.abs(potential + weight)[z > 1 + 1e-9].max(initial=0) <= 1e-9  # on the line: the slope of the line
