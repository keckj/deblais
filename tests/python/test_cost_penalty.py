# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with a cost of one's own under the penalties other than the total variation.

The plan of a compiled formula, whose values no matrix holds, is held to the one of the dense matrix of the
same values: the same cost, and the same marginals on the sides whose penalty is strictly convex.
"""
import deblais
import numpy as np
import pytest

symox = pytest.importorskip("symox", minversion="0.1.2")


def problem(seed, n, m, dim=2, holes=False):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), 0.2 + rng.random((m, dim))
    a, b = (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m
    if holes:  # points without mass
        a[::3] = 0
        b[1::4] = 0
    return x, y, a, b


def manhattan(dim):
    u, v = deblais.symbols(dim)
    return sum(abs(u[k] - v[k]) for k in range(dim))


def held(plan, n, m):
    return (
        np.bincount(plan.source, weights=plan.mass, minlength=n),
        np.bincount(plan.target, weights=plan.mass, minlength=m),
    )


def same(plan, expected, x, y, chosen):
    assert plan.status == expected.status == "optimal"
    assert plan.cost == pytest.approx(expected.cost, rel=1e-9)
    n, m = len(x), len(y)
    sides = chosen if len(chosen) == 2 else chosen * 2
    for side, r, s in zip(sides, held(plan, n, m), held(expected, n, m)):
        if isinstance(side, (deblais.KL, deblais.L2, deblais.Fixed)):
            assert r == pytest.approx(s, abs=1e-9 * max(s.max(), 1e-300))


def burg():
    r, m = deblais.penalty_symbols()
    return r - m - m * symox.log(r / m)


CHOICES = {
    "KL": lambda: (deblais.KL(0.3),),
    "L2": lambda: (deblais.L2(0.3),),
    "light KL": lambda: (deblais.KL(0.02),),
    "KL, fixed targets": lambda: (deblais.KL(0.05), deblais.Fixed()),
    "fixed sources, L2": lambda: (deblais.Fixed(), deblais.L2(2.0)),
    "KL, L2": lambda: (deblais.KL(0.3), deblais.L2(0.2)),
    "TV, KL": lambda: (deblais.TV(0.3), deblais.KL(0.2)),
    "Burg": lambda: (deblais.Divergence(burg(), 0.1),),
}


@pytest.mark.parametrize("name", CHOICES)
@pytest.mark.parametrize("holes", (False, True))
def test_formula_is_the_matrix_of_its_values(name, holes):
    x, y, a, b = problem(7, 90, 70, holes=holes)
    C = abs(x[:, None] - y[None]).sum(-1)
    chosen = CHOICES[name]()
    expected = deblais.unbalanced.solve_matrix(C, a, b, *chosen)
    for threads in (1, 0):
        plan = deblais.unbalanced.solve(
            x, y, a, b, *chosen, cost=manhattan(2), options=deblais.Options(threads=threads)
        )
        same(plan, expected, x, y, chosen)


def test_lambda_and_large_dimensions():
    # A C++ lambda, and a dimension above deblais.max_dim, where the squared distance is compiled as well.
    x, y, a, b = problem(3, 60, 80, dim=3)
    C = abs(x[:, None] - y[None]).sum(-1)
    source = "[](auto u, auto v) { double s = 0; for (int k = 0; k < D; ++k) s += std::abs(u[k] - v[k]); return s; }"
    for chosen in ((deblais.KL(0.2),), (deblais.L2(1.0), deblais.KL(0.1))):
        expected = deblais.unbalanced.solve_matrix(C, a, b, *chosen)
        same(deblais.unbalanced.solve(x, y, a, b, *chosen, cost=source), expected, x, y, chosen)
    dim = deblais.max_dim + 1
    x, y, a, b = problem(5, 50, 40, dim=dim)
    C = ((x[:, None] - y[None]) ** 2).sum(-1)
    for chosen in ((deblais.KL(0.5),), (deblais.Fixed(), deblais.L2(3.0))):
        expected = deblais.unbalanced.solve_matrix(C, a, b, *chosen)
        same(deblais.unbalanced.solve(x, y, a, b, *chosen), expected, x, y, chosen)


def test_formula_refusals():
    x, y, a, b = problem(9, 20, 30)
    u, v = deblais.symbols(2)
    for chosen in ((deblais.KL(1.0),), (deblais.Divergence(burg(), 1.0),)):
        with pytest.raises(ValueError, match="nonnegative"):
            deblais.unbalanced.solve(x, y, a, b, *chosen, cost=u[0] - v[0])
    with pytest.raises(ValueError, match="finite"):
        deblais.unbalanced.solve(x, y, a, b, deblais.L2(1.0), cost=symox.log(abs(u[0] - v[0]) - 2))


@pytest.mark.parametrize("kind", ("KL", "L2"))
def test_formula_gradients(kind):
    # The squared distance written as a formula has the derivatives of the geometric solve.
    torch = pytest.importorskip("torch")
    x0, y0, a0, b0 = problem(13, 30, 25)
    penalty = {"KL": deblais.KL, "L2": deblais.L2}[kind]
    u, v = deblais.symbols(2)
    grads = []
    for cost in (None, (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2):
        values = [torch.tensor(t, requires_grad=True) for t in (x0, y0, a0, b0)]
        weight = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        x, y, a, b = values
        plan = deblais.unbalanced.solve(x, y, a, b, penalty(weight), cost=cost)
        plan.cost.backward()
        grads.append([t.grad.numpy() for t in values] + [weight.grad.item(), plan.cost.item()])
    for geometric, formula in zip(*grads):
        assert formula == pytest.approx(geometric, rel=1e-7, abs=1e-12)


def gaps(dim):
    u, v = deblais.symbols(dim)
    return u, v, [u[k] - v[k] for k in range(dim)]


def proven(dim):
    """Costs that the analysis proves to grow with each |x_k - y_k|, and their values."""
    u, v, d = gaps(dim)
    return {
        "distance": (symox.sqrt(d[0] ** 2 + d[1] ** 2), lambda D: np.sqrt((D**2).sum(-1))),
        "Minkowski 1/2": (
            (symox.sqrt(abs(d[0])) + symox.sqrt(abs(d[1]))) ** 2,
            lambda D: np.sqrt(np.abs(D)).sum(-1) ** 2,
        ),
        "truncated": (symox.Min(d[0] ** 2 + d[1] ** 2, 0.3), lambda D: np.minimum((D**2).sum(-1), 0.3)),
        "logarithmic": (symox.log(1 + 10 * (d[0] ** 2 + d[1] ** 2)), lambda D: np.log(1 + 10 * (D**2).sum(-1))),
        "Chebyshev": (symox.Max(abs(d[0]), abs(d[1])), lambda D: np.abs(D).max(-1)),
        "weighted": (3 * d[0] ** 2 + 0.2 * abs(d[1]), lambda D: 3 * D[..., 0] ** 2 + 0.2 * np.abs(D[..., 1])),
        "expanded": (u[0] ** 2 - 2 * u[0] * v[0] + v[0] ** 2 + d[1] ** 2, lambda D: (D**2).sum(-1)),
    }


@pytest.mark.parametrize("name", list(proven(2)))
@pytest.mark.parametrize("holes", (False, True))
def test_monotone_formula_is_the_matrix_of_its_values(name, holes):
    # Priced by boxes of targets: the plan of the dense matrix of its values, and of the same
    # formula priced pair by pair (a C++ lambda is not read).
    cost, values = proven(2)[name]
    assert deblais.analyze_cost(cost, 2).search == "boxes"
    x, y, a, b = problem(17, 300, 250, holes=holes)
    C = values(x[:, None] - y[None])
    for chosen in ((deblais.KL(0.3),), (deblais.L2(0.5), deblais.KL(0.05)), (deblais.Divergence(burg(), 0.1),)):
        expected = deblais.unbalanced.solve_matrix(C, a, b, *chosen)
        for threads in (1, 0):
            plan = deblais.unbalanced.solve(x, y, a, b, *chosen, cost=cost, options=deblais.Options(threads=threads))
            same(plan, expected, x, y, chosen)


@pytest.mark.parametrize("name", list(proven(2)) + ["elliptic"])
@pytest.mark.parametrize("holes", (False, True))
def test_formula_in_every_transport(name, holes):
    # Balanced, partial and under the total variation, a monotone formula is priced by boxes too,
    # and starts from the clouds when it is |S (x - y)|^p: the plan of the dense matrix of its
    # values, its arcs and potentials in the order of the points given.
    u, v, d = gaps(2)
    forms = dict(proven(2))
    forms["elliptic"] = (symox.sqrt(d[0] ** 2 + 4 * d[1] ** 2), lambda D: np.sqrt(D[..., 0] ** 2 + 4 * D[..., 1] ** 2))
    cost, values = forms[name]
    x, y, a, b = problem(31, 300, 250, holes=holes)
    C = values(x[:, None] - y[None])
    even = b * (a.sum() / b.sum())
    mass = 0.6 * min(a.sum(), b.sum())
    cases = {
        "balanced": (lambda **k: deblais.solve(x, y, a, even, **k), lambda: deblais.solve_matrix(C, a, even), ()),
        "partial": (
            lambda **k: deblais.solve(x, y, a, b, mass=mass, **k),
            lambda: deblais.solve_matrix(C, a, b, mass=mass),
            (),
        ),
        "TV": (
            lambda **k: deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.4), **k),
            lambda: deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(0.4)),
            (deblais.TV(0.4),),
        ),
        "TV of two weights": (
            lambda **k: deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.4), deblais.TV(0.1), **k),
            lambda: deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(0.4), deblais.TV(0.1)),
            (deblais.TV(0.4), deblais.TV(0.1)),
        ),
    }
    for kind, (formula, matrix, chosen) in cases.items():
        expected = matrix()
        for threads in (1, 0):
            plan = formula(cost=cost, options=deblais.Options(threads=threads))
            same(plan, expected, x, y, chosen)
            order = np.lexsort((plan.target, plan.source))
            assert (order == np.arange(len(order))).all(), kind
            if kind in ("balanced", "partial"):
                paid = (plan.mass * C[plan.source, plan.target]).sum()
                assert paid == pytest.approx(plan.cost, rel=1e-9), kind
            if kind == "balanced":
                f, g = plan.potential_source, plan.potential_target
                assert (f[:, None] + g[None] - C).max() <= 1e-9, kind
                tight = f[plan.source] + g[plan.target] - C[plan.source, plan.target]
                assert np.abs(tight).max() <= 1e-9, kind
            if kind == "partial":
                assert plan.mass.sum() == pytest.approx(mass, rel=1e-12), kind


@pytest.mark.parametrize("name", ("logarithmic", "Chebyshev"))
def test_formula_from_its_coarse_problems(name):
    # Past FORMULA_COARSE_MIN points a side, a formula without a stated form starts from its plan
    # between clusters of points: the start changes, the plan is that of the dense matrix.
    cost, values = proven(2)[name]
    x, y, a, b = problem(37, 2600, 2300, holes=True)
    C = values(x[:, None] - y[None])
    even = b * (a.sum() / b.sum())
    mass = 0.6 * min(a.sum(), b.sum())
    cases = {
        "balanced": (lambda **k: deblais.solve(x, y, a, even, **k), lambda: deblais.solve_matrix(C, a, even), ()),
        "uniform": (lambda **k: deblais.solve(x, x[::-1] + 0.1, **k), None, ()),
        "partial": (
            lambda **k: deblais.solve(x, y, a, b, mass=mass, **k),
            lambda: deblais.solve_matrix(C, a, b, mass=mass),
            (),
        ),
        "TV": (
            lambda **k: deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.4), **k),
            lambda: deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(0.4)),
            (deblais.TV(0.4),),
        ),
    }
    for kind, (formula, matrix, chosen) in cases.items():
        plan = formula(cost=cost)
        if matrix is None:
            # Uniform masses on both sides, against the matrix of the same points.
            z = x[::-1] + 0.1
            expected = deblais.solve_matrix(values(x[:, None] - z[None]))
            same(plan, expected, x, z, chosen)
            continue
        same(plan, matrix(), x, y, chosen)
        if kind == "balanced":
            f, g = plan.potential_source, plan.potential_target
            assert (f[:, None] + g[None] - C).max() <= 1e-9, kind
        if kind == "partial":
            assert plan.mass.sum() == pytest.approx(mass, rel=1e-12), kind


@pytest.mark.parametrize("by", ("formula", "matrix"))
def test_sided_total_variation_below_the_rounding(by):
    # A penalty per side lowers the costs of the dearer side by an offset, rounded down: here the two
    # arcs from -2 fall on the same double, 1 - 2^-53, although their costs minus their offsets differ
    # by 2^-56. A plan proved optimal is the exact optimum, 2 + 2^-56; the other one is not proved.
    from fractions import Fraction

    n = 1025  # past FORMULA_COARSE_MIN: the formula starts from its coarse problems
    x = np.zeros((n, 1))
    x[0, 0] = -2.0
    a = np.zeros(n)
    a[0] = 1.0
    y = np.array([[2.0**-56], [2.0**-55]])
    b = np.ones(2)
    u, v = deblais.symbols(1)
    sides = (deblais.TV(1.0), deblais.TV(2.0))
    if by == "formula":
        plan = deblais.unbalanced.solve(x, y, a, b, *sides, cost=symox.Min(1, abs(u[0] - v[0])))
    else:
        plan = deblais.unbalanced.solve_matrix(np.minimum(1, np.abs(x - y[:, 0])), a, b, *sides)

    def cost(i, j):
        return min(Fraction(1), abs(Fraction(x[i, 0]) - Fraction(y[j, 0])))

    sent, received = held(plan, n, 2)
    total = sum(Fraction(m) * cost(i, j) for i, j, m in zip(plan.source, plan.target, plan.mass))
    total += sum(abs(Fraction(a[i]) - Fraction(sent[i])) for i in range(n))
    total += 2 * sum(abs(Fraction(b[j]) - Fraction(received[j])) for j in range(2))
    assert plan.status in ("optimal", "stalled")
    if plan.status == "optimal":
        assert total == 2 + Fraction(1, 2**56)


@pytest.mark.parametrize("supply", (0.0, 1.0))
def test_sided_total_variation_creates_below_the_rounded_gap(supply):
    # The difference of the penalties, 1 - 3 2^-55, is no double: rounded to nearest it is the cost
    # itself, 1 - 2^-53, and the target then paid its penalty, 1, for each unit it lacks. Created
    # at the source and sent, a unit costs 3 2^-55 + 1 - 2^-53 = 1 - 2^-55: less.
    from fractions import Fraction

    low, cost = 3 * 2.0**-55, 1 - 2.0**-53
    plan = deblais.unbalanced.solve_matrix(
        np.array([[cost]]), np.array([supply]), np.array([2.0]), deblais.TV(low), deblais.TV(1.0)
    )
    sent, received = held(plan, 1, 1)
    total = sum(Fraction(m) * Fraction(cost) for m in plan.mass)
    total += Fraction(low) * abs(Fraction(supply) - Fraction(sent[0])) + abs(2 - Fraction(received[0]))
    assert plan.status == "optimal"
    assert total == Fraction(supply) * Fraction(cost) + (2 - Fraction(supply)) * (Fraction(cost) + Fraction(low))


def test_boxes_and_pairs_agree():
    x, y, a, b = problem(21, 400, 500)
    cost = manhattan(2)
    source = "[](auto u, auto v) { return std::abs(u[0] - v[0]) + std::abs(u[1] - v[1]); }"
    for chosen in ((deblais.KL(0.02),), (deblais.L2(2.0),), (deblais.Fixed(), deblais.KL(0.3))):
        by_boxes = deblais.unbalanced.solve(x, y, a, b, *chosen, cost=cost)
        same(deblais.unbalanced.solve(x, y, a, b, *chosen, cost=source), by_boxes, x, y, chosen)


def test_analysis_report():
    u, v, d = gaps(2)
    for name, (cost, _) in proven(2).items():
        found = deblais.analyze_cost(cost, 2)
        assert found.gaps_only and found.monotone and found.search == "boxes", name
        assert found.blocked_by is None and "boxes of targets" in str(found), name
    # Not proven, each for its reason; the solves are exact all the same.
    refused = {
        "signed": (d[0] + abs(d[1]), True, "sign"),
        "falling": (symox.exp(-(d[0] ** 2)), True, "falls"),
        "points": (u[0] * v[1] + d[0] ** 2, False, "depends on the points"),
    }
    for name, (cost, gaps_only, why) in refused.items():
        found = deblais.analyze_cost(cost, 2)
        assert found.gaps_only == gaps_only and not found.monotone and found.search == "pairs", name
        assert why in found.reason and "every pair" in str(found), name
    found = deblais.analyze_cost(symox.log(abs(d[0]) - 0.5), 2)  # log of a number that may be negative
    assert not found.monotone and found.blocked_by is not None and str(found.blocked_by) in str(found)
    assert deblais.analyze_cost((d[0] ** 2 + d[1] ** 2) ** 2, 2).profile is not None
    with pytest.raises(ValueError, match="C\\+\\+ lambda is not read"):
        deblais.analyze_cost("[](auto u, auto v) { return 0.0; }", 2)
    with pytest.raises(ValueError, match="dim"):
        deblais.analyze_cost(d[0] ** 2, 0)
    with pytest.raises(ValueError, match="unexpected cost symbol"):
        deblais.analyze_cost(abs(d[1]), 1)


def test_native_forms():
    # |S (x - y)|^p, S diagonal, is recognized, a positive factor folded into S; other costs are not.
    u, v, d = gaps(2)
    forms = {
        "squared": (d[0] ** 2 + d[1] ** 2, (2, (1, 1))),
        "elliptic": (symox.sqrt(d[0] ** 2 + 4 * d[1] ** 2), (1, (1, 2))),
        "cubed": (3 * (d[0] ** 2 + d[1] ** 2) ** 1.5, (3, (3 ** (1 / 3),) * 2)),
        "one axis": (5 * d[0] ** 2, (2, (5**0.5, 0))),
        "absolute": (3 * abs(d[1]), (1, (0, 3))),
        "expanded": (u[0] ** 2 - 2 * u[0] * v[0] + v[0] ** 2 + d[1] ** 2, (2, (1, 1))),
    }
    for name, (cost, (p, scale)) in forms.items():
        found = deblais.analyze_cost(cost, 2)
        assert found.native is not None, name
        assert found.native[0] == pytest.approx(p) and found.native[1] == pytest.approx(scale), name
        assert "every solve starts from the plan of the clouds" in str(found), name
    for cost in (abs(d[0]) + abs(d[1]), d[0] ** 2 + d[1] ** 2 + 1, symox.log(1 + d[0] ** 2 + d[1] ** 2)):
        assert deblais.analyze_cost(cost, 2).native is None, cost
    # Started from the clouds, priced as the formula: the plan of the clouds themselves.
    x, y, a, b = problem(29, 2500, 2200)
    for chosen in ((deblais.KL(0.3),), (deblais.L2(50.0),)):
        expected = deblais.unbalanced.solve(x, y, a, b, *chosen)
        plan = deblais.unbalanced.solve(x, y, a, b, *chosen, cost=forms["squared"][0])
        assert plan.cost == pytest.approx(expected.cost, rel=1e-9)
