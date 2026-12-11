# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unbalanced transport with a penalty that has a law of terms.

The law is the marginal that the penalty asks for at a price, as a sum of polynomials times
exponentials. Read from a symbolic penalty or given by hand, it changes the time of a solve and
never its plan: every plan is compared with the one of the penalty alone. The engine takes the
laws and the interface does not: a `deblais.Divergence` has none, and the tests set them on it.
"""
import signal
import time

import deblais
import numpy as np
import pytest
from deblais import _jit
from penalties import sides as penalties

symox = pytest.importorskip("symox", minversion="0.1.2")


def sides(weight, function="TV", *, law=None, **derivatives):
    """The penalties of the two sides with their law: by default the one read from a symbolic expression."""
    return penalties(weight, function, law=law, **derivatives)


def divergence(function, weight, law=None):
    """The divergence of one side with its law."""
    return sides(weight, function, law=law)[0]


def power(k):
    """The divergence whose marginal at the price q is a (1 - q / k)^k; k = 1 is the one of Pearson."""

    def build(s, r, a):
        k_ = s.Integer(k)
        return a * k_**2 / (k_ + 1) * (r / a) ** ((k_ + 1) / k_) - k_ * r + a * k_ / (k_ + 1)

    return build


# Each divergence: its expression, then its law by hand, None when it has none.
DIVERGENCES = {
    "KL": (lambda s, r, a: r * s.log(r / a) - r + a, {-1.0: [lambda a: a]}),
    "half KL": (lambda s, r, a: (r * s.log(r / a) - r + a) / 2, {-2.0: [lambda a: a]}),
    "L2": (lambda s, r, a: (r - a) ** 2 / 2, {0.0: [lambda a: a, -1.0]}),
    "Pearson": (power(1), {0.0: [lambda a: a, lambda a: -a]}),
    "power 2": (power(2), {0.0: [lambda a: a, lambda a: -a, lambda a: a / 4]}),
    "power 3": (power(3), {0.0: [lambda a: a, lambda a: -a, lambda a: a / 3, lambda a: -a / 27]}),
    "Hellinger": (lambda s, r, a: (s.sqrt(r) - s.sqrt(a)) ** 2, None),
    "KL + L2": (lambda s, r, a: r * s.log(r / a) - r + a + (r - a) ** 2 / 2, None),
}
WITH_A_LAW = tuple(name for name, (_, law) in DIVERGENCES.items() if law is not None)
CXX = {
    "KL": (
        "[](double r, double a) { return r > 0 ? r * std::log(r / a) - r + a : a; }",
        "[](double r, double a) { return std::log(r / a); }",
    ),
    "L2": ("[](double r, double a) { return (r - a) * (r - a) / 2; }", "[](double r, double a) { return r - a; }"),
    "Pearson": (
        "[](double r, double a) { return (r - a) * (r - a) / (2 * a); }",
        "[](double r, double a) { return (r - a) / a; }",
    ),
}


def expression(name):
    return DIVERGENCES[name][0](symox, *deblais.penalty_symbols())


def problem(seed, n, m, dim=2, moved=0.0):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


def same(plan, expected):
    assert plan.status == expected.status == "optimal"
    assert plan.cost == pytest.approx(expected.cost, rel=1e-10)
    assert plan.transported_mass == pytest.approx(expected.transported_mass, rel=1e-9)


@pytest.mark.parametrize("name", DIVERGENCES)
def test_law_read_from_the_expression(name):
    """The law of a symbolic penalty is the one written by hand, and nothing where there is none."""
    masses = np.array([0.4, 1.7, 3.0])
    law = _jit._symbolic_law(expression(name))
    by_hand = DIVERGENCES[name][1]
    if by_hand is None:
        # No law of terms: at most a marginal that is an inverse power of the price, which
        # penalty_law="exponentials" alone follows from near.
        if name == "Hellinger":
            assert isinstance(law, _jit._InversePower) and (law.power, law.scale) == (2, 1.0)
            assert _jit._penalty_laws(expression(name), None) == (None, None)  # on request only
            assert all(
                isinstance(side, _jit._InversePower) for side in _jit._penalty_laws(expression(name), "exponentials")
            )
        else:
            assert law is None
        return
    rates, degrees, coefficients, approximate = _jit._law_values(law, masses)
    assert not approximate  # the law of the divergence itself, not one that follows it from near
    expected = _jit._law_values(_jit._given_law(by_hand), masses)
    assert list(rates) == list(expected[0]) and list(degrees) == list(expected[1])
    np.testing.assert_allclose(coefficients, expected[2], rtol=1e-13)


def test_law_of_points_without_mass():
    law = _jit._law_values(_jit._given_law({-1.0: [lambda a: a], 0.0: [1.0, lambda a: -a]}), np.array([0.0, 2.0]))
    np.testing.assert_array_equal(law[2], [[0, 0, 0], [2, 1, -2]])


@pytest.mark.parametrize("name", WITH_A_LAW)
@pytest.mark.parametrize("penalty", (2e-3, 0.05, 1.0, (0.3, 0.02), (0.2, np.inf), (np.inf, 0.05)))
def test_plan_of_the_law_is_the_plan_of_the_penalty(name, penalty):
    x, y, a, b = problem(3, 700, 640, moved=0.2)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, expression(name)))
    without = deblais.unbalanced.solve(x, y, a, b, *sides(penalty, expression(name), law=False))
    same(plan, without)
    assert plan.stats["penalty_law"] and not without.stats["penalty_law"]
    assert plan.stats["local_problems"] == 1


@pytest.mark.parametrize("kind", ("KL", "L2"))
@pytest.mark.parametrize("dim", (1, 2, 3))
def test_law_against_the_penalties_of_the_library(kind, dim):
    x, y, a, b = problem(5, 3000, 3300, dim, moved=0.1)
    known = deblais.unbalanced.solve(x, y, a, b, *sides((0.08, 0.03), kind))
    plan = deblais.unbalanced.solve(x, y, a, b, divergence(expression(kind), 0.08), divergence(expression(kind), 0.03))
    same(plan, known)
    assert plan.stats["penalty_law"]


@pytest.mark.parametrize(
    "names",
    (
        ("KL", "L2"),
        ("L2", "KL"),
        ("Pearson", "KL"),
        ("power 3", "power 2"),
        ("KL", "Hellinger"),
        ("Hellinger", "power 2"),
    ),
)
def test_a_law_on_each_side(names):
    """Each side follows its own law; a side without one leaves the solve to the penalties alone."""
    x, y, a, b = problem(8, 900, 1000, moved=0.15)
    functions = tuple(expression(name) for name in names)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides((0.05, 0.09), functions))
    same(plan, deblais.unbalanced.solve(x, y, a, b, *sides((0.05, 0.09), functions, law=False)))
    assert plan.stats["penalty_law"] == all(DIVERGENCES[name][1] is not None for name in names)


@pytest.mark.parametrize("name", CXX)
def test_law_given_by_hand(name):
    """A C++ lambda has no law of its own: the one given by hand is followed."""
    x, y, a, b = problem(13, 800, 760, moved=0.2)
    value, grad = CXX[name]
    alone = deblais.unbalanced.solve(x, y, a, b, *sides(0.06, value, grad=grad))
    assert not alone.stats["penalty_law"]
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.06, value, grad=grad, law=DIVERGENCES[name][1]))
    same(plan, alone)
    assert plan.stats["penalty_law"]
    # Arrays over the points in place of functions of the masses, one law for each side.
    if name == "KL":
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.06, value, grad=grad, law=({-1.0: [a]}, {-1.0: [b]})))
        same(plan, alone)
        assert plan.stats["penalty_law"]


@pytest.mark.parametrize(
    "wrong",
    (
        {0.0: [lambda a: a, -1.0]},  # the law of the quadratic divergence
        ({-1.0: [lambda a: 3 * a]}, {-1.0: [lambda a: a]}),  # three times the masses of a side
        {1.0: [lambda a: a]},  # a mass that grows with the price
        {-1.0: [lambda a: a], 0.0: [lambda a: a, -1.0]},
        ({-1.0: [lambda a: a]}, False),
    ),
)  # one side only
def test_a_wrong_law_costs_time_only(wrong):
    x, y, a, b = problem(17, 600, 650, moved=0.2)
    expected = deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.04, False))
    plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.04, expression("KL"), law=wrong))
    same(plan, expected)
    assert not plan.stats["penalty_law"]


def test_law_of_other_masses_with_the_same_potentials():
    """Three times the masses of the two sides: the divergence of Kullback-Leibler has the same potentials."""
    x, y, a, b = problem(17, 600, 650, moved=0.2)
    expected = deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.04, False))
    plan = deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.04, {-1.0: [lambda a: 3 * a]}))
    same(plan, expected)
    assert plan.stats["penalty_law"]


def test_law_with_points_without_mass():
    x, y, a, b = problem(19, 500, 540)
    a[::7] = 0
    b[::5] *= 1e-6
    for name in ("KL", "Pearson", "power 3"):
        plan = deblais.unbalanced.solve(
            x, y, a, b, divergence(expression(name), 0.1), divergence(expression(name), 0.2)
        )
        same(
            plan,
            deblais.unbalanced.solve(
                x,
                y,
                a,
                b,
                divergence(expression(name), 0.1, False),
                divergence(expression(name), 0.2, False),
            ),
        )


INVERSE_POWERS = {
    "Burg": lambda s, r, a: r - a - a * s.log(r / a),  # a / (1 + q)
    "Hellinger": lambda s, r, a: 2 * (s.sqrt(r) - s.sqrt(a)) ** 2,  # a / (1 + q / 2)^2
    "half Hellinger": lambda s, r, a: (s.sqrt(r) - s.sqrt(a)) ** 2,  # a / (1 + q)^2
}


@pytest.mark.parametrize("name", INVERSE_POWERS)
@pytest.mark.parametrize("moved", (0.0, 0.2))
def test_four_exponentials_on_request_only(name, moved):
    """A marginal that is an inverse power is no sum of terms: four exponentials follow it from near.

    They are read from the expression, and taken on request only: the plan is the same with them,
    without them and by default, and by default they are not taken.
    """
    penalty = INVERSE_POWERS[name](symox, *deblais.penalty_symbols())
    read = _jit._symbolic_law(penalty)
    assert isinstance(read, _jit._InversePower)
    assert _jit._penalty_laws(penalty, None) == (None, None)
    assert _jit._penalty_laws(penalty, False) == (None, None)
    assert all(isinstance(law, _jit._InversePower) for law in _jit._penalty_laws(penalty, "exponentials"))
    x, y, a, b = problem(41, 260, 300, moved=moved)
    expected = deblais.unbalanced.solve(x, y, a, b, *sides(0.07, penalty, law=False))
    for law in (None, "exponentials"):
        plan = deblais.unbalanced.solve(x, y, a, b, *sides(0.07, penalty, law=law))
        same(plan, expected)
        assert not plan.stats["penalty_law"]  # the function ends the solve, not the exponentials


def test_four_exponentials_leave_the_other_laws():
    """With "exponentials" a law that is exact is still read, and a penalty without one still has none."""
    for name in ("KL", "power 2"):
        assert _jit._penalty_laws(expression(name), "exponentials") == _jit._penalty_laws(expression(name), None)
    assert _jit._penalty_laws(expression("KL + L2"), "exponentials") == (None, None)
    x, y, a, b = problem(43, 120, 150)
    expected = deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.05, False))
    plan = deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.05, "exponentials"))
    same(plan, expected)
    assert plan.stats["penalty_law"]
    mixed = (expression("KL"), INVERSE_POWERS["Burg"](symox, *deblais.penalty_symbols()))
    same(
        deblais.unbalanced.solve(x, y, a, b, *sides(0.05, mixed, law="exponentials")),
        deblais.unbalanced.solve(x, y, a, b, *sides(0.05, mixed, law=False)),
    )


def test_exponentials_by_hand_marked_approximate():
    """The key "approximate" marks a law by hand that follows the one of the penalty from near only."""
    masses = np.array([0.4, 1.7, 3.0])
    exact, near = _jit._given_law({-1.0: [lambda a: a]}), _jit._given_law({-1.0: [lambda a: a], "approximate": True})
    assert exact[:2] == near[:2] and not exact[3] and near[3]
    assert not _jit._law_values(exact, masses)[3] and _jit._law_values(near, masses)[3]
    assert not _jit._given_law({-1.0: [lambda a: a], "approximate": False})[3]
    for wrong in ({"approximate": True}, {-1.0: [1.0], "near": True}):
        with pytest.raises(ValueError):
            _jit._given_law(wrong)
    # The four exponentials of the library, written by hand, are the law that "exponentials" takes.
    burg = INVERSE_POWERS["Burg"](symox, *deblais.penalty_symbols())
    rates, degrees, coefficients, approximate = _jit._law_values(_jit._penalty_laws(burg, "exponentials")[0], masses)
    by_hand = {rate: [coefficients[:, k]] for k, rate in enumerate(rates)}
    again = _jit._law_values(_jit._given_law({**by_hand, "approximate": True}), masses)
    assert approximate and again[3] and list(again[0]) == list(rates) and list(again[1]) == list(degrees)
    np.testing.assert_array_equal(again[2], coefficients)


@pytest.mark.parametrize("name, power, scale", (("Burg", 1, 1.0), ("Hellinger", 2, 0.5), ("half Hellinger", 2, 1.0)))
@pytest.mark.parametrize("moved", (0.0, 0.2))
@pytest.mark.parametrize("count", (4, 8))
def test_exponentials_by_hand_start_the_tangent_problems(name, power, scale, moved, count):
    """An inverse power as a quadrature of its Laplace integral: a sum of exponentials given by hand.

    1 / (1 + k q)^s is the integral of t^(s - 1) exp(-t) exp(-t k q) / Gamma(s): the nodes and
    the weights of Gauss-Laguerre give its rates and its coefficients. Marked approximate, the law
    starts the tangent problems; taken for the law of the penalty, it is refused, unless the
    prices are so small that it cannot be told from it, and the solve starts over. The plan is
    the one of the penalty in both cases. Eight exponentials a side fill the sums of the simplex,
    and may follow the penalty so well that its function accepts their plan.
    """
    terms = np.arange(count)
    off = np.sqrt(terms[1:] * (terms[1:] + power - 1))
    nodes, vectors = np.linalg.eigh(np.diag(2.0 * terms + power) + np.diag(off, 1) + np.diag(off, -1))
    weights = vectors[0] ** 2
    prices = np.linspace(-0.3, 0.5, 9)
    np.testing.assert_allclose(np.exp(-np.outer(prices, nodes)) @ weights, (1 + prices) ** -power, rtol=5e-3)
    law = {-scale * node: [lambda a, weight=weight: weight * a] for node, weight in zip(nodes, weights)}
    penalty = INVERSE_POWERS[name](symox, *deblais.penalty_symbols())
    x, y, a, b = problem(47, 900, 1000, moved=moved)
    expected = deblais.unbalanced.solve(x, y, a, b, *sides(0.07, penalty, law=False))
    near = deblais.unbalanced.solve(x, y, a, b, *sides(0.07, penalty, law={**law, "approximate": True}))
    unmarked = deblais.unbalanced.solve(x, y, a, b, *sides(0.07, penalty, law=law))
    same(near, expected)
    same(unmarked, expected)
    if count == 4:
        assert not near.stats["penalty_law"]  # the function ends the solve, not the exponentials
    if count == 4 and not unmarked.stats["penalty_law"]:
        assert near.stats["pivots"] < unmarked.stats["pivots"]  # the refused law is one solve lost


def test_law_rejected():
    x, y, a, b = problem(23, 40, 50)
    for penalty in (deblais.TV, deblais.KL, deblais.L2):  # no penalty of the interface takes a law
        with pytest.raises(TypeError):
            penalty(0.5, law={-1.0: [1.0]})
    with pytest.raises(TypeError, match="no argument 'law'"):
        deblais.Divergence(expression("KL"), 0.5, law={-1.0: [1.0]})
    for law in (
        {},
        "exp(-q)",
        {-1.0: []},
        {-1.0: [1.0] * 12},
        {np.inf: [1.0]},
        {float(k): [1.0] for k in range(9)},
        {"approximate": True},
        {-1.0: [1.0], "exact": True},
    ):
        with pytest.raises(ValueError):
            deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.5, law))
    with pytest.raises(ValueError):  # coefficients of another number of points
        deblais.unbalanced.solve(x, y, a, b, divergence(expression("KL"), 0.5, {-1.0: [np.ones(7)]}))


def test_law_of_a_high_power_is_not_searched():
    """A power divergence close to Kullback-Leibler: its law has a degree far beyond the solver, and is not expanded."""
    r, a = deblais.penalty_symbols()
    q = symox.Symbol("q", positive=True)
    power = a * ((r / a) ** q - q * (r / a - 1) - 1) / (q * (q - 1))
    rates, degrees, _ = _jit._symbolic_law(power.subs(q, symox.Rational(11, 10)))
    assert (rates, degrees) == ([0.0], [10])
    for close in (symox.Rational(12, 11), symox.Rational(1000001, 1000000)):
        assert _jit._symbolic_law(power.subs(q, close)) is None


def test_law_search_leaves_an_exponential_of_the_marginal():
    """The inverse of such a slope has a logarithm of the price: no law, and no search that may not end."""
    r, a = deblais.penalty_symbols()
    sigma = 0.35 * symox.sqrt(a / 300)
    penalty = 0.55 * sigma * symox.log(1 + symox.exp((r - a) / sigma)) - 0.5 * (r - a)
    start = time.perf_counter()
    assert _jit._symbolic_law(penalty) is None
    assert time.perf_counter() - start < 5


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="no alarm on this system")
def test_law_search_gives_up(monkeypatch):
    """A search that lasts ends as a penalty without a law, and leaves the alarm of the process as it was."""

    def endless(penalty):
        while True:
            time.sleep(0.01)

    r, a = deblais.penalty_symbols()
    monkeypatch.setattr(_jit, "_law_of_terms", endless)
    monkeypatch.setattr(_jit, "_LAW_SECONDS", 0.2)
    monkeypatch.setattr(_jit, "_LAWS", {})
    before = signal.getsignal(signal.SIGALRM)
    start = time.perf_counter()
    assert _jit._symbolic_law(a * (r / a - 1) ** 2) is None
    assert time.perf_counter() - start < 3
    assert signal.getsignal(signal.SIGALRM) == before
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_law_search_is_remembered(monkeypatch):
    """The search of a law costs more than many a solve: an expression is searched once, with a law or without."""
    searches = []
    search = _jit._law_of_terms

    def counted(penalty):
        searches.append(penalty)
        return search(penalty)

    r, a = deblais.penalty_symbols()
    monkeypatch.setattr(_jit, "_law_of_terms", counted)
    monkeypatch.setattr(_jit, "_LAWS", {})
    for penalty, has in ((a * (r / a - 1) ** 2, True), (symox.sqrt(a**2 + (r - a) ** 2) + (r - a) / 2, False)):
        first = _jit._symbolic_law(penalty)
        again = _jit._symbolic_law(symox.sympify(str(penalty), locals={"r": r, "a": a}))
        assert (first is not None) == has and again is first
    assert len(searches) == 2


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="no alarm on this system")
def test_time_limit_keeps_the_alarm_of_the_caller():
    """An alarm set before the block rings when it would have: after the block, or in it, which then ends."""
    rung = []
    before = signal.signal(signal.SIGALRM, lambda *_: rung.append(time.monotonic()))
    try:
        signal.setitimer(signal.ITIMER_REAL, 5.0)
        with _jit._time_limit(1.0):
            time.sleep(0.3)
        assert 3.5 < signal.getitimer(signal.ITIMER_REAL)[0] < 4.75
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            with _jit._time_limit(5.0):
                time.sleep(2)
        time.sleep(0.1)
        assert len(rung) == 1 and time.monotonic() - start < 1
        assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
