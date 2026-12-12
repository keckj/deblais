# SPDX-License-Identifier: MIT OR Apache-2.0
"""Divergences given by their law: `deblais.KLMixture` and `deblais.ExpSumDivergence`.

The function that a law gives is checked against the closed forms it must give, and each plan
against the one of the same divergence given by its expression, without a law: the law changes
the time of a solve, never its plan.
"""
import deblais
import numpy as np
import pytest
from deblais import _core

symox = pytest.importorskip("symox", minversion="0.1.2")


def problem(seed, n, m, dim=2, moved=0.2):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


def same(plan, expected, rel=1e-10):
    assert plan.status == expected.status == "optimal"
    assert plan.cost == pytest.approx(expected.cost, rel=rel)
    assert plan.transported_mass == pytest.approx(expected.transported_mass, rel=rel)


def mixture_root(r, a):
    """The price z = e^{-q} where KLMixture(shares=(1, 1), rates=(1, 2)) holds r: r = a (z + z^2) / 2."""
    return 4 * (r / a) / (1 + np.sqrt(1 + 8 * r / a))


SHIFT = 0.3
# Each divergence: its law, its closed form in numpy (value, derivative in a), its expression.
CASES = {
    "KL": (
        lambda: deblais.KLMixture(1.0),
        lambda r, a: (np.where(r > 0, r * np.log(np.where(r > 0, r, 1) / a), 0) - r + a, 1 - r / a),
        lambda s, r, a: r * s.log(r / a) - r + a,
    ),
    "KL / 4": (
        lambda: deblais.KLMixture(1.0, rates=4),
        lambda r, a: ((np.where(r > 0, r * np.log(np.where(r > 0, r, 1) / a), 0) - r + a) / 4, (1 - r / a) / 4),
        lambda s, r, a: (r * s.log(r / a) - r + a) / 4,
    ),
    "L2": (
        lambda: deblais.ExpSumDivergence({0: [1]}, offset={0: [0, -1]}),
        lambda r, a: ((r - a) ** 2 / 2, a - r),
        lambda s, r, a: (r - a) ** 2 / 2,
    ),
    "shifted KL": (
        lambda: deblais.KLMixture(1.0, shift=SHIFT),
        lambda r, a: ((r + SHIFT) * np.log((r + SHIFT) / (a + SHIFT)) - r + a, 1 - (r + SHIFT) / (a + SHIFT)),
        lambda s, r, a: (r + SHIFT) * s.log((r + SHIFT) / (a + SHIFT)) - r + a,
    ),
    "mixture": (
        lambda: deblais.KLMixture(1.0, shares=(1, 1), rates=(1, 2)),
        lambda r, a: (
            np.where(r > 0, r * np.log(np.where(r > 0, mixture_root(r, a), 1)), 0)
            - a / 2 * (mixture_root(r, a) + mixture_root(r, a) ** 2 / 2)
            + 3 * a / 4,
            3 / 4 - (mixture_root(r, a) + mixture_root(r, a) ** 2 / 2) / 2,
        ),
        lambda s, r, a: (
            r * s.log(4 * (r / a) / (1 + s.sqrt(1 + 8 * r / a)))
            - a / 2 * (4 * (r / a) / (1 + s.sqrt(1 + 8 * r / a)) + 8 * (r / a) ** 2 / (1 + s.sqrt(1 + 8 * r / a)) ** 2)
            + 3 * a / 4
        ),
    ),
}


def expression(name, weight):
    """The divergence of the case as an expression, without a law: the reference of the plans."""
    divergence = deblais.Divergence(CASES[name][2](symox, *deblais.penalty_symbols()), weight)
    divergence._law = False
    return divergence


def law(name, weight):
    divergence = CASES[name][0]()
    divergence.weight = weight
    return divergence


@pytest.mark.parametrize("name", CASES)
def test_function_of_the_law_is_the_closed_form(name):
    rng = np.random.default_rng(1)
    a = rng.uniform(0.1, 2, 3000)
    r = rng.uniform(0, 3, a.size)
    r[::5], r[1::7] = a[::5], 0
    out = law(name, 1.0).function.address.values(r, a)
    value, slope_a = CASES[name][1](r, a)
    np.testing.assert_allclose(out[:, 0], value, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out[:, 3], slope_a, rtol=1e-9, atol=1e-12)
    positive = r > 0
    h = 1e-6
    up, down = law(name, 1.0).function.address.values(r + h, a), law(name, 1.0).function.address.values(r - h, a)
    inside = positive & (r > 2 * h)
    np.testing.assert_allclose(out[inside, 1], (up[inside, 0] - down[inside, 0]) / (2 * h), rtol=1e-5, atol=1e-6)


def test_function_at_zero():
    a = np.array([1.0, 2.0])
    kl = deblais.KLMixture(1.0).function.address.values(np.zeros(2), a)
    np.testing.assert_array_equal(kl[:, 0], a)
    assert np.all(kl[:, 1] == -np.inf)
    shifted = deblais.KLMixture(1.0, shift=SHIFT).function.address.values(np.zeros(2), a)
    np.testing.assert_allclose(shifted[:, 1], -np.log(1 + a / SHIFT), rtol=1e-14)
    # a (2 - e^q) holds 2a at most: what is above costs an infinite value.
    capped = _core.ExpSumDivergence([1.0, 0.0], [0, 0], [-1.0, 2.0], []).values(np.array([3.0]), np.array([1.0]))
    assert capped[0, 0] == np.inf


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("weight", (0.02, 0.3, (0.05, 0.2)))
def test_plan_of_the_law_is_the_plan_of_the_expression(name, weight):
    x, y, a, b = problem(3, 500, 460)
    weights = weight if isinstance(weight, tuple) else (weight, weight)
    plan = deblais.unbalanced.solve(x, y, a, b, law(name, weights[0]), law(name, weights[1]))
    same(plan, deblais.unbalanced.solve(x, y, a, b, expression(name, weights[0]), expression(name, weights[1])))
    assert plan.stats["penalty_law"]


@pytest.mark.parametrize("kind", ("KL", "L2"))
@pytest.mark.parametrize("dim", (1, 3))
def test_law_against_the_penalties_of_the_library(kind, dim):
    x, y, a, b = problem(5, 2000, 2300, dim, moved=0.1)
    known = deblais.unbalanced.solve(x, y, a, b, getattr(deblais, kind)(0.08), getattr(deblais, kind)(0.03))
    same(deblais.unbalanced.solve(x, y, a, b, law(kind, 0.08), law(kind, 0.03)), known)


def test_law_on_one_side():
    x, y, a, b = problem(7, 600, 650)
    mix = deblais.KLMixture(0.1, shares=(0.9, 0.1), rates=(1, 10))
    reference = expression("mixture", 0.1)
    for other in (deblais.KL(0.3), deblais.TV(0.2), deblais.Fixed()):
        plan = deblais.unbalanced.solve(x, y, a, b, law("mixture", 0.1), other)
        same(plan, deblais.unbalanced.solve(x, y, a, b, reference, other))
        plan = deblais.unbalanced.solve(x, y, a, b, other, law("mixture", 0.1))
        same(plan, deblais.unbalanced.solve(x, y, a, b, other, reference))
    assert deblais.unbalanced.solve(x, y, a, b, mix).status == "optimal"


def test_law_on_a_matrix_and_a_grid():
    x, y, a, b = problem(9, 300, 280)
    cost = ((x[:, None] - y[None]) ** 2).sum(-1)
    mix = law("mixture", 0.1)
    same(deblais.unbalanced.solve_matrix(cost, a, b, mix), deblais.unbalanced.solve(x, y, a, b, mix), rel=1e-9)
    rng = np.random.default_rng(2)
    u, v = rng.random((12, 14)) + 0.1, rng.random((12, 14)) + 0.1
    plan = deblais.unbalanced.solve_grid(u, v, mix)
    same(plan, deblais.unbalanced.solve_grid(u, v, expression("mixture", 0.1)))


def test_points_without_mass():
    x, y, a, b = problem(11, 400, 420)
    a[::7] = 0
    b[::5] *= 1e-6
    for name in ("mixture", "shifted KL", "L2"):
        same(
            deblais.unbalanced.solve(x, y, a, b, law(name, 0.05)),
            deblais.unbalanced.solve(x, y, a, b, expression(name, 0.05)),
        )


def test_gradients_of_masses_and_weights():
    torch = pytest.importorskip("torch")
    double = dict(dtype=torch.float64, requires_grad=True)
    x, y, a0, b0 = problem(4, 9, 7)
    a0, b0 = 9 * a0, 7 * b0
    a, b = torch.tensor(a0, **double), torch.tensor(b0, **double)
    weights = torch.tensor(0.7, **double), torch.tensor(0.4, **double)

    def sides(w):
        return deblais.KLMixture(w[0], shares=(0.6, 0.4), rates=(1, 3)), deblais.KLMixture(w[1], shift=0.2)

    deblais.unbalanced.solve(x, y, a, b, *sides(weights)).cost.backward()

    def priced(a_=a0, b_=b0, w=(0.7, 0.4)):
        return deblais.unbalanced.solve(x, y, a_, b_, *sides(w)).cost

    eps = 1e-6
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


def test_mixture_normalizes_and_merges():
    a = np.array([0.5, 1.5])
    r = np.array([0.2, 2.0])
    once = deblais.KLMixture(1.0, shares=(2, 6), rates=(1, 1)).function.address.values(r, a)
    np.testing.assert_allclose(once, deblais.KLMixture(1.0).function.address.values(r, a), rtol=1e-14)
    assert repr(deblais.KLMixture(0.1, shares=(0.5, 0.5), rates=(1, 2))).startswith("KLMixture(")


@pytest.mark.parametrize(
    "arguments",
    (
        dict(shares=(1, 1), rates=(1,)),
        dict(shares=(-1,), rates=(1,)),
        dict(shares=(1,), rates=(0,)),
        dict(shares=(1,), rates=(np.inf,)),
        dict(shift=-0.1),
        dict(shares=(1,) * 8, rates=tuple(range(1, 9)), shift=0.1),
        dict(shares=(1,) * 9, rates=tuple(range(1, 10))),
    ),
)
def test_mixture_rejected(arguments):
    with pytest.raises(ValueError):
        deblais.KLMixture(0.1, **arguments)


@pytest.mark.parametrize(
    "arguments",
    (
        dict(law={-1: [2]}),  # S(0) = 2
        dict(law={1: [1]}),  # a marginal that grows with the price
        dict(law={-1: [1]}, offset={0: [1]}),  # F(0) = 1
        dict(law={-1: [1] + [0] * 11}),  # degree 11
        dict(law={-1: [np.nan]}),
        dict(law={float(-k): [1 / 9] for k in range(1, 10)}),  # nine rates
    ),
)
def test_law_rejected(arguments):
    with pytest.raises(ValueError):
        deblais.ExpSumDivergence(**arguments)
