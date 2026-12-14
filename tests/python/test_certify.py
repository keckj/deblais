# SPDX-License-Identifier: MIT OR Apache-2.0
"""The certificate of a plan, from the plan and the problem alone: every penalty, partial and balanced plans."""
from types import SimpleNamespace

import deblais
import numpy as np
import pytest


def problem(seed, n=60, m=50, dim=2):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim))
    a, b = rng.random(n), rng.random(m)
    a[3] = 0.0
    b[5] = 0.0
    return x, y, a, b


def copy(plan, **changes):
    """The fields that certify reads, some of them changed."""
    fields = dict(
        source=np.array(plan.source),
        target=np.array(plan.target),
        mass=np.array(plan.mass, dtype=float),
        cost=float(plan.cost),
        potential_source=np.array(plan.potential_source, dtype=float),
        potential_target=np.array(plan.potential_target, dtype=float),
        potential_mass=plan.potential_mass,
    )
    fields.update(changes)
    return SimpleNamespace(**fields)


SIDES = (
    (deblais.KL(0.5), None),
    (deblais.TV(0.3), None),
    (deblais.L2(2.0), None),
    (deblais.KL(0.2), deblais.Fixed()),
    (deblais.Fixed(), deblais.TV(0.4)),
    (deblais.L2(2.0), deblais.KL(1.0)),
    (deblais.KLMixture(0.5, shares=(0.6, 0.4), rates=(1, 5)), None),
)


@pytest.mark.parametrize("sides", SIDES, ids=lambda s: repr(s))
def test_certify_the_plans_of_the_solver(sides):
    x, y, a, b = problem(1)
    plan = deblais.unbalanced.solve(x, y, a, b, *sides)
    c = deblais.unbalanced.certify(plan, x, y, a, b, *sides)
    assert c.optimal(), c
    assert not c.conditional
    assert c.transport_gap >= 0
    assert c.dual <= c.primal * (1 + 1e-12)
    # Lowered potentials give a loose bound; a spoiled flow is never certified.
    low = deblais.unbalanced.certify(copy(plan, potential_target=plan.potential_target - 0.05), x, y, a, b, *sides)
    assert not low.optimal() and low.gap > 1e-4
    mass = np.array(plan.mass, dtype=float)
    mass[0] *= 1.5
    assert not deblais.unbalanced.certify(copy(plan, mass=mass), x, y, a, b, *sides).optimal()
    assert not deblais.unbalanced.certify(plan, x, y, a, b, *sides, all_pairs=False).optimal()


def test_certify_a_divergence_of_the_user():
    symox = pytest.importorskip("symox", minversion="0.1.2")
    r, a_ = symox.Symbol("r", positive=True), symox.Symbol("a", positive=True)
    side = deblais.Divergence(r * symox.log(r / a_) - r + a_, 0.3)
    x, y, a, b = problem(2)
    plan = deblais.unbalanced.solve(x, y, a, b, side)
    c = deblais.unbalanced.certify(plan, x, y, a, b, side)
    assert c.optimal(), c
    assert c.conditional  # the minimum is bracketed through the function given


def test_certify_a_crossed_plan_under_fixed_targets():
    """Two crossed arcs 26 % above the optimum, under a weight that makes the potentials large."""
    t, d = 400 * 2.0**-17, 49 * 2.0**-17
    x = np.column_stack(([0, d, 41000], np.zeros((3, 2))))
    y = np.column_stack(([-t, t + d, 41000], np.zeros((3, 2))))
    a = b = np.ones(3)
    sides = (deblais.KLMixture(3e9, shares=(0.75, 0.25), rates=(1, 10)), deblais.Fixed())
    plan = deblais.unbalanced.solve(x, y, a, b, *sides)
    assert deblais.unbalanced.certify(plan, x, y, a, b, *sides).optimal()
    crossed = SimpleNamespace(
        source=np.array([0, 1, 2]),
        target=np.array([1, 0, 2]),
        mass=np.ones(3),
        cost=2 * (t + d) ** 2,
        potential_source=np.zeros(3),
        potential_target=np.array([(t + d) ** 2, (t + d) ** 2, 0.0]),
        potential_mass=None,
    )
    c = deblais.unbalanced.certify(crossed, x, y, a, b, *sides)
    assert not c.optimal() and c.gap > 0.2


@pytest.mark.parametrize("share", (0.1, 0.5, 0.95))
def test_certify_partial_plans(share):
    x, y, a, b = problem(3)
    mass = share * min(a.sum(), b.sum())
    plan = deblais.solve(x, y, a, b, mass=mass)
    c = deblais.certify(plan, x, y, a, b, mass=mass)
    assert c.optimal(), c
    assert not deblais.certify(plan, x, y, a, b, mass=mass * 1.01).optimal()


def test_certify_balanced_plans():
    x, y, a, b = problem(4)
    a, b = a / a.sum(), b / b.sum()
    plan = deblais.solve(x, y, a, b)
    c = deblais.certify(plan, x, y, a, b)
    assert c.optimal(), c
    assert isinstance(c, deblais.Certificate)
    plan1 = deblais.solve(x, y, a, b, p=1)
    assert deblais.certify(plan1, x, y, a, b, p=1).optimal()
    mass = np.array(plan.mass, dtype=float)
    mass[0] *= 1.5
    assert not deblais.certify(copy(plan, mass=mass), x, y, a, b).optimal()


def test_certify_refuses_a_penalty_in_place_of_masses():
    x, y, a, b = problem(5)
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(1.0))
    with pytest.raises(TypeError):
        deblais.unbalanced.certify(plan, x, y, deblais.KL(1.0))
    with pytest.raises(TypeError):
        deblais.certify(plan, x, y, deblais.KL(1.0))
