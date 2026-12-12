# SPDX-License-Identifier: MIT OR Apache-2.0
"""A plan to start from: ``start=`` of `deblais.unbalanced.solve`, ``solve_grid`` and ``solve_matrix``.

The plan that a solve gives from the arcs of another one is the plan it gives alone: the start
changes the time of a solve, never its plan.
"""
import deblais
import numpy as np
import pytest


def problem(seed, n, m, dim=2, moved=0.2):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + moved
    return x, y, (0.2 + rng.random(n)) / n, 1.3 * (0.2 + rng.random(m)) / m


def same(plan, expected, rel=1e-9):
    assert plan.status == expected.status == "optimal"
    assert float(plan.cost) == pytest.approx(float(expected.cost), rel=rel)
    assert float(plan.transported_mass) == pytest.approx(float(expected.transported_mass), rel=rel)


PENALTIES = {
    "KL": lambda w: (deblais.KL(w), None),
    "L2": lambda w: (deblais.L2(w), None),
    "KLMixture": lambda w: (deblais.KLMixture(w, shares=(0.9, 0.1), rates=(1, 10)), None),
    "KL, fixed targets": lambda w: (deblais.KL(w), deblais.Fixed()),
    "KLMixture and KL": lambda w: (deblais.KLMixture(w, shares=(0.5, 0.5), rates=(1, 3)), deblais.KL(2 * w)),
}


@pytest.mark.parametrize("name", PENALTIES)
@pytest.mark.parametrize("weight", (0.02, 0.3))
@pytest.mark.parametrize("dim", (1, 2, 3))
def test_start_from_another_weight(name, weight, dim):
    x, y, a, b = problem(3, 400, 300, dim)
    before = deblais.unbalanced.solve(x, y, a, b, *PENALTIES[name](weight))
    alone = deblais.unbalanced.solve(x, y, a, b, *PENALTIES[name](1.1 * weight))
    same(deblais.unbalanced.solve(x, y, a, b, *PENALTIES[name](1.1 * weight), start=before), alone)
    same(deblais.unbalanced.solve(x, y, a, b, *PENALTIES[name](weight), start=alone), before)


def test_start_from_moved_masses_and_points():
    x, y, a, b = problem(5, 500, 450)
    rng = np.random.default_rng(6)
    penalty = deblais.KLMixture(0.1, shares=(0.9, 0.1), rates=(1, 10))
    before = deblais.unbalanced.solve(x, y, a, b, penalty)
    a2, x2 = a * rng.uniform(0.97, 1.03, a.shape), x + 0.002 * rng.standard_normal(x.shape)
    same(deblais.unbalanced.solve(x2, y, a2, b, penalty, start=before), deblais.unbalanced.solve(x2, y, a2, b, penalty))


def test_start_on_a_grid_and_a_matrix():
    rng = np.random.default_rng(8)
    image_a, image_b = rng.random((20, 24)), rng.random((22, 20))
    image_a[image_a < 0.3] = 0  # empty cells: their arcs are left out
    before = deblais.unbalanced.solve_grid(image_a, image_b, deblais.KL(2.0))
    same(
        deblais.unbalanced.solve_grid(image_a, image_b, deblais.KL(2.5), start=before),
        deblais.unbalanced.solve_grid(image_a, image_b, deblais.KL(2.5)),
    )
    x, y, a, b = problem(9, 80, 70)
    C = np.linalg.norm(x[:, None] - y[None], axis=2)
    before = deblais.unbalanced.solve_matrix(C, a, b, deblais.L2(0.5))
    same(
        deblais.unbalanced.solve_matrix(C, a, b, deblais.L2(0.6), start=before),
        deblais.unbalanced.solve_matrix(C, a, b, deblais.L2(0.6)),
    )


def test_start_from_a_plan_of_other_points():
    """Any arcs between points of the problem start it: a plan of a smaller problem, or one arc."""
    x, y, a, b = problem(10, 300, 260)
    alone = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.2))
    small = deblais.unbalanced.solve(x[:100], y[:90], a[:100], b[:90], deblais.KL(0.2))
    same(deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.2), start=small), alone)

    class Arcs:
        source, target = np.array([4]), np.array([7])

    same(deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.2), start=Arcs()), alone)


def test_start_with_torch():
    torch = pytest.importorskip("torch")
    x, y, a, b = (torch.tensor(v, requires_grad=True) for v in problem(12, 200, 180))
    before = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))
    alone = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.12))
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.12), start=before)
    same(plan, alone)
    (got,) = torch.autograd.grad(plan.cost, a)
    (want,) = torch.autograd.grad(alone.cost, a)
    assert torch.allclose(got, want, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    "start, error",
    [
        (np.zeros(3), TypeError),
        ("plan", TypeError),
        (type("Arcs", (), {"source": np.array([0, 1]), "target": np.array([0])})(), ValueError),
        (type("Arcs", (), {"source": np.array([0.5]), "target": np.array([0])})(), ValueError),
        (type("Arcs", (), {"source": np.array([-1]), "target": np.array([0])})(), ValueError),
        (type("Arcs", (), {"source": np.array([50]), "target": np.array([0])})(), ValueError),
        (type("Arcs", (), {"source": np.array([0]), "target": np.array([1 << 40])})(), ValueError),
    ],
)
def test_start_rejected(start, error):
    x, y, a, b = problem(13, 50, 40)
    with pytest.raises(error):
        deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), start=start)


def test_start_needs_a_penalty_other_than_the_total_variation():
    x, y, a, b = problem(14, 50, 40)
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))
    with pytest.raises(ValueError, match="total variation"):
        deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.1), start=plan)
    C = np.linalg.norm(x[:, None] - y[None], axis=2)
    with pytest.raises(ValueError, match="total variation"):
        deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(0.1), start=plan)
