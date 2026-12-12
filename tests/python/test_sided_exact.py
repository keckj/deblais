# SPDX-License-Identifier: MIT OR Apache-2.0
"""Total variation with a weight per side, against its optimum in exact rationals.

The costs sit one bit away from the difference of the two weights, where a rounded offset could
merge two costs and prove a worse plan optimal. A plan reported optimal must cost exactly the
optimum; a plan the solver cannot finish must say so.
"""

from fractions import Fraction

import numpy as np
import pytest

import deblais


def exact_optimum(C, a, b, ls, lt):
    """The optimal cost as a minimum-cost flow, by shortest paths in exact rationals."""
    n, m = C.shape
    S, Z, T = n + m, n + m + 1, n + m + 2
    arcs = []  # [tail, head, capacity (None: infinite), cost], each followed by its reverse

    def add(u, v, cap, cost):
        arcs.append([u, v, cap, cost])
        arcs.append([v, u, 0, -cost])

    A, B = sum(a), sum(b)
    for i in range(n):
        add(S, i, a[i], Fraction(0))
        add(i, Z, None, Fraction(ls))  # destroying a unit of the source
        add(Z, i, None, Fraction(ls))  # creating one
    for j in range(m):
        add(n + j, T, b[j], Fraction(0))
        add(Z, n + j, None, Fraction(lt))
        add(n + j, Z, None, Fraction(lt))
    for i in range(n):
        for j in range(m):
            add(i, n + j, None, Fraction(float(C[i, j])))
    add(S, Z, B, Fraction(0))
    add(Z, T, A, Fraction(0))
    need, total = A + B, Fraction(0)
    while need > 0:
        dist, prev = [None] * (n + m + 3), [None] * (n + m + 3)
        dist[S] = Fraction(0)
        for _ in range(n + m + 3):
            changed = False
            for k, (u, v, cap, c) in enumerate(arcs):
                if dist[u] is None or (cap is not None and cap <= 0):
                    continue
                if dist[v] is None or dist[u] + c < dist[v]:
                    dist[v], prev[v], changed = dist[u] + c, k, True
            if not changed:
                break
        path, v, push = [], T, need
        while v != S:
            k = prev[v]
            path.append(k)
            if arcs[k][2] is not None:
                push = min(push, arcs[k][2])
            v = arcs[k][0]
        for k in path:
            if arcs[k][2] is not None:
                arcs[k][2] -= push
            if arcs[k ^ 1][2] is not None:
                arcs[k ^ 1][2] += push
            total += push * arcs[k][3]
        need -= push
    return total


def plan_cost(C, a, b, ls, lt, plan):
    n, m = C.shape
    r, c, total = [Fraction(0)] * n, [Fraction(0)] * m, Fraction(0)
    for s, t, w in zip(plan.source, plan.target, plan.mass):
        w = Fraction(float(w))
        r[s] += w
        c[t] += w
        total += Fraction(float(C[s, t])) * w
    return (
        total
        + Fraction(ls) * sum(abs(r[i] - a[i]) for i in range(n))
        + Fraction(lt) * sum(abs(c[j] - b[j]) for j in range(m))
    )


def solve(C, a, b, ls, lt):
    C = np.array(C, dtype=float)
    return C, deblais.unbalanced.solve_matrix(C, np.array(a, float), np.array(b, float), deblais.TV(ls), deblais.TV(lt))


@pytest.mark.parametrize(
    "C, a, b, ls, lt",
    [
        ([[1.0 - 2**-53]], [0], [2], 3 * 2**-55, 1.0),
        (
            [[1.1000000000000003, 0.9000000000000002, 0.9000000000000002], [2.8, 2.0, 0.9000000000000001]],
            [1, 0],
            [1, 1, 1],
            0.1,
            1.0000000000000002,
        ),
        ([[1.0, 1.0, 1.0], [0.9999999999999998, 1.0, 1.0]], [1, 2], [0, 0, 2], 1.0, 8.326672684688675e-18),
        ([[3.0, 3.0, 1.0], [2.0, 3.0, 4.0], [8.326672684688674e-17, 1.0, 3.0]], [2, 2, 0], [0, 2, 1], 0.3, 0.7),
        (
            [[1.3000000000000003, 0.7000000000000002], [1.3000000000000003, 1.77], [3.93, 0.7000000000000002]],
            [0, 2, 0],
            [1, 2],
            0.3,
            1.0000000000000002,
        ),
        ([[1.3666666666666667], [3.1], [0.033333333333333326]], [2, 1, 1], [2], 0.6666666666666666, 0.7),
    ],
)
def test_costs_one_bit_from_the_gap(C, a, b, ls, lt):
    C, plan = solve(C, a, b, ls, lt)
    assert plan.status == "optimal"
    assert plan_cost(C, a, b, ls, lt, plan) == exact_optimum(C, a, b, ls, lt)


def test_random_costs_near_the_gap():
    rng = np.random.default_rng(2)
    statuses, worse = {}, []
    for _ in range(400):
        n, m = rng.integers(1, 4, 2)
        scale = rng.choice([1.0, 2.0**-50, 0.1])
        C = np.round(rng.random((n, m)) * 4, rng.integers(0, 3)) * scale + rng.choice([0, 2**-53, 3 * 2**-55], (n, m))
        a, b = [int(v) for v in rng.integers(0, 3, n)], [int(v) for v in rng.integers(0, 3, m)]
        ls, lt = (
            float(rng.choice([0.1, 0.3, 1.0, 3 * 2**-55, 0.7, 1 + 2**-52, 2.0 / 3]) * rng.choice([1.0, scale]))
            for _ in range(2)
        )
        if ls == lt:
            continue
        if rng.random() < 0.6:
            gap = abs(lt - ls)
            near = [np.nextafter(gap, 0), gap, np.nextafter(gap, 9), np.nextafter(np.nextafter(gap, 0), 0)]
            C = np.where(rng.random((n, m)) < 0.7, rng.choice(near + [2 * min(ls, lt) + gap], (n, m)), C)
        C, plan = solve(C, a, b, ls, lt)
        statuses[plan.status] = statuses.get(plan.status, 0) + 1
        if plan.status == "optimal" and plan_cost(C, a, b, ls, lt, plan) != exact_optimum(C, a, b, ls, lt):
            worse.append((C.tolist(), a, b, ls, lt))
    assert not worse
    assert set(statuses) <= {"optimal", "stalled"}
    assert statuses.get("stalled", 0) <= 0.02 * sum(statuses.values())
