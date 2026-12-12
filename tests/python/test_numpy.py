# SPDX-License-Identifier: MIT OR Apache-2.0
"""NumPy interface, checked against the solvers of SciPy."""

import os

import deblais
import numpy as np
import pytest
from calls import keywords, solve_compiled

scipy_optimize = pytest.importorskip("scipy.optimize")


def costs(x, y, p=2):
    x, y = np.atleast_2d(x.T).T, np.atleast_2d(y.T).T
    sq = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    return sq if p == 2 else sq ** (p / 2)


def reference(x, y, a, b, p=2):
    """Optimal cost by the linear programming solver of SciPy."""
    n, m = len(a), len(b)
    C = costs(x, y, p)
    rows = np.kron(np.eye(n), np.ones((1, m)))
    cols = np.kron(np.ones((1, n)), np.eye(m))
    r = scipy_optimize.linprog(
        C.ravel(), A_eq=np.vstack([rows, cols])[:-1], b_eq=np.concatenate([a, b])[:-1], bounds=(0, None), method="highs"
    )
    assert r.status == 0
    return r.fun


def check(plan, x, y, a, b, tol=1e-9):
    """Optimality certificate: marginals, duality gap and dual feasibility."""
    C = costs(x, y, plan.p)
    P = plan.dense()
    assert np.abs(P.sum(1) - a).max() <= tol * a.sum()
    assert np.abs(P.sum(0) - b).max() <= tol * a.sum()
    assert (plan.mass > 0).all()
    assert plan.cost == pytest.approx((P * C).sum(), rel=1e-12, abs=1e-15)
    assert plan.cost == pytest.approx(a @ plan.f + b @ plan.g, rel=1e-9, abs=1e-12)
    assert (plan.f[:, None] + plan.g[None, :] - C).max() <= tol * max(C.max(), 1e-300)


@pytest.mark.parametrize("dim", range(1, deblais.max_dim + 1))
@pytest.mark.parametrize("method", ["auto", "simplex", "multiscale", "decomposition"])
def test_matches_linear_programming(dim, method):
    rng = np.random.default_rng(dim)
    n, m = 60, 45
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.3
    a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
    a, b = a / a.sum(), b / b.sum()
    plan = deblais.solve(x, y, a, b, options=deblais.Options(method=method))
    assert plan.status == "optimal" and plan.shape == (n, m) and len(plan) <= n + m - 1
    assert plan.method == ({1: "line"}.get(dim, "simplex") if method == "auto" else method)
    check(plan, x, y, a, b)
    assert plan.cost == pytest.approx(reference(x, y, a, b), rel=1e-8)


@pytest.mark.parametrize("p", [0.5, 1, 1.5, 3])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("method", ["auto", "line", "simplex", "multiscale", "decomposition"])
def test_other_costs(p, dim, method):
    if method == "line" and (dim != 1 or p < 1):
        with pytest.raises(ValueError):
            deblais.solve(np.zeros((3, dim)), np.ones((3, dim)), p=p, options=deblais.Options(method=method))
        return
    rng = np.random.default_rng(dim)
    n, m = 60, 45
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 2  # apart: the clouds cannot be centred separately
    a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
    a, b = a / a.sum(), b / b.sum()
    plan = deblais.solve(x, y, a, b, p=p, options=deblais.Options(method=method, min_size=20))
    assert plan.status == "optimal" and plan.p == p
    check(plan, x, y, a, b)
    assert plan.cost == pytest.approx(reference(x, y, a, b, p), rel=1e-8)


def test_other_costs_options():
    rng = np.random.default_rng(5)
    x, y = rng.random((300, 2)), rng.random((300, 2))
    t = deblais.tune(x, y, p=1, max_seconds=2)
    assert t.plan.p == 1
    assert deblais.solve(x, y, p=1, options=t).cost == pytest.approx(t.plan.cost, rel=1e-12)
    with pytest.raises(TypeError):  # the squared distance only
        deblais.wasserstein2(x, y, p=1)
    assert deblais.recipe(1, 100, 100).method == "line"
    assert deblais.recipe(1, 100, 100, p=0.5).method == "simplex"
    for p in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            deblais.solve(x, y, p=p)


@pytest.mark.parametrize("dim", [1, 2, 3, 5])
@pytest.mark.parametrize("n", [1, 2, 300, 2600])
def test_assignment(dim, n):
    rng = np.random.default_rng(10 * dim + n)
    x, y = rng.random((n, dim)), rng.random((n, dim))
    plan = deblais.solve(x, y)
    rows, cols = scipy_optimize.linear_sum_assignment(costs(x, y))
    assert plan.cost == pytest.approx(costs(x, y)[rows, cols].mean(), rel=1e-11)
    assert plan.stats["integer_flows"]
    sigma = plan.assignment()
    assert sorted(sigma) == list(range(n))
    np.testing.assert_allclose(plan.map(), y[sigma], atol=1e-13)
    np.testing.assert_allclose(plan.mass, 1 / n, rtol=1e-13)


@pytest.mark.parametrize("dim,n,m", [(2, 2500, 2300), (3, 2100, 2600), (6, 2200, 2200)])
def test_large_certified(dim, n, m):
    rng = np.random.default_rng(n)
    x, y = rng.normal(size=(n, dim)), rng.normal(size=(m, dim)) * 0.5 + 1
    a, b = rng.random(n) + 0.01, rng.random(m) + 0.01
    a, b = a / a.sum(), b / b.sum()
    plan = deblais.solve(x, y, a, b)
    # clouds that fill dimension 6 go to the plain simplex (AutoThresholds::spread_dimension)
    assert plan.method == ("simplex" if dim == 6 else "decomposition")
    check(plan, x, y, a, b)
    assert deblais.solve(x, y, a, b, options=deblais.Options(method="simplex", threads=1)).cost == pytest.approx(
        plan.cost, rel=1e-10
    )


def test_integer_masses_give_integer_flows():
    rng = np.random.default_rng(0)
    x, y = rng.random((80, 2)), rng.random((50, 2))
    a = rng.integers(1, 6, 80).astype(float)
    b = rng.integers(1, 6, 50).astype(float)
    b[0] += a.sum() - b.sum() if a.sum() > b.sum() else 0
    a[0] += b.sum() - a.sum()
    plan = deblais.solve(x, y, a, b)
    assert plan.stats["integer_flows"]
    assert (plan.mass == np.round(plan.mass)).all()
    check(plan, x, y, a, b)
    real = deblais.solve(x, y, a, b, options=deblais.Options(flows="real"))
    assert not real.stats["integer_flows"] and real.cost == pytest.approx(plan.cost, rel=1e-11)


def test_input_forms():
    rng = np.random.default_rng(1)
    x, y = rng.random((40, 3)), rng.random((30, 3))
    cost = deblais.solve(x, y).cost
    assert deblais.wasserstein2(x, y) == cost
    assert deblais.solve(x.tolist(), y.tolist()).cost == cost
    assert deblais.solve(np.asfortranarray(x), y[::-1][::-1]).cost == cost
    big = np.zeros((80, 6))
    big[::2, ::2] = x
    assert deblais.solve(big[::2, ::2], y).cost == cost  # strided view
    assert deblais.solve(x.astype(np.float32), y.astype(np.float32)).cost == pytest.approx(cost, rel=1e-5)
    # one dimension: (n,) and (n, 1) are the same problem, sorted or not
    u, v = rng.random(50), rng.random(70)
    line = deblais.solve(u, v)
    assert line.method == "line" and line.cost == deblais.solve(u[:, None], v[:, None]).cost
    assert line.cost == pytest.approx(reference(u, v, np.full(50, 1 / 50), np.full(70, 1 / 70)), rel=1e-9)
    assert deblais.solve(u, v, options=deblais.Options(potentials=False)).f is None


def test_zero_masses_and_rescaling():
    rng = np.random.default_rng(2)
    x, y = rng.random((50, 2)), rng.random((40, 2))
    a, b = rng.random(50), rng.random(40)
    a[::5] = 0
    b[1::7] = 0
    b *= a.sum() / b.sum()
    plan = deblais.solve(x, y, a, b)
    check(plan, x, y, a, b)
    assert (a[plan.source] > 0).all() and (b[plan.target] > 0).all()
    assert np.isnan(plan.map()[::5]).all() and np.isfinite(plan.map()[1::5]).all()
    # other units: the cost is linear in the total mass
    assert deblais.solve(x, y, 3 * a, 3 * b).cost == pytest.approx(3 * plan.cost, rel=1e-11)


@pytest.mark.parametrize("a,b", [([1, 0], [0.5, 0.5]), ([0.5, 0.5], [1, 0])])
def test_assignment_rejects_repeated_indices(a, b):
    plan = deblais.solve([0, 1], [0, 1], a, b)
    assert len(plan) == 2  # one marginal splits despite the apparent number of arcs
    with pytest.raises(ValueError, match="not an assignment"):
        plan.assignment()


def test_plan_views():
    rng = np.random.default_rng(3)
    x, y = rng.random((30, 2)), rng.random((20, 2))
    plan = deblais.solve(x, y)
    P = plan.dense()
    assert P.shape == (30, 20) and P.sum() == pytest.approx(1)
    np.testing.assert_array_equal(plan.sparse().toarray(), P)
    np.testing.assert_allclose(plan.map(), 30 * P @ y, atol=1e-13)
    labels = rng.random(20)
    np.testing.assert_allclose(plan.map(labels), 30 * P @ labels, atol=1e-13)
    assert plan.source.dtype == np.int64 and (np.diff(plan.source) >= 0).all()
    assert "Plan(cost=" in repr(plan)
    with pytest.raises(ValueError, match="not an assignment"):
        plan.assignment()


def test_automatic_mode():
    assert deblais.recipe(1, 10**7, 10**7).method == "line"
    assert deblais.recipe(2, 400, 400).method == "simplex"
    assert deblais.recipe(3, 1000, 1000).method == "simplex"
    assert deblais.recipe(2, 1000, 1000) == deblais.Options(method="decomposition", sweeps=2, cell=384, min_size=100)
    assert deblais.recipe(3, 10**6, 10**6) == deblais.Options(method="decomposition", sweeps=2, cell=512, min_size=3000)


def test_tune():
    rng = np.random.default_rng(6)
    x, y = rng.random((2500, 2)), rng.normal(0.5, 0.15, (2000, 2))
    a, b = rng.random(2500), rng.random(2000)
    a, b = a / a.sum(), b / b.sum()
    t = deblais.tune(x, y, a, b, max_seconds=20)
    assert isinstance(t, deblais.Tuning) and isinstance(t.options, deblais.Options)
    assert t.seconds > 0 and t.seconds_automatic > 0
    assert t.options.method in ("simplex", "multiscale", "decomposition") and len(t.trials) >= 4
    assert all(isinstance(options, deblais.Options) and seconds > 0 for options, seconds in t.trials)
    ref = deblais.solve(x, y, a, b)
    assert t.plan.cost == pytest.approx(ref.cost, rel=1e-11)
    check(t.plan, x, y, a, b)
    # The solves that follow take the Tuning itself, or its options.
    assert deblais.solve(x, y, a, b, options=t).cost == pytest.approx(ref.cost, rel=1e-11)
    assert deblais.solve(x, y, a, b, options=t.options).cost == pytest.approx(ref.cost, rel=1e-11)
    assert (
        deblais.tune(x, y, a, b, max_seconds=5, options=deblais.Options(method="multiscale")).options.method
        == "multiscale"
    )
    with pytest.raises(TypeError, match="sweep"):
        deblais.tune(x, y, sweep=2)
    with pytest.raises(TypeError, match="sweep"):
        deblais.tune(x, y, options=dict(sweep=2))


def test_auction_race():
    rng = np.random.default_rng(27)
    n = 600
    x, y = rng.random((n + 1, 2)), rng.random((n, 2))
    a, b = np.full(n + 1, 1 / n), np.full(n, 1 / n)
    a[10] = 0
    plan = deblais.solve(x, y, a, b, options=deblais.Options(race_auction=True, threads=3))
    assert plan.status == "optimal"
    check(plan, x, y, a, b)
    budget = min(3, int(os.getenv("OMP_THREAD_LIMIT", "3")))
    if not deblais.openmp_info()["enabled"] or budget < 2:
        assert plan.stats["auction_won"] is None
    elif os.getenv("OMP_DYNAMIC", "FALSE").upper() == "FALSE" and int(os.getenv("OMP_MAX_ACTIVE_LEVELS", "1")) >= 1:
        assert isinstance(plan.stats["auction_won"], bool)
        assert plan.stats["threads"] == budget
    for options in ({"threads": 1}, {"auction": False}, {"sweeps": 0}, {"race_auction": False}):
        solo = deblais.solve(x, y, a, b, options=deblais.Options(race_auction=True, threads=3).replace(**options))
        assert solo.stats["auction_won"] is None
        assert solo.cost == pytest.approx(plan.cost, rel=1e-11)
    b[0] *= 1.5
    b[1] *= 0.5
    weighted = deblais.solve(x, y, a, b, options=deblais.Options(race_auction=True, threads=3))
    assert weighted.stats["auction_won"] is None
    check(weighted, x, y, a, b)


def test_tune_preserves_auction_race():
    rng = np.random.default_rng(7)
    x, y = rng.random((600, 2)), rng.random((600, 2))
    tuned = deblais.tune(x, y, max_seconds=1e-6, options=deblais.Options(race_auction=True, threads=2))
    assert tuned.options.race_auction and tuned.options.threads == 2
    assert all(options.race_auction for options, seconds in tuned.trials)
    plan = deblais.solve(x, y, options=tuned)
    assert plan.cost == pytest.approx(tuned.plan.cost, rel=1e-11)


def test_threads():
    rng = np.random.default_rng(4)
    x, y = rng.random((3000, 2)), rng.random((3000, 2))
    one = deblais.solve(x, y, options=deblais.Options(threads=1))
    assert one.stats["threads"] == 1
    assert deblais.solve(x, y, options=deblais.Options(threads=2)).cost == pytest.approx(one.cost, rel=1e-12)
    info = deblais.openmp_info()
    assert info["threads"] >= 1 and set(info) == {"enabled", "threads", "runtime"}


@pytest.mark.parametrize(
    "call",
    [
        lambda x, y: deblais.solve(x, y[:, :2]),
        lambda x, y: deblais.solve(x[:0], y),
        lambda x, y: deblais.solve(x[None], y),
        lambda x, y: deblais.solve(np.zeros((4, deblais.max_dim + 1)), np.zeros((4, deblais.max_dim + 1)), p=1),
        lambda x, y: deblais.solve(x, y, np.ones(3)),
        lambda x, y: deblais.solve(x, y, -np.ones(len(x))),
        lambda x, y: deblais.solve(x, y, np.zeros(len(x))),
        lambda x, y: deblais.solve(x, y, np.ones(len(x)), 2 * np.ones(len(y)) * len(x) / len(y)),
        lambda x, y: deblais.solve(np.where(x > 0.5, np.nan, x), y),
        lambda x, y: deblais.solve(x, y, options=deblais.Options(method="sinkhorn")),
        lambda x, y: deblais.solve(x, y, options=deblais.Options(method="line")),
        lambda x, y: deblais.solve(x, y, options=deblais.Options(flows="exact")),
        lambda x, y: deblais.solve(
            x,
            y,
            np.linspace(0.3, 1.7, len(x)),
            np.full(len(y), len(x) / len(y)),
            options=deblais.Options(flows="integer"),
        ),
    ],
)
def test_invalid_inputs(call):
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="deblais"):
        call(rng.random((10, 3)), rng.random((8, 3)))


def test_orientation():
    rng = np.random.default_rng(5)
    x, y = rng.random((300, 2)), rng.normal(0.5, 0.05, (300, 2))
    given = deblais.solve(x, y, options=deblais.Options(orientation="as_given"))
    swapped = deblais.solve(x, y, options=deblais.Options(orientation="swapped"))
    assert not given.stats["swapped"] and swapped.stats["swapped"]
    assert swapped.cost == pytest.approx(given.cost, rel=1e-12)
    check(swapped, x, y, np.full(300, 1 / 300), np.full(300, 1 / 300))
    with pytest.raises(ValueError):
        deblais.solve(x, y, options=deblais.Options(orientation="sideways"))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_solve_grid(dim):
    rng = np.random.default_rng(6)
    sa, sb = (9, 7, 4)[:dim], (6, 8, 5)[:dim]
    a, b = rng.random(sa), rng.random(sb)
    a[a < 0.3] = 0  # empty cells: completed potentials
    b[b < 0.5] = 0
    b *= a.sum() / b.sum()
    sp, org = (0.5, 1.5, 1.0)[:dim], (-1.0, 2.0, 0.5)[:dim]
    plan = deblais.solve_grid(a, b, spacing=sp, origin=0.0, target_spacing=1.2, target_origin=org)
    x = np.stack(np.meshgrid(*[np.arange(n) * s for n, s in zip(sa, sp)], indexing="ij"), -1).reshape(-1, dim)
    y = np.stack(np.meshgrid(*[o + 1.2 * np.arange(n) for n, o in zip(sb, org)], indexing="ij"), -1).reshape(-1, dim)
    check(plan, x, y, a.ravel(), b.ravel())
    assert plan.shape == (a.size, b.size)
    assert plan.cost == pytest.approx(deblais.solve(x, y, a.ravel(), b.ravel()).cost, rel=1e-12)
    assert plan.potential_source.reshape(sa).shape == sa


@pytest.mark.parametrize("scale", [1.0, 2.0**52])
def test_solve_grid_affine_coordinates_round_once(scale):
    # The last source coordinate is -scale*2^-52. Rounding the product
    # first would place that cell at zero, coinciding with the only target.
    spacing = scale * np.nextafter(1.0, 2.0)
    origin = -float(3 * spacing)
    residual = -(scale * 2.0**-52)
    source = np.zeros((2, 4))
    source[1, 3] = 1.0
    target = np.zeros((3, 1))
    target[1, 0] = 1.0
    source_options = dict(spacing=(0.25, spacing), origin=(0.5, origin))
    target_options = dict(target_spacing=(0.5, 1.0), target_origin=(0.25, 0.0))
    for reverse in (False, True):
        if reverse:
            plan = deblais.solve_grid(
                target,
                source,
                spacing=(0.5, 1.0),
                origin=(0.25, 0.0),
                target_spacing=(0.25, spacing),
                target_origin=(0.5, origin),
            )
            assert plan.source.tolist() == [1] and plan.target.tolist() == [7]
            assert plan.map()[1].tolist() == [0.75, residual]
        else:
            plan = deblais.solve_grid(source, target, **source_options, **target_options)
            assert plan.source.tolist() == [7] and plan.target.tolist() == [1]
            assert plan.map()[7].tolist() == [0.75, 0.0]
        assert plan.status == "optimal" and plan.cost == residual**2


def test_solve_grid_intermediate_overflow():
    step = 2.0**1023
    plan = deblais.solve_grid([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], spacing=step, origin=-step, p=0.5)
    assert plan.cost == 0.0 and plan.map()[:, 0].tolist() == [-step, 0.0, step]
    for options in (dict(origin=step), dict(origin=-step, target_origin=step)):
        with pytest.raises(ValueError, match="coordinate.*range"):
            deblais.solve_grid([1.0, 1.0], [1.0, 1.0], spacing=step, **options)


def test_solve_grid_shapes_before_materializing_either_cloud(monkeypatch):
    virtual = np.broadcast_to(np.float64(1), (2**16, 2**13))
    normal = np.ones((1, 1))

    def unexpected(*args):
        pytest.fail("grid axes constructed before validating both shapes")

    monkeypatch.setattr("deblais._api._grid_points", unexpected)
    for a, b in ((normal, virtual), (virtual, normal)):
        with pytest.raises(ValueError, match=r"2\^29"):
            deblais.solve_grid(a, b)

    empty = np.empty((1, 0))
    large = np.broadcast_to(np.float64(1), (12_000_000, 1))
    for a, b, side in ((large, empty, "b"), (empty, large, "a"), (empty, empty, "a")):
        with pytest.raises(ValueError, match=f"{side} must have at least one cell per axis"):
            deblais.solve_grid(a, b)


def test_solve_grid_parameters_before_materializing_either_cloud(monkeypatch):
    virtual = np.broadcast_to(np.float64(1), (12_000_000, 2))
    small = np.ones((1, 2))

    class WrongShape:
        shape = (12_000_000,)

        def __array__(self, *args, **kwargs):
            pytest.fail("incompatible axis parameter converted to an array")

    def unexpected(*args):
        pytest.fail("grid axis allocated before validating both grids")

    monkeypatch.setattr("deblais._api._core.grid_axis", unexpected)
    step = 2.0**1023
    for a, b, side, prefix in ((virtual, small, "b", "target_"), (small, virtual, "a", "")):
        for key in ("spacing", "origin"):
            for value in (
                WrongShape(),
                [WrongShape()],
                ((1.0, 2.0),),
                np.array(1.0 + 2.0j),
                np.array([1.0 + 2.0j]),
                np.array([np.complex128(1.0 + 2.0j)], dtype=object),
            ):
                with pytest.raises(ValueError, match=f"origin of {side} must be numbers"):
                    deblais.solve_grid(a, b, **{prefix + key: value})
        for key, value in (("spacing", [1.0, 0.0]), ("spacing", np.inf), ("origin", [0.0, np.nan])):
            with pytest.raises(ValueError, match=f"spacing of {side} must be positive"):
                deblais.solve_grid(a, b, **{prefix + key: value})
        with pytest.raises(ValueError, match="coordinate.*range"):
            deblais.solve_grid(a, b, **{prefix + "spacing": [1.0, step], prefix + "origin": [0.0, step]})


def test_solve_grid_rejects_complex_masses_before_allocating_axes(monkeypatch):
    virtual = np.broadcast_to(np.float64(1), (12_000_000, 1))
    invalid = [np.array([[1.0 + 2.0j]]), np.array([[np.complex128(1.0 + 2.0j)]], dtype=object)]

    def unexpected(*args):
        pytest.fail("grid axis allocated before checking both mass types")

    monkeypatch.setattr("deblais._api._core.grid_axis", unexpected)
    for bad in invalid:
        for a, b in ((bad, virtual), (virtual, bad)):
            with pytest.raises(ValueError, match="real.*complex"):
                deblais.solve_grid(a, b)


def test_solve_grid_strided_mass_views():
    source = np.zeros((3, 5))
    source[2, 4] = 3.0
    a = source[::-1, ::-2]  # 3 units in the cell (0, 0)
    b = source.T[::2]  # 3 units in the cell (2, 2)
    plan = deblais.solve_grid(a, b)
    assert plan.cost == 24.0 and plan.mass.tolist() == [3.0]
    assert plan.source.tolist() == [0] and plan.target.tolist() == [8]


def test_geometric_options_before_materializing_clouds_or_grids(monkeypatch):
    virtual = np.broadcast_to(np.float32(0), (12_000_000, 2))
    small = np.zeros((1, 2))

    def unexpected(*args):
        pytest.fail("grid or point data materialized before checking solver options")

    monkeypatch.setattr("deblais._api._grid_points", unexpected)
    monkeypatch.setattr("deblais._api._float_array", unexpected)
    invalid = [
        ({"p": np.array(2 + 0j)}, ValueError, "real numeric"),
        ({"p": np.nan}, ValueError, "positive and finite"),
        ({"p": 0.0}, ValueError, "positive and finite"),
        ({"mass_tolerance": -1.0}, ValueError, "mass_tolerance"),
        ({"mass_tolerance": np.inf}, ValueError, "mass_tolerance"),
        ({"unrecognized": True}, TypeError, "unrecognized"),
        ({"method": "direct"}, ValueError, "unknown method"),
        ({"flows": "approximate"}, ValueError, "unknown flows"),
        ({"orientation": "reverse"}, ValueError, "unknown orientation"),
        ({"method": "line"}, ValueError, "dimension 1"),
        ({"threads": 2**64}, TypeError, "threads"),
    ]
    for solve in (deblais.solve, deblais.solve_grid, deblais.tune):
        for options, error, message in invalid:
            with pytest.raises(error, match=message):
                solve(virtual, small, **keywords(options))
        with pytest.raises(ValueError, match="convex"):
            solve(virtual[:, 0], small[:, 0], p=0.5, options=deblais.Options(method="line"))


def test_same_geometric_options_on_grids_clouds_and_tune():
    options = dict(
        method="simplex",
        p=np.array(3.0),
        flows="real",
        orientation="swapped",
        threads=np.int64(1),
        potentials=False,
        mass_tolerance=2.0,
        cell=-2,
        pool=-3,
    )
    a, b = np.array([3.0, 0.0]), np.array([0.0, 1.0])
    x = np.arange(2.0)
    plans = [
        deblais.solve_grid(a, b, **keywords(options)),
        deblais.solve(x, x, a, b, **keywords(options)),
        deblais.tune(x, x, a, b, max_seconds=0.001, **keywords(options)).plan,
    ]
    for plan in plans:
        assert plan.p == 3.0 and plan.cost == 3.0 and plan.method == "simplex"
        assert plan.source.tolist() == [0] and plan.target.tolist() == [1] and plan.mass.tolist() == [3.0]
        assert plan.f is None and plan.g is None


def test_solve_grid_broadcast_axis_parameters():
    a, b = np.zeros((2, 1)), np.zeros((1, 2))
    a[1, 0] = b[0, 1] = 1.0
    plan = deblais.solve_grid(a, b, spacing=[2.0], origin=np.array([1.0]), target_origin=(4.0, -3.0))
    assert plan.cost == 5.0 and plan.map()[1].tolist() == [4.0, -1.0]


def test_solve_grid_images():
    """Two images with large empty regions, as in DOTmark."""
    rng = np.random.default_rng(7)
    a, b = np.zeros((40, 40)), np.zeros((40, 40))
    a[5:20, 8:30] = rng.random((15, 22))
    b[22:38, 3:35] = rng.random((16, 32))
    b *= a.sum() / b.sum()
    plan = deblais.solve_grid(a, b)
    i = np.indices(a.shape).reshape(2, -1).T.astype(float)
    check(plan, i, i, a.ravel(), b.ravel())
    assert (a.ravel()[plan.source] > 0).all() and (b.ravel()[plan.target] > 0).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: deblais.solve_grid(np.ones((3, 3)), np.ones(9)),
        lambda: deblais.solve_grid(np.ones((3, 3)), np.ones((3, 3)), spacing=0),
        lambda: deblais.solve_grid(np.ones((3, 3)), np.ones((3, 3)), spacing=(1, 2, 3)),
        lambda: deblais.solve_grid(np.ones((3, 0)), np.ones((3, 3))),
        lambda: deblais.solve_grid(np.float64(1), np.float64(1)),
    ],
)
def test_solve_grid_invalid(call):
    with pytest.raises(ValueError, match="deblais"):
        call()


@pytest.mark.parametrize("solver", [deblais.solve, solve_compiled, deblais.tune])
def test_invalid_point_shapes_before_any_coordinate_copy(solver, monkeypatch):
    def unexpected(*args):
        pytest.fail("coordinates copied before checking both cloud shapes")

    monkeypatch.setattr("deblais._api._numpy", unexpected)
    good = np.zeros((1, 1))
    huge = np.broadcast_to(np.float32(0.0), ((1 << 29), 1))
    for x, y in ((huge, good), (good, huge), (good, good[:0])):
        with pytest.raises(ValueError, match=r"positive.*2\^29"):
            solver(x, y)
    invalid_dim = deblais.max_dim + 1 if solver is deblais.tune else 1 << 32  # solve compiles above max_dim
    wide = np.broadcast_to(np.float32(0.0), (1, invalid_dim))
    with pytest.raises(ValueError, match="dimension"):
        solver(wide, wide)
    with pytest.raises(ValueError, match="same dimension"):
        solver(good, wide)
