# SPDX-License-Identifier: MIT OR Apache-2.0
import deblais
import numpy as np
import pytest
from scipy.optimize import linprog


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("full", [False, True])
def test_partial_methods_against_independent_lp(method, p, full):
    rng = np.random.default_rng(2026)
    dimension = 1 if method == "line" else 2
    x, y = rng.normal(size=(17, dimension)), rng.normal(size=(13, dimension)) + 2
    a, b = rng.random(17) + 0.5, rng.random(13)
    a[0], b[2] = 0, 0
    amount = b.sum() if full else b.sum() * 0.6
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** p
    reference = linprog(
        C.ravel(),
        A_ub=np.vstack((np.kron(np.eye(17), np.ones((1, 13))), np.kron(np.ones((1, 17)), np.eye(13)))),
        b_ub=np.r_[a, b],
        A_eq=np.ones((1, C.size)),
        b_eq=[amount],
    )
    result = deblais.solve(
        x,
        y,
        a,
        b,
        mass=amount,
        p=p,
        options=deblais.Options(method=method, min_size=3, cell=2, sweeps=2, auction=False, threads=2),
    )
    assert reference.success and result.status == "optimal"
    assert result.cost == pytest.approx(reference.fun, abs=1e-10)
    assert result.method == method
    if method != "line":
        assert result.stats["levels"] >= 2
    if method == "decomposition":
        assert result.stats["local_problems"] > 0
    plan = result.dense()
    assert plan.sum() == pytest.approx(amount)
    assert np.all(plan.sum(1) <= a + 1e-12) and np.all(plan.sum(0) <= b + 1e-12)
    assert np.all(result.f <= 0) and np.all(result.g <= 0)
    assert np.max(result.f[:, None] + result.g + result.potential_mass - C) < 1e-10
    assert a @ result.f + b @ result.g + amount * result.potential_mass == pytest.approx(result.cost, abs=1e-10)


@pytest.mark.parametrize("dimension", [1, 3])
@pytest.mark.parametrize("method", ["multiscale", "decomposition"])
@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
def test_partial_hierarchy_fractional_power_unequal_sizes(dimension, method, orientation):
    rng = np.random.default_rng(17)
    x, y = rng.normal(size=(9, dimension)), rng.normal(size=(37, dimension))
    a, b = rng.integers(0, 5, 9), rng.integers(0, 5, 37)
    result = deblais.solve(
        x,
        y,
        a,
        b,
        mass=7.0,
        p=0.5,
        options=deblais.Options(
            method=method, min_size=2, cell=1, orientation=orientation, flows="integer", auction=False, threads=2
        ),
    )
    C = np.linalg.norm(x[:, None] - y, axis=-1) ** 0.5
    reference = deblais.solve_matrix(C, a, b, mass=7.0, options=deblais.Options(flows="integer"))
    assert result.status == "optimal" and result.cost == pytest.approx(reference.cost, abs=1e-12)
    assert result.stats["integer_flows"] and result.stats["levels"] >= 2
    assert result.stats["swapped"] == (orientation == "swapped")
    assert np.all(result.mass == np.floor(result.mass))


@pytest.mark.parametrize("p", [1.0, 2.0, 4.0])
def test_partial_line_sorted_duplicates_and_unused_atoms(p):
    rng = np.random.default_rng(8)
    x, y = rng.integers(-10, 10, 35).astype(float), rng.integers(-10, 10, 23).astype(float)
    a, b = rng.integers(0, 6, 35), rng.integers(0, 6, 23)
    result = deblais.solve(x, y, a, b, p=p, mass=37.0, options=deblais.Options(method="line"))
    reference = deblais.solve_matrix(abs(x[:, None] - y) ** p, a, b, mass=37.0)
    assert result.status == "optimal" and result.cost == reference.cost
    assert result.method == "line"
    assert list(zip(result.source, result.target)) == sorted(zip(result.source, result.target))
    with pytest.raises(ValueError, match="p >= 1"):
        deblais.solve(x, y, a, b, p=0.5, mass=1, options=deblais.Options(method="line"))


def test_partial_decomposition_sweeps_and_automatic_selection():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(96, 2)), rng.normal(size=(80, 2))
    coarse = deblais.solve(
        x, y, mass=0.6, options=deblais.Options(method="decomposition", min_size=4, cell=4, sweeps=0)
    )
    swept = deblais.solve(x, y, mass=0.6, options=deblais.Options(method="decomposition", min_size=4, cell=4, sweeps=3))
    assert coarse.method == "multiscale" and coarse.stats["levels"] > 1 and coarse.stats["local_problems"] == 0
    assert swept.method == "decomposition" and swept.stats["local_problems"] > 0
    assert coarse.cost == pytest.approx(swept.cost, abs=1e-12)
    assert deblais.recipe(1, 100, 100, partial=True).method == "multiscale"
    assert deblais.recipe(1, 10**6, 10**6, partial=True).method == "multiscale"
    assert deblais.recipe(2, 600, 400, partial=True).method == "multiscale"
    assert deblais.recipe(2, 6000, 400, partial=True).method == "decomposition"


def test_partial_ignores_auction_options():
    rng = np.random.default_rng(10)
    x, y = rng.normal(size=(128, 2)), rng.normal(size=(128, 2))
    a, b = np.ones(128), np.ones(128)
    options = deblais.Options(method="decomposition", min_size=8, cell=8, threads=2)
    plain = deblais.solve(x, y, a, b, mass=96.0, options=options.replace(auction=False))
    auction = deblais.solve(x, y, a, b, mass=96.0, options=options.replace(auction=True, reverse_bids=True))
    raced = deblais.solve(x, y, a, b, mass=96.0, options=options.replace(race_auction=True))
    assert auction.stats["auction_bids"] == 0 and raced.stats["auction_won"] is None
    for result in (plain, auction, raced):
        assert result.status == "optimal" and result.cost == pytest.approx(plain.cost, abs=1e-10)
        assert result.mass.sum() == 96
        assert np.all(result.dense().sum(0) <= 1) and np.all(result.dense().sum(1) <= 1)


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
def test_partial_methods_coordinate_gradients(method):
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0.2], [4.0], [7.0], [9.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.0], [5.0], [8.0]], dtype=x.dtype, requires_grad=True)
    result = deblais.solve(
        x,
        y,
        a=[1.0, 2.0, 1.0, 3.0],
        b=[2.0, 1.0, 1.0],
        mass=2.5,
        p=3,
        options=deblais.Options(method=method, min_size=1, cell=1, potentials=False),
    )
    reference = (result.mass * abs(x[result.source, 0] - y[result.target, 0]) ** 3).sum()
    actual = torch.autograd.grad(result.cost, (x, y), create_graph=True)
    expected = torch.autograd.grad(reference, (x, y), create_graph=True)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    h = torch.autograd.grad(actual[0].sum(), (x, y))
    ref = torch.autograd.grad(expected[0].sum(), (x, y))
    for a, b in zip(h, ref):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("method", ["line", "multiscale", "decomposition"])
def test_partial_methods_recover_tiny_mass_after_large_reservoir_start(method):
    x, y = np.arange(8.0) * 10, np.arange(11.0) * 10 + 1
    result = deblais.solve(
        x,
        y,
        np.full(8, 2.0**500),
        np.full(11, 2.0**500),
        mass=2.0**-500,
        options=deblais.Options(method=method, min_size=1, cell=1, auction=False),
    )
    assert result.status == "optimal" and result.cost == 2.0**-500
    assert result.mass.sum() == 2.0**-500
