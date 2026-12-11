# SPDX-License-Identifier: MIT OR Apache-2.0
"""The interface of version 2: the options in one object, the penalties as objects, unbalanced transport apart."""
import dataclasses

import deblais
import numpy as np
import pytest

U = deblais.unbalanced


def problem(seed, n, m, dim=2):
    rng = np.random.default_rng(seed)
    x, y = rng.random((n, dim)), rng.random((m, dim)) + 0.1
    return x, y, 0.2 + rng.random(n), 0.2 + rng.random(m)


def costs(x, y):
    return ((x[:, None] - y) ** 2).sum(-1)


def test_options_are_one_frozen_object():
    options = deblais.Options(threads=2, method="multiscale")
    assert options.threads == 2 and options.method == "multiscale" and options.potentials is True
    assert options == deblais.Options(method="multiscale", threads=2) != deblais.Options()
    assert options.replace(threads=1) == deblais.Options(threads=1, method="multiscale") and options.threads == 2
    assert repr(options) == "Options(threads=2, method='multiscale')" and repr(deblais.Options()) == "Options()"
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.threads = 3
    with pytest.raises(TypeError):
        deblais.Options(2)
    for wrong in (dict(thread=2), dict(unbalanced=1.0), dict(m=0.5), dict(mass=0.5)):
        with pytest.raises(TypeError):
            deblais.Options(**wrong)
        with pytest.raises(TypeError):
            options.replace(**wrong)


def test_options_as_an_object_a_dictionary_or_a_tuning():
    x, y, a, b = problem(0, 60, 60)
    b *= a.sum() / b.sum()
    plan = deblais.solve(x, y, a, b)
    for options in (None, deblais.Options(threads=2), dict(threads=2), {}, deblais.Options(method="multiscale")):
        assert deblais.solve(x, y, a, b, options=options).cost == pytest.approx(plan.cost, rel=1e-12)
    for wrong in (2, "multiscale", ("threads", 2), [deblais.Options()]):
        with pytest.raises(TypeError, match="options"):
            deblais.solve(x, y, a, b, options=wrong)
    with pytest.raises(TypeError):
        deblais.solve(x, y, a, b, options=dict(thread=2))
    with pytest.raises(TypeError, match="positional"):
        deblais.solve(x, y, a, b, deblais.Options())
    without = deblais.solve(x, y, a, b, options=dict(potentials=False))
    assert without.f is None and without.g is None and without.cost == pytest.approx(plan.cost, rel=1e-12)


def test_tuning_is_an_object_that_solves_again():
    x, y, a, b = problem(1, 80, 70)
    for tuned, again in (
        (deblais.tune(x, y, a, b, mass=5.0, max_seconds=1), lambda o: deblais.solve(x, y, a, b, mass=5.0, options=o)),
        (U.tune(x, y, a, b, deblais.TV(0.3), max_seconds=1), lambda o: U.solve(x, y, a, b, deblais.TV(0.3), options=o)),
        (U.tune(x, y, a, b, deblais.KL(0.3)), lambda o: U.solve(x, y, a, b, deblais.KL(0.3), options=o)),
    ):
        assert isinstance(tuned, deblais.Tuning) and isinstance(tuned.options, deblais.Options)
        assert tuned.seconds > 0 and tuned.seconds_automatic > 0 and len(tuned.trials) >= 1
        for options, seconds in tuned.trials:
            assert isinstance(options, deblais.Options) and seconds > 0
        assert tuned.options in [options for options, seconds in tuned.trials]
        for options in (tuned, tuned.options, tuned.options.replace(threads=1)):
            assert again(options).cost == pytest.approx(tuned.plan.cost, rel=1e-10)
        with pytest.raises(dataclasses.FrozenInstanceError):
            tuned.seconds = 0.0
    assert isinstance(deblais.recipe(2, 1000, 1000), deblais.Options)
    assert deblais.recipe(2, 1000, 1000, partial=True) == deblais.recipe(2, 1000, 1000, unbalanced=True)


OLD = (
    ("unbalanced", 1.0, "deblais.unbalanced"),
    ("unbalanced_type", "KL", "deblais.unbalanced"),
    ("penalty", "r", "deblais.unbalanced"),
    ("m", 0.5, "mass="),
    ("threads", 2, "deblais.Options"),
    ("method", "multiscale", "deblais.Options"),
    ("potentials", False, "deblais.Options"),
    ("flows", "real", "deblais.Options"),
)


@pytest.mark.parametrize("name,value,where", OLD)
def test_keywords_of_version_1_say_where_they_went(name, value, where):
    x, y, a, b = problem(2, 6, 5)
    C, grid = costs(x, y), np.ones((3, 3))
    calls = [
        lambda **k: deblais.solve(x, y, a, b, **k),
        lambda **k: deblais.solve_matrix(C, a, b, **k),
        lambda **k: deblais.solve_grid(grid, grid, **k),
        lambda **k: deblais.wasserstein2(x, y, a, b, **k),
        lambda **k: deblais.tune(x, y, a, b, **k),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="since version 2") as error:
            call(**{name: value})
        assert where in str(error.value) and repr(name) in str(error.value)


@pytest.mark.parametrize(
    "name,value,where",
    (
        ("unbalanced", 1.0, "deblais.KL(weight)"),
        ("unbalanced_type", "KL", "deblais.KL(weight)"),
        ("m", 0.5, "partial"),
        ("penalty_grad", "r", "grad="),
        ("penalty_hess", "r", "hess="),
        ("threads", 2, "deblais.Options"),
        ("method", "multiscale", "deblais.Options"),
    ),
)
def test_keywords_of_version_1_in_unbalanced_transport(name, value, where):
    x, y, a, b = problem(3, 6, 5)
    C, grid, penalty = costs(x, y), np.ones((3, 3)), deblais.TV(1.0)
    calls = [
        lambda **k: U.solve(x, y, a, b, penalty, **k),
        lambda **k: U.solve_matrix(C, a, b, penalty, **k),
        lambda **k: U.solve_grid(grid, grid, penalty, **k),
        lambda **k: U.tune(x, y, a, b, penalty, **k),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="since version 2") as error:
            call(**{name: value})
        assert where in str(error.value)
        with pytest.raises(TypeError, match="partial transport"):  # never a keyword there, and looked for
            call(mass=0.5)


def test_what_left_the_package():
    with pytest.raises(TypeError, match="solve_jit is gone since version 2"):
        deblais.solve_jit(np.zeros((2, 1)), np.ones((2, 1)))
    assert not hasattr(U, "wasserstein2") and not hasattr(U, "recipe")
    x, y, a, b = problem(4, 6, 5)
    with pytest.raises(TypeError):
        deblais.wasserstein2(x, y, p=1)
    exported = set(deblais.__all__)
    assert {
        "solve",
        "solve_grid",
        "solve_matrix",
        "wasserstein2",
        "tune",
        "recipe",
        "unbalanced",
        "Options",
        "Tuning",
        "TV",
        "KL",
        "L2",
        "Fixed",
        "Divergence",
    } <= exported
    assert "solve_jit" not in exported


def test_penalties_are_objects():
    assert repr(deblais.TV(0.5)) == "TV(0.5)" and repr(deblais.KL(2)) == "KL(2)" and repr(deblais.Fixed()) == "Fixed()"
    assert deblais.L2(3.0).weight == 3.0 and deblais.Fixed().weight == np.inf
    for penalty in (deblais.TV, deblais.KL, deblais.L2):
        for wrong in (None, "1", (1.0, 2.0), [1.0], {}, deblais.TV(1.0)):
            with pytest.raises(TypeError, match="is a number"):
                penalty(wrong)
        with pytest.raises(TypeError):
            penalty()
        with pytest.raises(TypeError):
            penalty(1.0, law={})
    with pytest.raises(TypeError):
        deblais.Fixed(1.0)
    with pytest.raises(TypeError, match="one side"):
        deblais.Divergence(("r", "r"), 1.0)
    # The laws of terms stay in the engine: a divergence is its function.
    for law in (None, False, {-1.0: [1.0]}, "exponentials"):
        with pytest.raises(TypeError, match="Divergence has no argument 'law'"):
            deblais.Divergence("r", 1.0, law=law)
    with pytest.raises(TypeError, match="unexpected keyword"):
        deblais.Divergence("r", 1.0, rate=1.0)
    assert not hasattr(deblais.Divergence("r", 1.0), "law")
    x, y, a, b = problem(5, 6, 5)
    with pytest.raises(TypeError, match="needs the penalty"):
        U.solve(x, y, a, b)
    with pytest.raises(TypeError, match="it comes after the masses"):
        U.solve(x, y, deblais.KL(1.0))
    with pytest.raises(TypeError, match="it comes after the masses"):
        U.solve_matrix(costs(x, y), deblais.KL(1.0))
    for wrong in (1.0, "KL", (deblais.KL(1.0), deblais.KL(1.0)), deblais.KL):
        with pytest.raises(TypeError, match="penalty is"):
            U.solve(x, y, a, b, wrong)
        with pytest.raises(TypeError, match="penalty"):
            U.solve(x, y, a, b, deblais.KL(1.0), wrong)
    with pytest.raises(TypeError):
        deblais.solve(x, y, a, b, deblais.KL(1.0))  # balanced transport has no place for a penalty


@pytest.mark.parametrize("kind", (deblais.TV, deblais.KL, deblais.L2))
def test_one_penalty_is_the_penalty_of_both_sides(kind):
    x, y, a, b = problem(6, 40, 30)
    C = costs(x, y)
    one = U.solve(x, y, a, b, kind(0.3))
    assert one.status == "optimal"
    for same in (
        U.solve(x, y, a, b, kind(0.3), kind(0.3)),
        U.solve(x, y, a, b, penalty=kind(0.3)),
        U.solve(x, y, a, b, penalty=kind(0.3), penalty_target=kind(0.3)),
        U.solve_matrix(C, a, b, kind(0.3)),
        U.solve_matrix(C, a, b, kind(0.3), kind(0.3)),
    ):
        assert same.cost == pytest.approx(one.cost, rel=1e-10)
    # Without masses each side is a uniform probability, as in balanced transport.
    uniform = U.solve(x, y, None, None, kind(0.3))
    assert uniform.cost == pytest.approx(U.solve(x, y, np.full(40, 1 / 40), np.full(30, 1 / 30), kind(0.3)).cost)
    assert U.solve(x, y, penalty=kind(0.3)).cost == uniform.cost


@pytest.mark.parametrize("kind", (deblais.TV, deblais.KL, deblais.L2))
def test_a_fixed_side_keeps_its_masses(kind):
    x, y, a, b = problem(7, 40, 30)
    b *= 0.8 * a.sum() / b.sum()
    plan = U.solve(x, y, a, b, kind(5.0), deblais.Fixed())
    np.testing.assert_allclose(plan.dense().sum(0), b, rtol=1e-9)
    assert not np.allclose(plan.dense().sum(1), a)
    back = U.solve(y, x, b, a, deblais.Fixed(), kind(5.0))
    assert back.cost == pytest.approx(plan.cost, rel=1e-10)
    np.testing.assert_allclose(back.dense().sum(1), b, rtol=1e-9)
    assert U.solve_matrix(costs(x, y), a, b, kind(5.0), deblais.Fixed()).cost == pytest.approx(plan.cost, rel=1e-10)
    for fixed in ((deblais.Fixed(),), (deblais.Fixed(), deblais.Fixed())):
        with pytest.raises(ValueError, match="two fixed sides"):
            U.solve(x, y, a, b, *fixed)
        with pytest.raises(ValueError, match="two fixed sides"):
            U.solve_matrix(costs(x, y), a, b, *fixed)


KINDS = {"TV": deblais.TV, "KL": deblais.KL, "L2": deblais.L2}
MIXED = [(s, t) for s in KINDS for t in KINDS if s != t]


def penalty_value(kind, weight, marginal, masses):
    """What a side pays, from the definition of its penalty."""
    if kind == "TV":
        return weight * abs(marginal - masses).sum()
    if kind == "L2":
        return 0.5 * weight * ((marginal - masses) ** 2).sum()
    held = marginal > 0
    return weight * ((marginal[held] * np.log(marginal[held] / masses[held])).sum() - marginal.sum() + masses.sum())


@pytest.mark.parametrize("source,target", MIXED)
def test_two_sides_of_different_kinds(source, target):
    x, y, a, b = problem(8, 50, 40)
    C = costs(x, y)
    plan = U.solve(x, y, a, b, KINDS[source](0.2), KINDS[target](0.35))
    assert plan.status == "optimal"
    dense = plan.dense()
    # The cost is the objective of the plan returned: transport, and what each side pays by its own penalty.
    objective = (
        (dense * C).sum() + penalty_value(source, 0.2, dense.sum(1), a) + penalty_value(target, 0.35, dense.sum(0), b)
    )
    assert plan.cost == pytest.approx(objective, rel=1e-9)
    # No small move of the plan improves it: along random directions that keep it nonnegative, and to the empty plan.
    rng = np.random.default_rng(80)
    for _ in range(40):
        step = dense + 1e-4 * rng.random(dense.shape) * rng.integers(0, 2, dense.shape)
        other = dense * (1 - 1e-4 * rng.random(dense.shape))
        for moved in (step, other):
            value = (
                (moved * C).sum()
                + penalty_value(source, 0.2, moved.sum(1), a)
                + penalty_value(target, 0.35, moved.sum(0), b)
            )
            assert value >= plan.cost * (1 - 1e-12)
    # The same problem on a matrix of costs, and read the other way.
    assert U.solve_matrix(C, a, b, KINDS[source](0.2), KINDS[target](0.35)).cost == pytest.approx(plan.cost, rel=1e-9)
    assert U.solve(y, x, b, a, KINDS[target](0.35), KINDS[source](0.2)).cost == pytest.approx(plan.cost, rel=1e-9)
    with pytest.raises(ValueError, match="one method only"):
        U.tune(x, y, a, b, KINDS[source](0.2), KINDS[target](0.35))


def test_grids_take_the_penalties_after_the_masses():
    rng = np.random.default_rng(9)
    a, b = rng.random((7, 6)), 1.3 * rng.random((5, 8))
    x = np.stack(np.meshgrid(np.arange(7.0), np.arange(6.0), indexing="ij"), -1).reshape(-1, 2)
    y = np.stack(np.meshgrid(np.arange(5.0), np.arange(8.0), indexing="ij"), -1).reshape(-1, 2)
    for penalties in (
        (deblais.TV(0.4),),
        (deblais.KL(0.4),),
        (deblais.L2(0.4), deblais.Fixed()),
        (deblais.KL(0.4), deblais.TV(0.6)),
    ):
        grid = U.solve_grid(a, b, *penalties)
        assert grid.cost == pytest.approx(U.solve(x, y, a.ravel(), b.ravel(), *penalties).cost, rel=1e-9)
    with pytest.raises(TypeError, match="needs the penalty"):
        U.solve_grid(a, b)
    with pytest.raises(TypeError):
        U.solve_grid(a, b, 1.0)


def test_the_squared_distance_above_max_dim_is_compiled(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    rng = np.random.default_rng(10)
    dim = deblais.max_dim + 2
    x, y = rng.normal(size=(12, dim)), rng.normal(size=(9, dim))
    plan = deblais.solve(x, y)
    assert plan.status == "optimal" and plan.cost == pytest.approx(deblais.solve_matrix(costs(x, y)).cost, rel=1e-10)
    assert deblais.wasserstein2(x, y) == pytest.approx(plan.cost, rel=1e-12)
    with pytest.raises(ValueError, match="give the cost yourself"):
        deblais.solve(x, y, p=1)


def test_a_cost_matrix_takes_the_options_it_has_a_use_for():
    x, y, a, b = problem(11, 8, 6)
    C = costs(x, y)
    for options in (deblais.Options(threads=2), dict(potentials=False), deblais.Options(mass_tolerance=1e-3)):
        assert deblais.solve_matrix(C, a, b, mass=1.0, options=options).status == "optimal"
        assert U.solve_matrix(C, a, b, deblais.KL(1.0), options=options).status == "optimal"
    for name, value in (("method", "multiscale"), ("sweeps", 2), ("cell", 64), ("auction", False)):
        with pytest.raises(ValueError, match=f"no use for the option {name}"):
            deblais.solve_matrix(C, a, b, mass=1.0, options={name: value})
        with pytest.raises(ValueError, match=f"no use for the option {name}"):
            U.solve_matrix(C, a, b, deblais.TV(1.0), options={name: value})
