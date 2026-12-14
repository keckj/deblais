# SPDX-License-Identifier: MIT OR Apache-2.0
r"""Unbalanced optimal transport: plans whose marginals pay a penalty to differ from the masses given.

    import deblais
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.5))
    plan.cost                 # transport cost plus the penalties
    plan.transported_mass     # the amount that the plan chose to move

An unbalanced plan \(P \ge 0\) minimizes

\[
\sum_{i,j} P_{ij} \, C_{ij}
+ \lambda_a \sum_i D_a\Bigl(\sum_j P_{ij} \Bigm| a_i\Bigr)
+ \lambda_b \sum_j D_b\Bigl(\sum_i P_{ij} \Bigm| b_j\Bigr),
\]

where each side has its penalty: the total variation `TV`, the
Kullback-Leibler divergence `KL`, the quadratic penalty `L2`, a
mixture of Kullback-Leibler divergences `KLMixture`, an `ExpSumDivergence`
given by its law, a `Divergence` of your own, or `Fixed` for a side that
keeps its masses. The
masses are not normalized and their totals need not agree. Every plan is
exact, with its dual certificate.
"""

from __future__ import annotations

from . import _api
from ._api import Plan
from ._options import (
    COMMON,
    KL,
    L2,
    PENALTIES,
    TV,
    Divergence,
    Fixed,
    KLMixture,
    ExpSumDivergence,
    Options,
    Penalty,
    Tuning,
    as_options,
    moved,
    renamed,
)
from ._public import cloud_solve, tuning

__all__ = [
    "solve",
    "certify",
    "solve_grid",
    "solve_matrix",
    "tune",
    "TV",
    "KL",
    "L2",
    "KLMixture",
    "ExpSumDivergence",
    "Divergence",
    "Fixed",
    "Penalty",
]

_PARTIAL = "a prescribed mass is partial transport, without penalty: deblais.{}(..., mass=...)"


def _engine(penalty, penalty_target, call: str) -> dict:
    """The keywords of the engine for the penalties of the two sides."""
    if penalty is None:
        raise TypeError(f"deblais: {call} needs the penalty of the marginals: {PENALTIES}")
    for name, value in (("penalty", penalty), ("penalty_target", penalty_target)):
        if value is not None and not isinstance(value, Penalty):
            hint = (
                " (the function of a divergence goes in deblais.Divergence)"
                if callable(value) or isinstance(value, str)
                else ""
            )
            raise TypeError(f"deblais: {name} is {PENALTIES}, not {value!r}{hint}")
    source, target = penalty, penalty if penalty_target is None else penalty_target
    free = [side for side in (source, target) if not isinstance(side, Fixed)]
    if not free:
        raise ValueError("deblais: two fixed sides are balanced transport: deblais.solve")
    weights = source.weight if target is source else (source.weight, target.weight)
    kinds = {type(side) for side in free}
    if len(kinds) == 1 and not issubclass(next(iter(kinds)), Divergence):  # one penalty of the package: its solver
        return dict(unbalanced=weights, unbalanced_type=free[0].name)
    if target is source or len(free) == 1:  # one divergence
        side = free[0]
        return dict(
            unbalanced=weights,
            penalty=side.function,
            penalty_grad=side.grad,
            penalty_hess=side.hess,
            penalty_grad_a=side.grad_a,
            penalty_law=side._law,
        )
    # Two penalties that differ: each side gives its function, a penalty of the package its native one.
    from ._jit import _NativePenalty

    def function(side):
        return side.function if isinstance(side, Divergence) else _NativePenalty(side.name)

    return dict(
        unbalanced=weights,
        penalty=(function(source), function(target)),
        penalty_grad=(getattr(source, "grad", None), getattr(target, "grad", None)),
        penalty_hess=(getattr(source, "hess", None), getattr(target, "hess", None)),
        penalty_grad_a=(getattr(source, "grad_a", None), getattr(target, "grad_a", None)),
        penalty_law=(getattr(source, "_law", None), getattr(target, "_law", None)),
    )


def _misplaced(call: str, **values):
    """A penalty given where masses go: the masses come first."""
    for name, value in values.items():
        if isinstance(value, Penalty):
            raise TypeError(
                f"deblais: {name} is {value!r}, a penalty: it comes after the masses, {call}, "
                "or by name, penalty=..."
            )


@renamed(
    "unbalanced.solve",
    moved("deblais.unbalanced.solve", None, _PARTIAL.format("solve")),
    never={"mass": _PARTIAL.format("solve")},
)
def solve(
    x,
    y,
    a=None,
    b=None,
    penalty=None,
    penalty_target=None,
    *,
    p: float = 2,
    cost=None,
    cost_grad=None,
    start=None,
    options=None,
) -> Plan:
    r"""Exact unbalanced transport between two weighted point clouds, cost \(|x - y|^p\).

    The plan \(P \ge 0\) minimizes

    \[
    \sum_{i,j} P_{ij} \, |x_i - y_j|^p
    + \lambda_a \sum_i D_a\Bigl(\sum_j P_{ij} \Bigm| a_i\Bigr)
    + \lambda_b \sum_j D_b\Bigl(\sum_i P_{ij} \Bigm| b_j\Bigr)
    \]

    with ``penalty`` the divergence \(D_a\) and its weight \(\lambda_a\) for
    the sources, and ``penalty_target`` those of the targets. The masses
    are not normalized, and the plan chooses the amount that it moves,
    returned as ``transported_mass``. ``cost`` includes the penalties and
    the potentials are the dual solution.

    ```python
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.5))                    # both sides
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.5), deblais.TV(2.0))   # each its own
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.L2(1.0), deblais.Fixed())   # the targets keep their masses
    ```

    :param x: source points, as in `deblais.solve`.
    :param y: target points.
    :param a: masses of the sources, non negative. By default the uniform
        probability measure.
    :param b: masses of the targets.
    :param penalty: the penalty of the marginals, of both sides unless
        ``penalty_target`` is given:

        - `TV`, the total variation. With the same weight on both sides,
          a unit moves while it costs less than twice the weight.
        - `KL`, the Kullback-Leibler divergence: every point with mass
          ships some.
        - `L2`, the quadratic penalty: a point may ship more than it holds.
        - `KLMixture`, a mixture of Kullback-Leibler divergences of
          different rates, and `ExpSumDivergence`, a divergence given by the
          marginal it leaves at each price: solved exactly, without
          compilation.
        - `Divergence`, a function of your own.
        - `Fixed`, for a side that keeps its masses. At most one side can
          be fixed.

        `TV` on both sides or paired with `Fixed` uses the network simplex.
        All other valid pairs, including `TV` with `KL`, use the forest simplex
        with real flows and the automatic method. A weight of 0 frees a
        side of charge.
    :param penalty_target: the penalty of the targets, when it differs: by
        its weight, or by its kind. With the total variation on both sides,
        the side that pays more never holds more than its masses; the side
        that pays less may: a unit that the other side would leave is
        shipped to or from its nearest point, when the cost to it plus the
        smaller weight is less than the larger one.
    :param p: exponent of the cost, as in `deblais.solve`.
    :param cost: a cost of your own, as in `deblais.solve`, nonnegative.
        If `deblais.analyze_cost` proves that a formula depends only on the
        absolute coordinate gaps and never decreases as any one grows,
        the solver can skip whole boxes of targets. This works in any
        dimension for the forest simplex and through dimension 32 for the
        network simplex. Otherwise, including for a C++ lambda, each full
        pricing pass evaluates every pair. No cost matrix is stored.
    :param cost_grad: derivative of ``cost`` for PyTorch, as in `deblais.solve`.
    :param start: a `Plan` for a nearby problem. The forest simplex uses
        only its ``source`` and ``target`` indices. It drops arcs to points
        left out of the solve, such as points without mass under `KL`.
        If you supply ``cost``, a nonempty start requires a formula proved
        monotone by `deblais.analyze_cost`. A C++ lambda cannot take one.
        The network simplex (`TV` on both sides or with `Fixed`) refuses
        ``start``.
    :param options: the settings of the solve, an `Options`.
    :returns: the optimal `Plan`. PyTorch can differentiate its cost in the
        points, masses and weights. For `KLMixture`, `ExpSumDivergence` and
        `Divergence`, mass gradients require positive masses on that side.
        A `Divergence` also needs its derivative in the mass, supplied by
        a symbolic expression or ``grad_a``.
    :raises ValueError: on invalid shapes, masses, penalties or options, and
        when the ranges of two divergences hold no total mass in common.
    """
    _misplaced("unbalanced.solve(x, y, a, b, penalty)", a=a, b=b)
    return cloud_solve(
        "unbalanced.solve",
        x,
        y,
        a,
        b,
        p,
        cost,
        cost_grad,
        as_options(options),
        start=start,
        **_engine(penalty, penalty_target, "unbalanced.solve"),
    )


def certify(
    plan: Plan,
    x,
    y,
    a=None,
    b=None,
    penalty=None,
    penalty_target=None,
    *,
    p: float = 2,
    all_pairs: bool = True,
    threads: int = 0,
):
    r"""Checks a plan of unbalanced transport, from the plan and the problem alone.

    By default the potentials are made feasible on every pair, and the gap between the
    objective of the plan, transport and penalties, and the dual value of these potentials
    bounds its distance to the optimum. The gap is a sum of nonnegative terms: one per arc, and
    one per point, the gap of Fenchel and Young of its penalty, which keeps its digits when the
    objective and its bound agree to many of them. A `Fixed` side is checked against its masses.

    The check uses closed forms for `TV`, `KL`, `L2` and unshifted KL mixtures.
    It recognizes a `KLMixture` with ``shift=0`` or an `ExpSumDivergence` with
    no offset, all rates negative and one positive constant per rate.
    For a shifted mixture, any other law or a `Divergence` of your own, the
    check uses the values and slopes of the function to bound the dual
    term and sets ``conditional``.

    ```python
    plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.5), deblais.Fixed())
    print(deblais.unbalanced.certify(plan, x, y, a, b, deblais.KL(0.5), deblais.Fixed()))
    ```

    :param plan: the `Plan` to check, with its potentials.
    :param x: the source points of the solve.
    :param y: the target points.
    :param a: the masses of the sources.
    :param b: the masses of the targets.
    :param penalty: the penalty of the solve, as in `solve`.
    :param penalty_target: the penalty of the targets, when it differs.
    :param p: the exponent of the cost.
    :param all_pairs: check the dual constraint on every pair. Without it ``optimal()`` is false.
    :param threads: OpenMP threads, 0 for all.
    :returns: a `deblais.Certificate`.
    """
    _misplaced("unbalanced.certify(plan, x, y, a, b, penalty)", a=a, b=b)
    return _api.certify(
        x,
        y,
        a,
        b,
        plan,
        p=p,
        threads=threads,
        all_pairs=all_pairs,
        **_engine(penalty, penalty_target, "unbalanced.certify"),
    )


@renamed(
    "unbalanced.solve_grid",
    moved("deblais.unbalanced.solve_grid", None, _PARTIAL.format("solve_grid")),
    never={"mass": _PARTIAL.format("solve_grid")},
)
def solve_grid(
    a,
    b,
    penalty=None,
    penalty_target=None,
    *,
    spacing=1.0,
    origin=0.0,
    target_spacing=None,
    target_origin=None,
    p: float = 2,
    start=None,
    options=None,
) -> Plan:
    """Exact unbalanced transport between two grids of masses: images, volumes.

    The grids are those of `deblais.solve_grid` and the penalties those of
    `solve`. The arcs and potentials use row-major flat cell indices.
    An empty cell can send or receive mass under `L2` or a `Divergence`
    with finite \\(D(1 \\mid 0)\\). With unequal `TV` weights, empty cells on
    the cheaper side can take part. This also holds on the `TV` side
    when paired with `Fixed` or another kind of penalty. `KL`, `KLMixture`,
    `ExpSumDivergence` and `Fixed` leave empty cells out.

    ```python
    plan = deblais.unbalanced.solve_grid(image_a, image_b, deblais.KL(0.1))
    ```

    :param a: masses of the source cells, an array of ``d`` dimensions.
    :param b: masses of the target cells, ``d`` dimensions as well.
    :param penalty: the penalty of the marginals, as in `solve`.
    :param penalty_target: the penalty of the targets, when it differs.
    :param spacing: distance between two cells of ``a``, a number or one per axis.
    :param origin: position of the cell of index zero of ``a``, a number or one per axis.
    :param target_spacing: spacing of ``b``, by default that of ``a``.
    :param target_origin: origin of ``b``, by default that of ``a``.
    :param p: exponent of the cost, as in `deblais.solve`.
    :param start: a `Plan` for the forest simplex, as in `solve`. Its arcs
        use row-major flat cell indices.
    :param options: the settings of the solve, an `Options`.
    :returns: the optimal `Plan`, in the type of ``a`` and ``b``.
    """
    return _api.solve_grid(
        a,
        b,
        spacing=spacing,
        origin=origin,
        target_spacing=target_spacing,
        target_origin=target_origin,
        p=p,
        start=start,
        **as_options(options)._all(),
        **_engine(penalty, penalty_target, "unbalanced.solve_grid"),
    )


@renamed(
    "unbalanced.solve_matrix",
    moved("deblais.unbalanced.solve_matrix", None, _PARTIAL.format("solve_matrix")),
    never={"mass": _PARTIAL.format("solve_matrix")},
)
def solve_matrix(cost, a=None, b=None, penalty=None, penalty_target=None, *, start=None, options=None) -> Plan:
    """Exact unbalanced transport for a matrix of costs.

    The costs must be nonnegative. A dense matrix takes every penalty of
    `solve`. With `KL`, `L2`, `KLMixture`, `ExpSumDivergence` or `Divergence`
    on either side, the forest simplex reads every pair and uses real flows.

    A sparse matrix takes only `TV` on both sides or `TV` with `Fixed`.
    Mass without a stored route stays and pays the penalty. Each point
    with positive mass on a `Fixed` side needs a stored route.

    ```python
    plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.KL(5.0))
    sources = deblais.KLMixture(5.0, shares=(0.9, 0.1), rates=(1, 10))
    targets = deblais.ExpSumDivergence({-2: 1.0}, 3.0)
    plan = deblais.unbalanced.solve_matrix(C, a, b, sources, targets)
    ```

    :param cost: the matrix of costs, as in `deblais.solve_matrix`.
    :param a: masses of the rows. By default the uniform probability measure.
    :param b: masses of the columns.
    :param penalty: the penalty of the marginals, as in `solve`.
    :param penalty_target: the penalty of the columns, when it differs.
    :param start: a `Plan` to start from, as in `solve`. Only the forest
        simplex on a dense matrix accepts a start.
    :param options: the settings of the solve, an `Options`: a matrix takes
        ``threads``, ``flows``, ``potentials`` and ``mass_tolerance``.
    :returns: the optimal `Plan`, with ``p=None``. For a dense PyTorch cost,
        the gradient of its cost is the transport plan.
    """
    _misplaced("unbalanced.solve_matrix(cost, a, b, penalty)", a=a, b=b)
    return _api.solve_matrix(
        cost,
        a,
        b,
        start=start,
        **as_options(options)._only(COMMON, "unbalanced.solve_matrix"),
        **_engine(penalty, penalty_target, "unbalanced.solve_matrix"),
    )


@renamed(
    "unbalanced.tune",
    moved("deblais.unbalanced.tune", None, _PARTIAL.format("tune")),
    never={"mass": _PARTIAL.format("tune")},
)
def tune(
    x,
    y,
    a=None,
    b=None,
    penalty=None,
    penalty_target=None,
    *,
    p: float = 2,
    max_seconds: float = 0,
    margin: float = 0.03,
    options=None,
) -> Tuning:
    """The fastest `Options` of `solve` for these clouds and this penalty, found by timing solves.

    As `deblais.tune`, for an unbalanced plan whose two sides pay the same
    kind of penalty, `TV`, `KL` or `L2`.

    :param penalty: the penalty of the marginals, as in `solve`.
    :param penalty_target: the penalty of the targets, when its weight differs.
    :param p: exponent of the cost.
    :param max_seconds: no new configuration is tried after this time, 0: no limit.
    :param margin: relative gain needed to change a choice.
    :param options: the `Options` to start from.
    :returns: a `Tuning`, as `deblais.tune`.
    """
    _misplaced("unbalanced.tune(x, y, a, b, penalty)", a=a, b=b)
    penalties = _engine(penalty, penalty_target, "unbalanced.tune")
    if "penalty" in penalties:
        raise ValueError(
            "deblais: tune times the solves of TV, KL and L2, of one kind on both sides; a Divergence, "
            "or two sides of different kinds, have one method only"
        )
    start = as_options(options)
    return tuning(
        _api.tune(x, y, a, b, max_seconds=max_seconds, margin=margin, p=p, **start._all(), **penalties), start
    )
