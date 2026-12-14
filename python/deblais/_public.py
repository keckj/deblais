# SPDX-License-Identifier: MIT OR Apache-2.0
"""Balanced and partial transport: the functions of the package."""

from __future__ import annotations

from . import _api, _core
from ._api import Plan
from ._options import COMMON, Options, Penalty, Tuning, as_options, moved, renamed


def _dimension(x) -> int | None:
    """The dimension of a cloud, None when its shape is not one of a cloud (the solve then says so)."""
    shape = tuple(_api._with_shape(x).shape)
    return shape[1] if len(shape) == 2 else 1 if len(shape) == 1 else None


def _not_a_penalty(function: str, **values):
    """A penalty given where masses go: the call is the one of deblais.unbalanced."""
    for name, value in values.items():
        if isinstance(value, Penalty):
            raise TypeError(
                f"deblais: {name} is {value!r}, a penalty: unbalanced transport is " f"deblais.unbalanced.{function}"
            )


def cloud_solve(function: str, x, y, a, b, p, cost, cost_grad, options: Options, **problem) -> Plan:
    """A solve between clouds: the geometric methods for the cost |x - y|^p, a compiled kernel for another cost."""
    if cost is None and cost_grad is not None:
        raise ValueError("deblais: cost_grad is the derivative of a cost of your own: it goes with cost")
    dim = _dimension(x)
    compiled = cost is not None or (dim is not None and dim > _core.max_dim and _api._option_scalar(p) == 2)
    if not compiled:
        return _api.solve(x, y, a, b, p=p, **options._all(), **problem)
    if _api._option_scalar(p) != 2:
        raise ValueError("deblais: p is the exponent of the cost |x - y|^p; with a cost of your own, leave it out")
    from ._jit import solve_jit

    where = (
        f"{function} with a cost of your own"
        if cost is not None
        else f"{function} in dimension {dim}, above deblais.max_dim = {_core.max_dim},"
    )
    return solve_jit(x, y, a, b, cost=cost, cost_grad=cost_grad, **options._only(COMMON, where), **problem)


def certify(plan: Plan, x, y, a=None, b=None, *, mass=None, p: float = 2, all_pairs: bool = True, threads: int = 0):
    r"""Checks a plan of balanced or partial transport, from the plan and the problem alone.

    The dual constraint \(f_i + g_j \le |x_i - y_j|^p\) is checked on every pair, the
    potentials of the plan are lowered where it fails, and the gap between the cost of the plan
    and the dual value of these potentials bounds its distance to the optimum. The marginals
    are checked against the masses: equal for balanced transport, bounded by them and summing
    to ``mass`` for partial transport. Each value is computed in extended precision, with the
    costs enclosed by exact arithmetic where it matters.

    ```python
    plan = deblais.solve(x, y, a, b, mass=0.5)
    print(deblais.certify(plan, x, y, a, b, mass=0.5).optimal())
    ```

    :param plan: the `Plan` to check, with its potentials.
    :param x: the source points of the solve.
    :param y: the target points.
    :param a: the masses of the sources, as given to the solve.
    :param b: the masses of the targets.
    :param mass: the transported mass of a partial plan.
    :param p: the exponent of the cost.
    :param all_pairs: check the dual constraint on every pair, in time \(O(nm)\) at worst
        (pruned by blocks for ``p=2``). Without it the gap is the one of the potentials as
        they are, and ``optimal()`` is false.
    :param threads: OpenMP threads, 0 for all.
    :returns: a `Certificate`.
    """
    _not_a_penalty("certify", a=a, b=b)
    return _api.certify(x, y, a, b, plan, m=mass, p=p, threads=threads, all_pairs=all_pairs)


@renamed("solve", moved("deblais.solve", "deblais.unbalanced.solve"))
def solve(x, y, a=None, b=None, *, mass=None, p: float = 2, cost=None, cost_grad=None, options=None) -> Plan:
    r"""Exact optimal transport between two weighted point clouds, cost \(|x - y|^p\).

    Solves

    \[
    \min_{P \ge 0} \; \sum_{i,j} P_{ij} \, |x_i - y_j|^p
    \quad \text{subject to} \quad
    \sum_j P_{ij} = a_i, \qquad \sum_i P_{ij} = b_j .
    \]

    with marginals \(a\) and \(b\). The result is an optimal vertex of the
    transport polytope, not an approximation: there is no regularization and
    no tolerance to tune. The cost matrix is never stored, so the memory is
    linear in the number of points.

    With ``mass``, the plan is partial: it ships that amount, the masses
    are capacities, and the plan chooses what moves. Plans whose marginals
    pay a penalty to differ from the masses are those of
    `deblais.unbalanced.solve`.

    :param x: source points, shape ``(n, d)`` or ``(n,)``: a NumPy array (or
        anything ``numpy.asarray`` accepts) or a PyTorch tensor, on any device.
        The solve itself runs on the CPU in double precision.
    :param y: target points, shape ``(m, d)`` or ``(m,)``.
    :param a: masses of the sources, shape ``(n,)``, non negative. By default
        the uniform probability measure.
    :param b: masses of the targets, shape ``(m,)``. The totals of ``a`` and
        ``b`` must agree up to ``options.mass_tolerance`` in balanced
        transport; ``b`` is then rescaled to the total of ``a``.
    :param mass: optional total mass of a partial plan, in
        ``[0, min(sum(a), sum(b))]``. The row and column sums are bounded by
        ``a`` and ``b``, without normalization, and sum to ``mass`` up to rounding.
        Near the smaller marginal total, summation roundoff in ``a.sum()`` or
        ``b.sum()`` is snapped to that exact total without increasing capacities.
        Zero returns an empty plan, including for all-zero capacities.
        All methods support partial transport. Atoms without capacity are
        left out of the solve and receive the largest feasible potentials
        afterwards. ``flows="integer"`` requires integer capacities and an
        integer ``mass``. A PyTorch scalar supports a first derivative when
        potentials are enabled.
    :param p: exponent of the cost, positive. The default, 2, is the squared
        Euclidean cost of the Wasserstein-2 distance, on which the automatic
        mode was tuned. Any other exponent is solved exactly, but the
        automatic mode is not always the fastest there: `tune` finds better
        options for a given shape of problem.
    :param cost: a cost of your own in place of \(|x - y|^p\): a scalar
        Symox expression of ``u, v = deblais.symbols(d)``, for example
        ``4*(u[0]-v[0])**2 + (u[1]-v[1])**2``, or a trusted C++17 lambda
        string whose arguments are pointers to the two points, with ``D``
        their compile-time dimension. It is compiled to native code for the
        dimension of the points and priced on demand by a network simplex
        that stores no cost matrix, in any dimension. The lambda must be
        deterministic and thread-safe, and each price finite, of absolute
        value at most ``np.finfo(float).max / (4 * (n + m))``. Its source
        runs as native code in the calling process. Linux and a C++17
        compiler (``CXX``, default ``c++``) are required; compiled kernels
        are cached under ``$XDG_CACHE_HOME/deblais/jit`` (default
        ``~/.cache/deblais/jit``, emptied by `clear_jit_cache`). Among the
        options, such a solve takes ``threads``, ``flows``, ``potentials``
        and ``mass_tolerance``. The squared cost above ``deblais.max_dim``
        dimensions is solved this way too.
    :param cost_grad: optional derivative of ``cost`` for PyTorch, required
        for coordinate gradients of a C++ lambda string. It receives two
        float64 tensors of shape ``(arcs, dimension)`` on the result device,
        and returns ``(gradient_source, gradient_target)`` of the unit cost
        with the same shapes and device. A symbolic cost is differentiated
        without it, by tensor operations on the arcs of the plan.
    :param options: the settings of the solve, an `Options` (or a dictionary
        of its fields): threads, method, potentials. They never change the
        optimal cost.
    :returns: the optimal `Plan`.
    :raises ValueError: on invalid shapes, masses or options.
    """
    _not_a_penalty("solve(x, y, a, b, penalty)", a=a, b=b, mass=mass)
    return cloud_solve("solve", x, y, a, b, p, cost, cost_grad, as_options(options), m=mass)


@renamed("solve_grid", moved("deblais.solve_grid", "deblais.unbalanced.solve_grid"))
def solve_grid(
    a, b, *, spacing=1.0, origin=0.0, target_spacing=None, target_origin=None, mass=None, p: float = 2, options=None
) -> Plan:
    r"""Exact optimal transport between two grids of masses: images, volumes.

    ``a`` and ``b`` hold one mass per cell, as arrays of the same number of
    dimensions \(d\) (shapes may differ). The cell of index
    \((k_0, \dots, k_{d-1})\) is the point
    \(x_\ell = \mathrm{origin}_\ell + k_\ell \, \mathrm{spacing}_\ell\).
    The problem is the one of `solve` between these points; the arcs and the
    potentials of the plan index the cells by their row-major flat index
    (``np.unravel_index(plan.source, a.shape)`` gives the cells, and
    ``plan.potential_source.reshape(a.shape)`` the potential as an image).

    The empty cells (zero mass) are left out of the solve and their
    potentials completed afterwards: images with large empty regions cost
    what their non empty cells cost. For the squared cost, this completion
    uses the separable c-transform of the grids (linear in the number of
    cells).

    :param a: masses of the source cells, a NumPy array or a PyTorch tensor
        of shape ``(n_0, ..., n_{d-1})``, non negative.
    :param b: masses of the target cells, ``d`` dimensions as well. The
        totals must agree up to ``options.mass_tolerance``, as in `solve`,
        unless ``mass`` prescribes the transported mass.
    :param spacing: distance between two cells of ``a``, a number or one per axis.
    :param origin: position of the cell of index zero of ``a``, a number or one per axis.
    :param target_spacing: spacing of ``b``, by default that of ``a``.
    :param target_origin: origin of ``b``, by default that of ``a``.
    :param mass: optional total mass of a partial plan, as in `solve`: the
        masses of the cells are then capacities.
    :param p: exponent of the cost, as in `solve`.
    :param options: the settings of the solve, an `Options`.
    :returns: the optimal `Plan`, in the type of ``a`` and ``b``.
    :raises ValueError: on invalid shapes, masses or options.
    """
    _not_a_penalty("solve_grid(a, b, penalty)", mass=mass)
    return _api.solve_grid(
        a,
        b,
        spacing=spacing,
        origin=origin,
        target_spacing=target_spacing,
        target_origin=target_origin,
        m=mass,
        p=p,
        **as_options(options)._all(),
    )


@renamed("solve_matrix", moved("deblais.solve_matrix", "deblais.unbalanced.solve_matrix"))
def solve_matrix(cost, a=None, b=None, *, mass=None, options=None) -> Plan:
    """Exact optimal transport for a matrix of costs, dense or sparse.

    Pass a dense real array, a dense PyTorch tensor, or a SciPy sparse matrix
    or sparse array, of shape ``(n, m)``. Costs may be negative. Their
    absolute values must be finite and at most
    ``np.finfo(float).max / (4 * (n + m))``. For sparse inputs the
    coordinates list the allowed routes. A route listed with price zero is
    free. An omitted route cannot carry mass. Duplicate entries are summed
    following SciPy convention. The network simplex prices the stored arcs
    directly. An infeasible support raises ValueError.

    The returned plan has ``p=None`` and its cost is the sum of shipped mass
    times the supplied arc cost. For a dense PyTorch cost, its gradient is
    the transport plan.

    :param cost: the matrix of costs.
    :param a: masses of the rows, as in `solve`. By default the uniform
        probability measure.
    :param b: masses of the columns.
    :param mass: optional total mass of a partial plan, finite and between
        zero and the smaller marginal total. Row sums are then at most ``a``,
        column sums at most ``b``, and their total is ``mass``. Capacities are
        not normalized and ``mass_tolerance`` does not relax these bounds. A
        request within summation roundoff of the smaller total uses that
        exact total. Zero returns an empty plan. Sparse support can make a
        positive ``mass`` infeasible even when the marginal totals suffice.
        A PyTorch scalar supports gradients when potentials are enabled.
    :param options: the settings of the solve, an `Options`: a matrix takes
        ``threads``, ``flows``, ``potentials`` and ``mass_tolerance``.
    :returns: the optimal `Plan`.
    :raises ValueError: on invalid shapes, masses or options, or an infeasible support.
    """
    _not_a_penalty("solve_matrix(cost, a, b, penalty)", a=a, b=b, mass=mass)
    return _api.solve_matrix(cost, a, b, m=mass, **as_options(options)._only(COMMON, "solve_matrix"))


@renamed("wasserstein2", moved("deblais.wasserstein2", "deblais.unbalanced.solve"))
def wasserstein2(x, y, a=None, b=None, *, mass=None, options=None):
    r"""Squared Wasserstein-2 distance \(W_2^2\) between two weighted point clouds.

    Shorthand for ``solve(x, y, a, b).cost``: a float for NumPy inputs, a
    differentiable scalar tensor for PyTorch inputs. With masses that sum to
    one, its square root is the Wasserstein-2 distance \(W_2\). The gradient
    with respect to the points is that of the envelope theorem,
    \(\nabla_{x_i} W_2^2 = 2 a_i \, (x_i - T(x_i))\) with \(T\) the
    barycentric projection of `Plan.map`.

    For the cost \(|x - y|^p\) with another exponent, use
    ``solve(x, y, a, b, p=p).cost``.

    :param mass: optional total mass of a partial plan, as in `solve`.
    :param options: the settings of the solve, an `Options`.
    """
    if isinstance(mass, Penalty) or isinstance(a, Penalty) or isinstance(b, Penalty):
        _not_a_penalty("solve(x, y, a, b, penalty).cost", a=a, b=b, mass=mass)
    return cloud_solve("wasserstein2", x, y, a, b, 2, None, None, as_options(options), m=mass).cost


def tuning(result: dict, start: Options) -> Tuning:
    """The Tuning of a result of the engine: its options are the starting ones, with what was measured."""

    def options(fields: dict) -> Options:
        return start.replace(**{name: value for name, value in fields.items() if name in start._all()})

    return Tuning(
        options=options(result["options"]),
        seconds=result["seconds"],
        seconds_automatic=result["seconds_automatic"],
        trials=tuple((options(trial["options"]), trial["seconds"]) for trial in result["trials"]),
        plan=result["plan"],
    )


@renamed("tune", moved("deblais.tune", "deblais.unbalanced.tune"))
def tune(
    x, y, a=None, b=None, *, mass=None, p: float = 2, max_seconds: float = 0, margin: float = 0.03, options=None
) -> Tuning:
    """The fastest `Options` of `solve` for these clouds on this machine, found by timing solves.

    `recipe` predicts what ``method="auto"`` does from the dimension and the
    sizes alone; `tune` measures instead. It solves the problem in the
    automatic mode, then changes one choice at a time and keeps a change
    when the solve gets faster by at least ``margin``: the method, the number
    of threads (halved while the time does not grow by more than ``margin``,
    to free the rest of the machine), the coarsest level of the multiscale
    start, the auctions of assignment problems and their reverse bids, which
    cloud is treated as the sources, and the sweeps and cell size of the
    domain decomposition.

    A typical search tries 10 to 25 configurations. Each is timed with
    one to seven exact solves and the fastest time is kept. Tuning pays
    off when many problems of the same size and shape follow, as in a
    training loop.

    ```python
    tuned = deblais.tune(x, y)
    for x, y in batches:
        loss = deblais.wasserstein2(x, y, options=tuned.options)
    ```

    :param x: source points, as in `solve`.
    :param y: target points.
    :param a: masses of the sources.
    :param b: masses of the targets.
    :param mass: optional total mass of a partial plan, as in `solve`.
    :param p: exponent of the cost, as in `solve`.
    :param max_seconds: no new configuration is tried after this time, 0: no limit.
    :param margin: relative gain needed to change a choice.
    :param options: the `Options` to start from. An explicit ``method`` is
        kept, a positive ``threads`` is the largest number of threads tried.
    :returns: a `Tuning`: ``options`` (the fastest `Options`), ``seconds``
        (time of a solve with them), ``seconds_automatic`` (time in the
        automatic mode), ``trials`` (every configuration timed, with its
        time) and ``plan`` (the `Plan` of the clouds).
    """
    _not_a_penalty("tune(x, y, a, b, penalty)", a=a, b=b, mass=mass)
    start = as_options(options)
    return tuning(_api.tune(x, y, a, b, max_seconds=max_seconds, margin=margin, m=mass, p=p, **start._all()), start)


def recipe(dim: int, n: int, m: int, p: float = 2, *, partial: bool = False, unbalanced: bool = False) -> Options:
    r"""What ``method="auto"`` chooses for ``n`` sources and ``m`` targets of dimension ``dim``.

    It is a prediction from the sizes alone, measured for the cost ``p = 2``;
    `tune` measures on the clouds, for any cost. The exponent ``p`` only
    matters on the line, where the closed form needs \(p \ge 1\).

    :param partial: predict a partial solve (``mass``): the multiscale
        start on a line and below 4000 points, the decomposition above.
    :param unbalanced: predict an unbalanced solve, with the rules of a
        partial solve.

    :returns: the `Options` of the automatic mode: its ``method``,
        ``sweeps``, ``cell`` and ``min_size``.
    """
    return Options(**_api.recipe(dim, n, m, p, partial=partial, unbalanced=unbalanced))


def solve_jit(*args, **keywords):
    """Removed in version 2: a cost of your own is the argument ``cost`` of `solve`."""
    raise TypeError(
        "deblais: solve_jit is gone since version 2: a cost of your own is an argument of solve, "
        "deblais.solve(x, y, a, b, cost=...), and of deblais.unbalanced.solve"
    )
