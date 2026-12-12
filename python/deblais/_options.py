# SPDX-License-Identifier: MIT OR Apache-2.0
"""The settings of a solve, the result of `tune`, and the penalties of unbalanced transport."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping
from typing import Any


@dataclasses.dataclass(frozen=True, kw_only=True, repr=False)
class Options:
    """The settings of a solve that do not change its result: threads, method, arithmetic.

    Every solve is exact whatever the settings; they only change how the
    plan is reached, and what is returned beside it. The defaults are the
    automatic mode, and `tune` returns the fastest settings measured for a
    given shape of problem.

    ```python
    options = deblais.Options(threads=8, potentials=False)
    plan = deblais.solve(x, y, options=options)
    faster = options.replace(method="multiscale")
    ```

    ``threads``, ``flows``, ``potentials`` and ``mass_tolerance`` apply to
    every solve. The other settings steer the geometric methods of `solve`
    and `solve_grid` for the cost \\(|x - y|^p\\); a solve that has no use for
    one refuses it when it is not at its default.

    :param threads: number of threads, 0 for the OpenMP default.
    :param method: ``"auto"`` chooses from the dimension and the sizes (see
        `recipe`): ``"line"`` (\\(d = 1\\), \\(p \\ge 1\\); closed form for
        balanced transport, Monge pricing from scratch for partial and
        unbalanced transport, which ``"auto"`` does not take),
        ``"simplex"``, ``"multiscale"`` or ``"decomposition"``. All of them
        are exact.
    :param flows: ``"auto"`` uses integer flows when the masses are integers,
        or uniform with as many sources as targets, within the supported range.
        For nonuniform integers the simplex perturbs the masses to break ties
        and recovers exact integer flows. Other masses use real flows.
        ``"integer"`` forces integer arithmetic throughout and ``"real"``
        solves the original problem with double arithmetic.
    :param potentials: also return the Kantorovich potentials.
    :param mass_tolerance: largest relative difference between the totals of
        ``a`` and ``b`` in balanced transport.
    :param sweeps: sweeps of the domain decomposition per level, < 0: automatic (2).
    :param cell: sources per basic cell of the domain decomposition, 0: automatic (512).
    :param auction: solve the levels of assignment problems by an auction.
    :param reverse_bids: alternate forward and reverse bids in the auctions
        (the targets bid for the sources too). It ends the price wars of a
        cloud concentrated against a spread out one (20 s instead of 300 s for
        a million points from a Gaussian against a million uniform ones in the
        plane), but can make the solve two to three times longer on clouds in
        clusters: off by default, tried by `tune`.
    :param pool: arcs kept per source by the simplex, 0: automatic (48).
    :param helpers: pricing helper threads of the simplex, < 0: automatic.
    :param min_size: size of the coarsest level of the multiscale start, 0:
        automatic (100 to 3000, a sixth of the points at most, 100 for a
        partial or unbalanced plan).
    :param orientation: which cloud the solver treats as the sources: ``"auto"``
        swaps the clouds of large assignment problems (same size, uniform
        masses, dimension 2 and above) when the sources are the more
        concentrated cloud; ``"as_given"`` or ``"swapped"`` force one. The
        plan is always returned for the problem as given.
    :param race_auction: run two decompositions concurrently on an assignment,
        one with auctions and one without. The first optimal plan stops the other
        solve. The branches split the OpenMP thread budget and each needs its own
        working memory. Requires enabled auctions, two or more available threads,
        and at least 64 positive masses per side. Their number must exceed the
        coarsest level size for the decomposition. The auction branch can try
        the finest-level auction even after repeated local auction aborts.
    """

    threads: int = 0
    method: str = "auto"
    flows: str = "auto"
    potentials: bool = True
    mass_tolerance: float = 1e-6
    sweeps: int = -1
    cell: int = 0
    auction: bool = True
    reverse_bids: bool = False
    pool: int = 0
    helpers: int = -1
    min_size: int = 0
    orientation: str = "auto"
    race_auction: bool = False

    def replace(self, **changes) -> Options:
        """These settings with some of them changed."""
        return dataclasses.replace(self, **changes)

    def _all(self) -> dict:
        """Every setting, by name."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def _changed(self) -> dict:
        """The settings that are not at their default."""
        changed = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            try:
                same = bool(value == field.default)
            except Exception:  # an array of several values: not a default, and the solve refuses it
                same = False
            if not same:
                changed[field.name] = value
        return changed

    def _only(self, names: tuple, where: str) -> dict:
        """The settings named, once no other one is set: `where` has no use for the others."""
        unused = sorted(set(self._changed()) - set(names))
        if unused:
            raise ValueError(
                f"deblais: {where} has no use for the option{'s' if len(unused) > 1 else ''} "
                f"{', '.join(unused)}; it takes {', '.join(names)}"
            )
        return {name: getattr(self, name) for name in names}

    def __repr__(self) -> str:
        return "Options({})".format(", ".join(f"{name}={value!r}" for name, value in self._changed().items()))


#: The settings that every solve takes; the others are those of the geometric methods.
COMMON = ("threads", "flows", "potentials", "mass_tolerance")


@dataclasses.dataclass(frozen=True)
class Tuning:
    """What `tune` measured.

    :ivar options: the fastest `Options` found, to give to the solves that follow.
    :ivar seconds: time of a solve with them.
    :ivar seconds_automatic: time of a solve in the automatic mode.
    :ivar trials: every configuration timed, as ``(options, seconds)`` pairs.
    :ivar plan: the `Plan` of the clouds given to `tune`.
    """

    options: Options
    seconds: float
    seconds_automatic: float
    trials: tuple
    plan: Any = dataclasses.field(repr=False)


def as_options(options) -> Options:
    """The Options of a solve: None for the defaults, an Options, or a mapping of its fields."""
    if options is None:
        return Options()
    if isinstance(options, Options):
        return options
    if isinstance(options, Tuning):
        return options.options
    if isinstance(options, Mapping):
        return Options(**options)
    raise TypeError(
        f"deblais: options is a deblais.Options, or a dictionary of its fields, not a {type(options).__name__}"
    )


class Penalty:
    r"""What a marginal of an unbalanced plan pays to differ from the masses given.

    One of `TV`, `KL`, `L2`, `Divergence` or `Fixed`. With \(r\) the marginal
    of the plan on a side and \(a\) the masses given there, the side pays
    \(\mathrm{weight} \cdot \sum_i D(r_i \mid a_i)\).
    """

    __slots__ = ("weight",)
    name = None

    def __init__(self, weight):
        if weight is None or isinstance(weight, (Penalty, str, tuple, list, dict)):
            raise TypeError(f"deblais: the weight of {type(self).__name__} is a number, not {weight!r}")
        self.weight = weight

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.weight!r})"


class TV(Penalty):
    r"""Total variation: \(\mathrm{weight} \cdot \sum_i |r_i - a_i|\).

    Mass moves or stays: a unit is shipped while it costs less than the two
    weights together, the plan is sparse and the mass left out is whole.
    Solved by the methods of partial transport, for every cost.

    :param weight: price of a unit of mass created or destroyed, nonnegative.
        A PyTorch scalar is differentiated.
    """

    __slots__ = ()
    name = "TV"


class KL(Penalty):
    r"""Kullback-Leibler divergence: \(\mathrm{weight} \cdot \sum_i (r_i \log(r_i / a_i) - r_i + a_i)\).

    Every point with mass ships some, \(r_i = a_i e^{-f_i / \mathrm{weight}}\)
    with \(f\) the potential. Points without mass are left out. Solved
    exactly by a simplex on forests, for point clouds, grids and dense cost
    matrices.

    :param weight: weight of the divergence, nonnegative. A PyTorch scalar is
        differentiated.
    """

    __slots__ = ()
    name = "KL"


class L2(Penalty):
    r"""Quadratic penalty: \(\tfrac{\mathrm{weight}}{2} \sum_i (r_i - a_i)^2\).

    \(r_i = \max(a_i - f_i / \mathrm{weight}, 0)\) with \(f\) the potential:
    a point may ship more than it holds. Solved exactly by a simplex on
    forests, for point clouds, grids and dense cost matrices.

    :param weight: weight of the penalty, nonnegative. A PyTorch scalar is
        differentiated.
    """

    __slots__ = ()
    name = "L2"


class Fixed(Penalty):
    """A side that keeps its masses: its marginal is the masses given, as in balanced transport.

    The other side alone gains or loses mass, so one side at most is fixed.
    """

    __slots__ = ()
    name = "fixed"

    def __init__(self):
        super().__init__(math.inf)

    def __repr__(self) -> str:
        return "Fixed()"


class Divergence(Penalty):
    r"""A divergence of your own: \(\mathrm{weight} \cdot \sum_i D(r_i \mid a_i)\).

    ``function`` is \(D(r \mid a)\), in one of three forms:

    - a Symox expression of ``r, a = deblais.penalty_symbols()``,
      differentiated symbolically and compiled to native code;
    - a C++17 lambda string ``"[](double r, double a) { return ...; }"``,
      with ``grad`` its derivative in \(r\) in the same form;
    - a Python function ``f(r, a)`` of two floats, with ``grad`` its
      derivative in \(r\), both compiled by Numba.

    For every \(a > 0\), \(D\) must be convex in \(r\), with a derivative
    that does not decrease and becomes positive. The plan is exact: it is
    the fixed point of quadratic problems tangent to \(D\), each solved by
    the simplex on forests of `L2`. \(D\) may have linear pieces (a Huber
    function) and corners (give there a slope between those of the two
    sides), and a range of masses that starts above zero or ends at a
    ceiling, with an infinite value outside. Points without mass are left
    out. Compilation needs Linux and a C++17 compiler (``CXX``); the kernels
    are cached on disk and the source runs as native code in the calling
    process.

    :param function: the divergence \(D(r \mid a)\).
    :param weight: what multiplies it, nonnegative.
    :param grad: derivative of ``function`` in \(r\), for a C++ lambda or a
        Python function. A symbolic expression takes none.
    :param hess: optional second derivative in \(r\), in the form of
        ``grad``. It sets the speed of the solve, not its result: without it
        the derivative is differenced.
    :param grad_a: optional derivative of ``function`` in \(a\), in the form
        of ``grad``, for the gradients of the masses of a PyTorch plan with a
        C++ lambda or a Python function. A symbolic expression takes none:
        its derivative in \(a\) is symbolic.
    """

    __slots__ = ("function", "grad", "hess", "grad_a", "_law")
    name = "custom"

    def __init__(self, function, weight=1.0, *, grad=None, hess=None, grad_a=None, **unknown):
        for name in unknown:
            if name == "law":
                raise TypeError(
                    "deblais: Divergence has no argument 'law': a divergence is given by its function alone, "
                    "deblais.Divergence(function, weight), and solved through its tangent quadratic problems"
                )
            raise TypeError(f"Divergence() got an unexpected keyword argument {name!r}")
        if function is None or isinstance(function, Penalty):
            raise TypeError(
                "deblais: Divergence takes the function D(r | a): a Symox expression, a C++ lambda string "
                "or a Python function, with its derivative grad for the last two"
            )
        if any(isinstance(value, (tuple, list)) for value in (function, grad, hess, grad_a)):
            raise TypeError(
                "deblais: a Divergence is the penalty of one side: for two different sides give two, "
                "deblais.unbalanced.solve(x, y, a, b, penalty, penalty_target)"
            )
        super().__init__(weight)
        self.function, self.grad, self.hess, self.grad_a = function, grad, hess, grad_a
        # A law of terms for the simplex on forests, as the engine takes it (penalty_law). Not part of the
        # interface: the general path is as fast, and the plan is the same.
        self._law = False

    def __repr__(self) -> str:
        return f"Divergence({self.function!r}, {self.weight!r})"


PENALTIES = "deblais.TV(weight), deblais.KL(weight), deblais.L2(weight) or deblais.Divergence(function, weight)"


def renamed(function_name: str, table: dict, never: dict | None = None):
    """Refuse the keywords of deblais 1 with the spelling of deblais 2, in place of Python's 'unexpected keyword'.

    never: keywords the function never had and that one may look for there, with where they are.
    """
    never = never or {}

    def wrap(function):
        @functools.wraps(function)
        def checked(*args, **keywords):
            for name in keywords:
                if name in never:
                    raise TypeError(f"deblais: {function_name} has no argument {name!r}: {never[name]}")
                if name in table:
                    raise TypeError(f"deblais: {function_name} has no argument {name!r} since version 2: {table[name]}")
            return function(*args, **keywords)

        return checked

    return wrap


_OPTION_FIELDS = tuple(field.name for field in dataclasses.fields(Options))


def moved(call: str, unbalanced: str | None, mass: str | None = None) -> dict:
    """The table of `renamed` for a solve: where each keyword of deblais 1 went.

    call: the call that takes options; unbalanced: where an unbalanced solve of this kind is, None
    for a function that is one already; mass: what to say of m, None when it is renamed mass.
    """
    table = {
        name: f"it is a field of deblais.Options: {call}(..., options=deblais.Options({name}=...))"
        for name in _OPTION_FIELDS
    }
    table["m"] = mass or f"it is spelled mass: {call}(..., mass=...)"
    if unbalanced is None:
        penalty = f"the penalty is an object, {PENALTIES}: {call}(..., deblais.KL(weight))"
        table.update(
            unbalanced=penalty,
            unbalanced_type=penalty,
            penalty_grad="it goes in the divergence: deblais.Divergence(function, weight, grad=...)",
            penalty_hess="it goes in the divergence: deblais.Divergence(function, weight, hess=...)",
        )
    else:
        there = f"unbalanced transport is {unbalanced}(..., penalty) with penalty {PENALTIES}"
        for name in (
            "unbalanced",
            "unbalanced_type",
            "penalty",
            "penalty_target",
            "penalty_grad",
            "penalty_hess",
        ):
            table[name] = there
    return table
